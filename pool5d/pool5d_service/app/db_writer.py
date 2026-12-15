"""后台写库：把请求路径上的写操作集中到一个线程批量落盘。

请求日志、任务状态、密钥用量计数都先进内存队列，由唯一的写线程每秒批量提交一次，
请求处理线程不会卡在 SQLite 的写锁上。队列先进先出，任务的状态流转因此是有序的。
"""
from __future__ import annotations

import json
import logging
import queue
import threading
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import delete, update

from .db_models import ApiKey, PipelineRun, RequestLog, TaskRecord, utcnow

log = logging.getLogger("pool5d_service.db_writer")

_FLUSH_INTERVAL_S = 1.0
_FLUSH_BATCH = 100


class DbWriter:
    """唯一的后台写线程，承担服务运行期间的全部热路径写库。"""

    def __init__(self, session_factory, retention: dict[str, int] | None = None):
        self._session_factory = session_factory
        self._queue: queue.Queue = queue.Queue(maxsize=20000)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # retention: {"request_log_days": int, "task_hours": int}
        self._retention = retention or {}
        self._last_cleanup = datetime.min.replace(tzinfo=timezone.utc)

    # ------------------------------------------------------------------ API
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="db-writer", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=timeout)

    def log_request(self, **fields: Any) -> None:
        """排一条请求日志（关键字参数同 RequestLog 的列）。"""
        self._put(("request_log", fields))

    def upsert_task(self, task_id: str, **fields: Any) -> None:
        """排一条任务状态的插入或更新。先进先出保证状态按顺序落库。"""
        self._put(("task_upsert", {"task_id": task_id, **fields}))

    def touch_key(self, api_key_id: int) -> None:
        """排一条密钥用量的累加（last_used_at / total_calls）。"""
        self._put(("touch_key", api_key_id))

    def set_retention(self, request_log_days: int, task_hours: int) -> None:
        self._retention = {"request_log_days": request_log_days, "task_hours": task_hours}

    # -------------------------------------------------------------- internals
    def _put(self, item: tuple) -> None:
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            log.warning("db writer queue full, dropping %s", item[0])

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                batch = self._drain()
                if batch:
                    self._apply(batch)
                self._maybe_cleanup()
            except Exception:  # noqa: BLE001 - 写线程不能退出
                log.exception("db writer iteration failed")
            self._stop.wait(_FLUSH_INTERVAL_S)
        batch = self._drain()             # 退出前把剩余的写完
        if batch:
            try:
                self._apply(batch)
            except Exception:
                log.exception("db writer final flush failed")

    def _drain(self) -> list[tuple]:
        batch: list[tuple] = []
        try:
            while len(batch) < _FLUSH_BATCH:
                batch.append(self._queue.get_nowait())
        except queue.Empty:
            pass
        return batch

    def _apply(self, batch: list[tuple]) -> None:
        session = self._session_factory()
        try:
            # 同一批里同一个密钥可能被用了多次，要按次数累加（集合会把它们并成一次）
            touched: Counter[int] = Counter()
            # 本批里刚新建的任务行还没进 session 的身份映射，单独留个句柄好接着更新
            staged: dict[str, TaskRecord] = {}
            for kind, payload in batch:
                if kind == "request_log":
                    session.add(RequestLog(**payload))
                elif kind == "task_upsert":
                    self._upsert_task(session, staged, dict(payload))
                elif kind == "touch_key":
                    touched[payload] += 1
            for key_id, n in touched.items():
                session.execute(
                    update(ApiKey)
                    .where(ApiKey.id == key_id)
                    .values(last_used_at=utcnow(), total_calls=ApiKey.total_calls + n)
                )
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def _upsert_task(self, session, staged: dict, payload: dict) -> None:
        task_id = payload.pop("task_id")
        row = staged.get(task_id) or session.get(TaskRecord, task_id)
        if row is None:
            row = TaskRecord(task_id=task_id)
            session.add(row)
        staged[task_id] = row
        for k, v in payload.items():
            if k in ("params", "result") and v is not None and not isinstance(v, str):
                v = json.dumps(v, ensure_ascii=False, default=str)
            setattr(row, k, v)

    def _maybe_cleanup(self) -> None:
        """每小时清一次过期数据；首次调用发生在服务启动后一分钟内。"""
        now = datetime.now(timezone.utc)
        if (now - self._last_cleanup) < timedelta(hours=1):
            return
        self._last_cleanup = now
        log_days = int(self._retention.get("request_log_days", 30))
        task_hours = int(self._retention.get("task_hours", 24))
        cutoff_logs = now - timedelta(days=log_days)
        cutoff_tasks = now - timedelta(hours=task_hours)
        session = self._session_factory()
        try:
            r1 = session.execute(delete(RequestLog).where(RequestLog.ts < cutoff_logs))
            r2 = session.execute(
                delete(TaskRecord).where(
                    TaskRecord.created_at < cutoff_tasks,
                    TaskRecord.status.in_(["succeeded", "failed"]),
                )
            )
            r3 = session.execute(
                delete(PipelineRun).where(
                    PipelineRun.started_at < now - timedelta(days=90),
                    PipelineRun.status.in_(["succeeded", "failed", "not_ready", "timeout", "skipped"]),
                )
            )
            session.commit()
            if (r1.rowcount or 0) + (r2.rowcount or 0) + (r3.rowcount or 0) > 0:
                log.info("retention cleanup removed %d request logs, %d tasks, %d pipeline runs",
                         r1.rowcount or 0, r2.rowcount or 0, r3.rowcount or 0)
        except Exception:
            session.rollback()
            log.exception("retention cleanup failed")
        finally:
            session.close()
