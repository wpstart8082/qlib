"""流水线子进程管理：拉起 ``python -m pool5d_service.pipeline sync``，收集日志、记录运行历史。

子进程有独立的进程组，超时或服务退出时整棵进程树一起结束（qlib 的 joblib 多进程 worker 也在里面）。
运行结果不从子进程的输出里解析，而是读它落盘的 state/last_run.json。
"""
from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from typing import Any, Callable

from .auth import BJT
from .settings import PROJECT_ROOT, REPO_ROOT, Settings

log = logging.getLogger("pool5d_service.pipeline_runner")
LOG_MAX_BYTES = 20 * 1024 * 1024
# 子进程退出码 -> 状态（与 pipeline.runner 的 EXIT_* 一致），结果文件读不到时用它
EXIT_STATUS = {0: "succeeded", 1: "failed", 3: "busy", 4: "not_ready"}


def _dt(s: str) -> datetime:
    """本地时间字符串 -> 带 tz 的 datetime（库里的列只收 datetime 对象；宿主机和容器都按北京时间跑）。"""
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S").replace(tzinfo=BJT)


def _fmt(dt: datetime | None) -> str:
    """库里的时间 -> 本地时间字符串（与运行中内存记录的写法一致）。SQLite 读回来是不带时区的墙上时间；带时区的先换算。"""
    if dt is None:
        return ""
    if dt.tzinfo is not None:
        dt = dt.astimezone(BJT)
    return dt.strftime("%Y-%m-%d %H:%M:%S")


class PipelineRunner:
    def __init__(self, settings: Settings, cfg, session_factory, on_finished: Callable[[dict], None] | None = None):
        self._settings = settings
        self._cfg = cfg
        self._session_factory = session_factory
        self._on_finished = on_finished
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._current: dict[str, Any] | None = None     # 正在跑的这一次
        self._last: dict[str, Any] | None = None        # 最近结束的一次
        self._history: list[dict[str, Any]] = []
        self._log_path = settings.log_dir / "pipeline.log"

    # ------------------------------------------------------------------ 状态
    def _running(self) -> bool:
        """调用方必须已经持有 self._lock。"""
        proc = self._proc
        return proc is not None and proc.poll() is None

    def is_running(self) -> bool:
        with self._lock:
            return self._running()

    def status(self) -> dict[str, Any]:
        """当前这次运行的信息（含子进程写的实时阶段）。"""
        with self._lock:
            cur, last = dict(self._current) if self._current else None, self._last
        running = self.is_running()
        if cur is not None:
            live = self._live_progress()
            if live and live.get("run_id") != cur.get("prev_run_id"):
                cur.update(stage=live.get("stage", ""), message=live.get("message", ""))
            t0 = cur.pop("_t0", None)                  # 内部计时用的起点，不外露
            cur["elapsed_s"] = round(time.time() - t0, 1) if running and t0 else None
            cur.pop("prev_run_id", None)
        return {"running": running, "current": cur, "last": last, "history": list(self._history[-20:])}

    def tail(self, n_lines: int = 200) -> list[str]:
        """流水线日志的最后几行。"""
        try:
            size = self._log_path.stat().st_size
            with self._log_path.open("rb") as f:
                f.seek(max(size - 256 * 1024, 0))
                data = f.read()
        except OSError:
            return []
        return data.decode("utf-8", errors="replace").splitlines()[-n_lines:]

    # ------------------------------------------------------------------ 启动
    def start(self, trigger: str = "manual", force: bool = False) -> dict[str, Any] | None:
        """启动一次流水线。已有一次在跑时返回 None。"""
        with self._lock:
            if self._running():
                return None
            self._rotate_log()
            s = self._settings
            (s.data_dir / "tmp").mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            env["PYTHONPATH"] = os.pathsep.join([str(PROJECT_ROOT), str(REPO_ROOT), env.get("PYTHONPATH", "")])
            env["PYTHONUNBUFFERED"] = "1"
            env["JOBLIB_TEMP_FOLDER"] = str(s.data_dir / "tmp")
            # 这些非密钥项显式传给子进程：API 进程启动时的环境变量覆盖对子进程同样生效
            for key, val in (("POOL5D_DATA_DIR", s.data_dir), ("POOL5D_PIPELINE_WORKERS", s.pipeline_workers),
                             ("POOL5D_PIPELINE_HISTORY_DAYS", s.pipeline_history_days),
                             ("POOL5D_SNAPSHOT_RECOMPUTE_DAYS", s.snapshot_recompute_days),
                             ("POOL5D_SNAPSHOT_KEEP_DAYS", s.snapshot_keep_days),
                             ("POOL5D_POOL_CONFIG", s.pool_config)):
                env[key] = str(val)
            cmd = self._command(trigger, force)
            fh = self._log_path.open("ab")
            try:
                kw = {"start_new_session": True} if os.name == "posix" else {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
                proc = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env, **kw)
            except Exception:
                fh.close()
                raise
            run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            self._proc = proc
            self._current = {"run_id": run_id, "trigger": trigger, "pid": proc.pid, "force": force,
                             "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "stage": "starting",
                             "prev_run_id": self._live_run_id(), "_t0": time.time()}
        threading.Thread(target=self._wait, args=(proc, fh, dict(self._current)), name="pipeline-wait", daemon=True).start()
        log.info("流水线已启动（%s），pid=%s", trigger, proc.pid)
        return {k: v for k, v in self._current.items() if not k.startswith("_") and k != "prev_run_id"}

    def _command(self, trigger: str, force: bool) -> list[str]:
        """子进程命令行。结果不经 stdout 解析，--json 只是为了日志里能看到汇总。"""
        cmd = [sys.executable, "-m", "pool5d_service.pipeline", "sync", "--trigger", trigger, "--json"]
        return cmd + ["--force"] if force else cmd

    def _rotate_log(self) -> None:
        try:
            if self._log_path.exists() and self._log_path.stat().st_size > LOG_MAX_BYTES:
                os.replace(self._log_path, self._log_path.with_name("pipeline.log.1"))
        except OSError:
            pass

    # ------------------------------------------------------------------ 等待结束
    def _wait(self, proc: subprocess.Popen, fh, info: dict[str, Any]) -> None:
        timeout = self._cfg.get_int("sync_timeout_minutes") * 60
        code: int | None = None
        error = ""
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            error = f"超过 {timeout // 60} 分钟仍未结束，已终止"
            self._kill_tree(proc)
            proc.wait(timeout=30)
        except Exception as e:  # noqa: BLE001
            error = f"{type(e).__name__}: {e}"
        finally:
            fh.close()
        result = self._read_result(info)
        if error.startswith("超过"):
            status = "timeout"
        elif result["_fresh"]:
            status = result.get("status") or "failed"
        else:
            status = EXIT_STATUS.get(code, "failed")
            if status == "succeeded":
                status, error = "failed", error or "没有读到流水线结果，详见日志"
        rec = {**{k: v for k, v in info.items() if not k.startswith("_") and k != "prev_run_id"}, "status": status,
               "exit_code": code, "stage": result.get("stage") or info.get("stage", ""),
               "error": error or result.get("error", ""),
               "message": result.get("message", ""), "ready_date": result.get("ready_date"),
               "target_date": result.get("target_date"), "duration_s": result.get("duration_s", round(time.time() - info["_t0"], 1)),
               "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
               "summary": {k: v for k, v in result.items() if k not in ("message", "error", "result", "_fresh")}}
        try:
            self._record(rec)
        except Exception:  # noqa: BLE001
            log.exception("写流水线运行记录失败")
        with self._lock:
            self._proc = None
            self._last = rec
            self._history.append(rec)
            del self._history[:-50]
        log.info("流水线结束：%s %s%s", status, rec.get("ready_date"), f"（{error}）" if error else "")
        if self._on_finished:
            try:
                self._on_finished(rec)
            except Exception:  # noqa: BLE001
                log.exception("流水线结束回调失败")

    @staticmethod
    def _kill_tree(proc: subprocess.Popen) -> None:
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=30)
        except Exception:  # noqa: BLE001
            log.exception("终止流水线进程树失败")
            proc.kill()

    def _live_run_id(self) -> str:
        return str(self._live_progress().get("run_id", ""))

    def _live_progress(self) -> dict[str, Any]:
        try:
            return json.loads((self._settings.state_dir / "last_run.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _read_result(self, info: dict[str, Any]) -> dict:
        """读子进程落盘的结果。只有 run_id 相对启动前变过、且不再是 running 的，才算这次运行写的。"""
        data = self._live_progress()
        fresh = bool(data) and data.get("run_id") != info.get("prev_run_id") and data.get("run_id") and data.get("status") != "running"
        if not fresh:
            return {"status": "", "message": "", "error": "", "stage": "", "_fresh": False}
        body = data.get("result") or {}
        # 失败原因写在 result.error 里（顶层只有 message）；顶层的值优先
        return {**body, "status": data.get("status"), "message": data.get("message", "") or body.get("message", ""),
                "error": data.get("error", "") or body.get("error", ""), "stage": data.get("stage", ""),
                "result": None, "_fresh": True}

    def _record(self, rec: dict[str, Any]) -> None:
        from .db_models import PipelineRun

        session = self._session_factory()
        try:
            session.add(PipelineRun(
                id=rec["run_id"], trigger=rec.get("trigger", ""), status=rec.get("status", ""),
                target_date=rec.get("target_date"), ready_date=rec.get("ready_date"), stage=rec.get("stage", ""),
                summary=json.dumps(rec.get("summary", {}), ensure_ascii=False, default=str), error=rec.get("error") or None,
                exit_code=rec.get("exit_code"),
                started_at=_dt(rec["started_at"]), finished_at=_dt(rec["finished_at"]),
                duration_s=float(rec.get("duration_s") or 0),
            ))
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def load_history(self) -> None:
        """启动时把库里最近的运行记录读回内存。

        "最近一次"只存在内存里，服务重启后就空了（/v1/status、409 的 pipeline 字段、后台概览、自检都会显示
        还没跑过），而库里有完整记录。库里只有跑完的（运行记录在结束时才写），所以读到的不需要再判是否在跑。"""
        from sqlalchemy import select

        from .db_models import PipelineRun

        session = self._session_factory()
        try:
            rows = session.execute(select(PipelineRun).order_by(PipelineRun.started_at.desc()).limit(50)).scalars().all()
        except Exception:  # noqa: BLE001
            log.exception("读取流水线运行记录失败，按没有历史处理")
            return
        finally:
            session.close()
        recs = []
        for r in reversed(rows):                      # 库里新的在前；内存里按时间正序，与运行中累积的顺序一致
            try:
                summary = json.loads(r.summary) if r.summary else {}
            except ValueError:
                summary = {}
            recs.append({"run_id": r.id, "trigger": r.trigger, "status": r.status, "exit_code": r.exit_code, "stage": r.stage,
                         "error": r.error or "", "message": summary.get("message", ""), "ready_date": r.ready_date,
                         "target_date": r.target_date, "duration_s": r.duration_s, "started_at": _fmt(r.started_at),
                         "finished_at": _fmt(r.finished_at), "summary": summary})
        with self._lock:
            self._history = recs
            self._last = recs[-1] if recs else None

    # ------------------------------------------------------------------ 停机
    def shutdown(self, grace: int = 100) -> None:
        """服务退出时等当前这次跑完；超过宽限期就整棵进程树终止。"""
        with self._lock:
            proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        log.info("等待流水线结束（最多 %s 秒）", grace)
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            log.warning("流水线在宽限期内没有结束，终止进程树")
            self._kill_tree(proc)

    def runs(self, limit: int = 50) -> list[dict[str, Any]]:
        from sqlalchemy import select

        from .db_models import PipelineRun

        session = self._session_factory()
        try:
            rows = session.execute(select(PipelineRun).order_by(PipelineRun.started_at.desc()).limit(limit)).scalars().all()
            return [{"id": r.id, "trigger": r.trigger, "status": r.status, "target_date": r.target_date,
                     "ready_date": r.ready_date, "error": r.error, "started_at": r.started_at.isoformat() if r.started_at else None,
                     "duration_s": r.duration_s} for r in rows]
        finally:
            session.close()
