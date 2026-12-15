"""调度器：到 cron 时间点启动一次流水线；之后定时对账，数据落后于期望就绪日就重试，直到截止时间。

两件事在同一条线程里每 5 秒看一眼，配置（cron、重试间隔、截止时间、期望就绪时间）都是热生效的：

- cron 触发：默认 ``0 17 * * mon-fri``。到点先推进下一次时间再启动，启动失败也不会卡在过去的时刻上。
  启动之后（或改完 cron 之后）的第一次检查只安排"下一次"时刻，不补触发已经过去的时刻；错过的时间点由下面的对账兜底
  （所以重启发生在定时点与 data_expected_time 之间时，当天的流水线会等到 data_expected_time 才启动）。
- 对账：expected_date（今天是交易日且已过 data_expected_time 就是今天，否则是上一个交易日）比最新快照日新，
  就该补跑。每次启动之后隔 retry_interval_minutes 才允许下一次（间隔在启动时读一次，之后改了从下一次启动起生效），
  过了 retry_until 当天不再补。
  容器启动时第一次对账就会补上停机期间漏掉的交易日；数据卷为空时第一次运行就是初始化。
"""
from __future__ import annotations

import logging
import threading
from datetime import datetime, time as dtime, timedelta
from typing import Any

from .auth import BJT
from .cron import parse_cron
from .scoring import expected_date

log = logging.getLogger("pool5d_service.scheduler")
TICK_SECONDS = 5.0


def _hhmm(value: str) -> dtime:
    hh, mm = (int(x) for x in str(value).split(":"))
    return dtime(hh, mm)


class Scheduler:
    def __init__(self, runner, cfg, store):
        self._runner = runner
        self._cfg = cfg
        self._store = store
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._cron_expr = ""
        self._next_cron: datetime | None = None
        self._next_retry: datetime | None = None
        self._attempt_day = None                  # 最近一次启动流水线的日期
        self._error = ""

    # ------------------------------------------------------------------ 生命周期
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="scheduler", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None

    def _run(self) -> None:
        log.info("调度器启动")
        while not self._stop.is_set():
            try:
                self.tick(datetime.now(BJT))
            except Exception:  # noqa: BLE001
                log.exception("调度器这一轮检查失败")
            self._stop.wait(TICK_SECONDS)
        log.info("调度器停止")

    # ------------------------------------------------------------------ 每一轮
    def tick(self, now: datetime) -> dict[str, Any] | None:
        """做一次检查；启动了流水线时返回它的信息。测试里直接调用，给定的 now 决定行为。"""
        fired = None
        expr = str(self._cfg.get("pipeline_cron"))
        if expr != self._cron_expr:
            self._cron_expr = expr
            try:
                self._next_cron = parse_cron(expr).next_run(now)
                self._error = ""
            except ValueError as e:
                self._next_cron, self._error = None, f"pipeline_cron 无效：{e}"
                log.error("%s", self._error)
        if self._next_cron is not None and now >= self._next_cron:
            self._next_cron = parse_cron(expr).next_run(now)
            log.info("到达定时任务时间点：%s", expr)
            fired = self._launch(now, "cron")
        expected = expected_date(self._store.trading_days(), now, str(self._cfg.get("data_expected_time")))
        ready = self._store.latest()
        if self._due(now, expected, ready):
            # 第一次补跑记 catchup，当天之后的记 retry；数据卷为空时的第一次是初始化
            trigger = "bootstrap" if ready is None else ("retry" if self._attempt_day == now.date() else "catchup")
            fired = self._launch(now, trigger) or fired
        return fired

    def _due(self, now: datetime, expected: str | None, ready: str | None) -> bool:
        if expected is None or (ready is not None and ready >= expected):
            return False
        if now.time() > _hhmm(str(self._cfg.get("retry_until"))):
            return False
        return self._next_retry is None or now >= self._next_retry

    def _launch(self, now: datetime, trigger: str) -> dict[str, Any] | None:
        if self._runner.is_running():
            return None
        interval = timedelta(minutes=self._cfg.get_int("retry_interval_minutes"))
        self._next_retry = now + interval
        try:
            info = self._runner.start(trigger)
        except Exception:  # noqa: BLE001
            log.exception("启动流水线失败（%s）", trigger)
            return None
        if info is not None:
            self._attempt_day = now.date()
            log.info("已启动流水线（%s）：%s", trigger, info.get("run_id"))
        return info

    # ------------------------------------------------------------------ 查询
    def status(self) -> dict[str, Any]:
        now = datetime.now(BJT)
        expected = expected_date(self._store.trading_days(), now, str(self._cfg.get("data_expected_time")))
        return {
            "cron": self._cron_expr, "next_run": self._next_cron.strftime("%Y-%m-%d %H:%M") if self._next_cron else None,
            "next_retry": self._next_retry.strftime("%Y-%m-%d %H:%M:%S") if self._next_retry else None,
            "expected_date": expected, "ready_date": self._store.latest(),
            "retry_interval_minutes": self._cfg.get_int("retry_interval_minutes"),
            "retry_until": str(self._cfg.get("retry_until")), "error": self._error,
        }
