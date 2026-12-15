"""调度器：cron 触发与"数据落后就补跑"的对账逻辑。tick 直接传入 now，不需要等真实时间。"""
from __future__ import annotations

import time
import unittest
from datetime import datetime

from pool5d_service.app.scheduler import Scheduler
from pool5d_service.tests.helpers import ServiceCase, write_snapshot, write_state

CAL = ["2024-05-09", "2024-05-10", "2024-05-13"]          # 周四、周五、下周一


def dt(*args) -> datetime:
    return datetime(*args)


class FakeRunner:
    def __init__(self):
        self.calls: list[str] = []
        self.running = False
        self.error: Exception | None = None

    def is_running(self) -> bool:
        return self.running

    def start(self, trigger: str) -> dict:
        if self.error is not None:
            raise self.error
        self.calls.append(trigger)
        return {"run_id": f"run{len(self.calls)}", "trigger": trigger}


class FakeCfg:
    def __init__(self, **values):
        self.values = {"pipeline_cron": "0 17 * * mon-fri", "data_expected_time": "18:00", "retry_interval_minutes": 10,
                       "retry_until": "23:30", **values}

    def get(self, key):
        return self.values.get(key)

    def get_int(self, key) -> int:
        return int(self.values.get(key))


class FakeStore:
    def __init__(self, days, ready=None):
        self.days, self.ready = list(days), ready

    def trading_days(self) -> list:
        return list(self.days)

    def latest(self):
        return self.ready


class SchedulerCase(unittest.TestCase):
    def setUp(self):
        self.runner, self.cfg = FakeRunner(), FakeCfg()
        self.store = FakeStore(CAL, ready="2024-05-10")     # 周五的数据已就绪
        self.sched = Scheduler(self.runner, self.cfg, self.store)


class TestCronFire(SchedulerCase):
    def test_fires_once_at_the_cron_time(self):
        self.assertIsNone(self.sched.tick(dt(2024, 5, 10, 16, 59)))
        self.assertEqual(self.runner.calls, [])
        fired = self.sched.tick(dt(2024, 5, 10, 17, 0))
        self.assertEqual(fired["trigger"], "cron")
        self.assertEqual(self.runner.calls, ["cron"])
        self.assertIsNone(self.sched.tick(dt(2024, 5, 10, 17, 1)))
        self.assertEqual(self.runner.calls, ["cron"])
        self.assertEqual(self.sched.status()["next_run"], "2024-05-13 17:00")

    def test_first_tick_past_the_cron_time_relies_on_reconcile(self):
        # 启动后的第一次检查只安排"下一次"，不补触发已经过去的时刻。数据落后由对账补上（标签是 catchup）；
        # 数据已就绪就什么都不做
        self.store.ready = "2024-05-09"
        self.assertEqual(self.sched.tick(dt(2024, 5, 10, 19, 5))["trigger"], "catchup")
        self.assertEqual(self.sched.status()["next_run"], "2024-05-13 17:00")
        # 下周一 19:05 重启（新的调度器实例）：当天 17:00 已过，不补触发；数据已就绪就什么都不做
        self.store.ready = "2024-05-13"
        restarted = Scheduler(self.runner, self.cfg, self.store)
        self.assertIsNone(restarted.tick(dt(2024, 5, 13, 19, 5)))
        self.assertEqual(restarted.status()["next_run"], "2024-05-14 17:00")
        self.assertEqual(self.runner.calls, ["catchup"])

    def test_running_scheduler_fires_at_the_first_tick_after_the_cron_time(self):
        # 一直在跑的调度器：某一轮检查落在时间点之后，照常触发一次（不要求恰好等于）
        self.sched.tick(dt(2024, 5, 10, 16, 0))
        self.assertEqual(self.sched.tick(dt(2024, 5, 10, 17, 3, 20))["trigger"], "cron")
        self.assertEqual(self.sched.tick(dt(2024, 5, 10, 17, 4)), None)

    def test_restart_between_cron_and_expected_time_waits_for_reconcile(self):
        # 默认配置下重启落在 17:00 ~ 18:00 之间：定时点已过、期望就绪日还没到今天 → 等到 18:00 由对账启动
        self.store.ready = "2024-05-09"
        self.assertIsNone(self.sched.tick(dt(2024, 5, 10, 17, 45)))
        self.assertEqual(self.sched.tick(dt(2024, 5, 10, 18, 0))["trigger"], "catchup")

    def test_cron_and_reconcile_in_one_tick_launch_only_once(self):
        self.cfg.values["pipeline_cron"] = "45 18 * * *"
        self.assertIsNone(self.sched.tick(dt(2024, 5, 10, 18, 0)))       # 数据就绪：先让调度器记下今天 18:45 这个时刻
        self.store.ready = "2024-05-09"                                  # 到点之前发现数据其实落后了
        fired = self.sched.tick(dt(2024, 5, 10, 18, 45))
        self.assertEqual(fired["trigger"], "cron")          # 到点启动一次；对账发现落后，但要等重试间隔
        self.assertEqual(self.runner.calls, ["cron"])
        self.assertEqual(self.sched.tick(dt(2024, 5, 10, 18, 55))["trigger"], "retry")

    def test_default_schedule_then_reconcile_after_expected_time(self):
        self.store.ready = "2024-05-09"
        self.assertIsNone(self.sched.tick(dt(2024, 5, 10, 16, 0)))       # 调度器开始工作，定时点还没到
        self.assertEqual(self.sched.tick(dt(2024, 5, 10, 17, 0))["trigger"], "cron")
        self.assertIsNone(self.sched.tick(dt(2024, 5, 10, 17, 59)))     # 还没到 18:00：期望日仍是周四，不算落后
        self.assertEqual(self.sched.tick(dt(2024, 5, 10, 18, 0))["trigger"], "retry")
        self.assertEqual(self.runner.calls, ["cron", "retry"])


class TestReconcile(SchedulerCase):
    def test_bootstrap_on_empty_volume(self):
        self.store.ready, self.store.days = None, []
        # 周一开盘前、数据卷为空：没有日历，按工作日近似，期望日 = 上周五
        fired = self.sched.tick(dt(2024, 5, 13, 9, 0))
        self.assertEqual(fired["trigger"], "bootstrap")

    def test_catchup_after_downtime(self):
        self.store.ready = "2024-05-09"
        self.assertEqual(self.sched.tick(dt(2024, 5, 11, 10, 0))["trigger"], "catchup")      # 周六早上重启：周五的没跑
        self.store.ready = "2024-05-10"                      # 跑完了
        self.assertIsNone(self.sched.tick(dt(2024, 5, 11, 10, 15)))
        self.assertIsNone(self.sched.tick(dt(2024, 5, 12, 10, 0)))
        self.assertEqual(self.runner.calls, ["catchup"])

    def test_no_run_while_data_is_ready(self):
        self.cfg.values["pipeline_cron"] = "0 3 * * *"                   # 定时点在凌晨，下面这些时刻都不会碰到它
        for at in (dt(2024, 5, 10, 4, 0), dt(2024, 5, 10, 12, 0), dt(2024, 5, 10, 17, 59), dt(2024, 5, 10, 18, 0),
                   dt(2024, 5, 10, 23, 0)):
            self.assertIsNone(self.sched.tick(at), at)
        self.assertEqual(self.runner.calls, [])

    def test_data_expected_time_is_hot(self):
        self.store.ready = "2024-05-09"
        self.cfg.values["data_expected_time"] = "17:00"
        self.cfg.values["pipeline_cron"] = "0 3 * * *"                   # 定时点挪到凌晨，免得 17:00 的对账和定时触发撞在一起
        self.assertEqual(self.sched.tick(dt(2024, 5, 10, 16, 59)), None)
        self.assertEqual(self.sched.tick(dt(2024, 5, 10, 17, 0, 1))["trigger"], "catchup")

    def test_retry_interval(self):
        self.store.ready = "2024-05-09"
        self.assertEqual(self.sched.tick(dt(2024, 5, 10, 18, 1))["trigger"], "catchup")
        self.assertIsNone(self.sched.tick(dt(2024, 5, 10, 18, 10, 59)))       # 默认 10 分钟一次
        self.assertEqual(self.sched.tick(dt(2024, 5, 10, 18, 11))["trigger"], "retry")
        self.assertEqual(self.runner.calls, ["catchup", "retry"])

    def test_retry_interval_change_applies_from_the_next_launch(self):
        # 间隔在每次启动时读一次：已经在倒计时里的那一次不会被改短或改长，下一次启动之后按新值
        self.store.ready = "2024-05-09"
        self.sched.tick(dt(2024, 5, 10, 18, 1))                                # 下一次 18:11
        self.cfg.values["retry_interval_minutes"] = 1
        self.assertIsNone(self.sched.tick(dt(2024, 5, 10, 18, 10, 59)))
        self.sched.tick(dt(2024, 5, 10, 18, 11))                               # 下一次 18:12
        self.assertIsNone(self.sched.tick(dt(2024, 5, 10, 18, 11, 59)))
        self.sched.tick(dt(2024, 5, 10, 18, 12))
        self.assertEqual(self.runner.calls, ["catchup", "retry", "retry"])
        self.assertEqual(self.sched.status()["next_retry"], "2024-05-10 18:13:00")

    def test_retry_until_cutoff(self):
        self.store.ready = "2024-05-09"
        self.assertIsNone(self.sched.tick(dt(2024, 5, 10, 23, 31)))           # 过了 23:30 当天不再补
        self.assertEqual(self.runner.calls, [])
        self.sched.tick(dt(2024, 5, 10, 23, 30))                               # 截止时刻本身还可以
        self.assertEqual(self.runner.calls, ["catchup"])

    def test_next_day_resumes(self):
        self.store.ready = "2024-05-09"
        self.assertIsNone(self.sched.tick(dt(2024, 5, 10, 23, 59)))
        self.assertEqual(self.sched.tick(dt(2024, 5, 11, 0, 5))["trigger"], "catchup")       # 周六凌晨：补周五的

    def test_busy_runner(self):
        self.store.ready = "2024-05-09"
        self.cfg.values["pipeline_cron"] = "0 18 * * *"
        self.sched.tick(dt(2024, 5, 10, 17, 0))
        self.runner.running = True                                              # 正在跑（比如后台手点的）
        self.assertIsNone(self.sched.tick(dt(2024, 5, 10, 18, 0)))
        self.assertEqual(self.runner.calls, [])
        self.assertEqual(self.sched.status()["next_run"], "2024-05-11 18:00")   # 时刻照常往后推，不会一直补触发
        self.runner.running = False
        self.assertEqual(self.sched.tick(dt(2024, 5, 10, 18, 20))["trigger"], "catchup")

    def test_launch_failure_waits_for_the_interval(self):
        self.store.ready = "2024-05-09"
        self.runner.error = RuntimeError("spawn failed")
        with self.assertLogs("pool5d_service.scheduler", "ERROR"):
            self.assertIsNone(self.sched.tick(dt(2024, 5, 10, 18, 0)))
        self.assertIsNone(self.sched.tick(dt(2024, 5, 10, 18, 0, 30)))         # 不会紧接着反复重试
        self.runner.error = None
        self.assertEqual(self.sched.tick(dt(2024, 5, 10, 18, 10))["trigger"], "catchup")


class TestCronConfig(SchedulerCase):
    def test_invalid_cron_reports_error_and_keeps_reconciling(self):
        self.store.ready = "2024-05-09"
        self.cfg.values["pipeline_cron"] = "every day at five"
        with self.assertLogs("pool5d_service.scheduler", "ERROR"):
            self.assertIsNone(self.sched.tick(dt(2024, 5, 10, 17, 0)))
        st = self.sched.status()
        self.assertIn("pipeline_cron 无效", st["error"])
        self.assertIsNone(st["next_run"])
        self.assertEqual(self.sched.tick(dt(2024, 5, 10, 18, 5))["trigger"], "catchup")      # 定时任务坏了不影响补跑

    def test_fixing_the_cron_clears_the_error(self):
        self.cfg.values["pipeline_cron"] = "nope"
        self.sched.tick(dt(2024, 5, 10, 15, 0))
        self.assertTrue(self.sched.status()["error"])
        self.cfg.values["pipeline_cron"] = "0 16 * * *"
        self.sched.tick(dt(2024, 5, 10, 15, 30))
        st = self.sched.status()
        self.assertEqual((st["error"], st["next_run"], st["cron"]), ("", "2024-05-10 16:00", "0 16 * * *"))

    def test_changing_cron_recomputes_next_run(self):
        self.sched.tick(dt(2024, 5, 10, 15, 0))
        self.assertEqual(self.sched.status()["next_run"], "2024-05-10 17:00")
        self.cfg.values["pipeline_cron"] = "0 16 * * *"
        self.sched.tick(dt(2024, 5, 10, 15, 30))
        self.assertEqual(self.sched.status()["next_run"], "2024-05-10 16:00")
        self.cfg.values["pipeline_cron"] = "30 8 * * *"                        # 改到今天已经过去的时刻：不补触发
        self.sched.tick(dt(2024, 5, 10, 16, 0))
        self.assertEqual(self.sched.status()["next_run"], "2024-05-11 08:30")
        self.assertEqual(self.runner.calls, [])


class TestLifecycleAndStatus(SchedulerCase):
    def test_status(self):
        self.store.ready = "2024-05-09"
        self.sched.tick(dt(2024, 5, 10, 18, 1))
        st = self.sched.status()
        self.assertEqual(set(st), {"cron", "next_run", "next_retry", "expected_date", "ready_date", "retry_interval_minutes",
                                   "retry_until", "error"})
        self.assertEqual(st["cron"], "0 17 * * mon-fri")
        self.assertEqual(st["next_run"], "2024-05-13 17:00")
        self.assertEqual(st["next_retry"], "2024-05-10 18:11:00")
        self.assertEqual((st["ready_date"], st["retry_interval_minutes"], st["retry_until"], st["error"]), ("2024-05-09", 10, "23:30", ""))
        self.assertEqual(st["expected_date"], "2024-05-13")                  # status 用真实时间：日历都在过去 → 最后一天

    def test_background_thread_starts_once_and_stops(self):
        self.sched.start()
        self.sched.start()
        thread = self.sched._thread
        self.assertEqual(thread.name, "scheduler")
        time.sleep(0.2)
        self.assertTrue(thread.is_alive())
        self.sched.stop()
        self.assertFalse(thread.is_alive())
        self.assertIsNone(self.sched._thread)
        self.sched.stop()                                                      # 重复停止无害


class TestWithRealConfigAndStore(ServiceCase):
    def test_hot_config_and_real_store(self):
        from pool5d_service.app.db import init_db, make_engine, make_session_factory
        from pool5d_service.app.runtime_config import RuntimeConfig
        from pool5d_service.app.snapshots import SnapshotStore

        s = self.settings()
        engine = make_engine(s.db_path)
        self.addCleanup(engine.dispose)
        init_db(engine)
        cfg = RuntimeConfig(make_session_factory(engine))
        cfg.load()
        store = SnapshotStore(s.snapshots_dir, s.state_dir)
        runner = FakeRunner()
        sched = Scheduler(runner, cfg, store)
        write_state(s.data_dir, ["2024-05-09", "2024-05-10"])
        # 快照目录还没有（初始化没完成）：日历也要能读到，期望就绪日才是"日历的最后一天"而不是按工作日猜
        self.assertEqual(store.trading_days(), ["2024-05-09", "2024-05-10"])
        self.assertEqual(sched.tick(dt(2024, 5, 10, 18, 1))["trigger"], "bootstrap")       # 没有快照 → 第一次是初始化
        self.assertEqual(sched.status()["expected_date"], "2024-05-10")                    # status 用真实时间，日历都在过去
        write_snapshot(s.data_dir, "2024-05-10")                                           # 流水线跑完落了快照
        self.assertIsNone(sched.tick(dt(2024, 5, 10, 18, 20)))
        cfg.set_many({"pipeline_cron": "5 12 * * *", "retry_until": "22:00"})
        sched.tick(dt(2024, 5, 11, 9, 0))
        self.assertEqual((sched.status()["next_run"], sched.status()["retry_until"]), ("2024-05-11 12:05", "22:00"))
        self.assertEqual(runner.calls, ["bootstrap"])


if __name__ == "__main__":
    unittest.main()
