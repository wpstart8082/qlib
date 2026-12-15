"""runner 的单元测试：用假 Tushare 客户端与假 Mongo 读连接驱动 run_sync 全流程（无网络）。

覆盖：退出码 0 / 1 / 3（占用）/ 4（未就绪）、state/last_run.json 内容、文件锁互斥、
未就绪后的重试语义（发布数据后重跑成功）、已就绪时跳过、force 强制重建、
Mongo 不可用时回退 Tushare 交易日历，以及"当日指标未发布不算失败"。
"""

from __future__ import annotations

import json
import logging
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

import pandas as pd

from pool5d_service.pipeline.layout import Layout
from pool5d_service.pipeline import runner
from pool5d_service.tests.helpers import ServiceCase

STOCKS = ["600000.SH", "600001.SH", "600004.SH"]
INSTS = ["SH600000", "SH600001", "SH600004"]
NAMES = {"SH600000": "浦发银行", "SH600001": "二号股", "SH600004": "*ST测试"}


def _noop(_msg: str) -> None:
    pass


class FakeTushare:
    """假 Tushare：行情/复权因子/每日指标/涨跌停/ST 名单/trade_cal 全部内存生成。

    basic_until 之前的交易日返回 daily_basic，之后的返回空（模拟"当日指标尚未发布"）；
    missing_daily 里的交易日 daily 返回空（模拟行情缺口）。
    """

    def __init__(self, days, basic_until, missing_daily=()):
        self.days = list(days)
        self.basic_until = basic_until
        self.missing_daily = set(missing_daily)

    def query(self, api_name, fields, **kw):
        if api_name == "trade_cal":
            days = pd.bdate_range(kw["start_date"][:4] + "-" + kw["start_date"][4:6] + "-" + kw["start_date"][6:],
                                  kw["end_date"][:4] + "-" + kw["end_date"][4:6] + "-" + kw["end_date"][6:])
            return pd.DataFrame({"cal_date": [d.strftime("%Y%m%d") for d in days], "is_open": ["1"] * len(days)})
        day = kw.get("trade_date")
        if api_name == "daily":
            if day in self.missing_daily:
                return pd.DataFrame(columns=fields)
            return pd.DataFrame([self._quote(ts, day) for ts in STOCKS], columns=fields)
        if api_name == "adj_factor":
            return pd.DataFrame([{"ts_code": ts, "trade_date": day, "adj_factor": 1.0} for ts in STOCKS],
                                columns=fields)
        if api_name == "daily_basic":
            if self.basic_until is None or day > self.basic_until:
                return pd.DataFrame(columns=fields)
            return pd.DataFrame([self._basic(ts, day) for ts in STOCKS], columns=fields)
        if api_name == "stk_limit":
            return pd.DataFrame([{"ts_code": ts, "trade_date": day, "pre_close": 10.0, "up_limit": 11.0,
                                  "down_limit": 9.0} for ts in STOCKS], columns=fields)
        if api_name == "stock_st":
            days = [d for d in self.days if kw["start_date"] <= d <= kw["end_date"]]
            return pd.DataFrame([{"ts_code": "600004.SH", "name": "*ST测试", "trade_date": d, "type": "ST"}
                                 for d in days], columns=fields)
        return pd.DataFrame(columns=fields)

    def _quote(self, ts, day):
        close = 10.4 if day == self.days[-1] else 10.0          # 最后一天 +4%，前面横盘
        return {"ts_code": ts, "trade_date": day, "open": close - 0.1, "high": close + 0.2, "low": close - 0.2,
                "close": close, "pre_close": 10.0, "vol": 15000.0, "amount": 156000.0}

    @staticmethod
    def _basic(ts, day):
        return {"ts_code": ts, "trade_date": day, "turnover_rate": 1.5, "turnover_rate_f": 1.6,
                "volume_ratio": 1.0, "pe_ttm": 10.0, "pb": 1.5, "ps_ttm": 2.0, "total_share": 1.0e6,
                "float_share": 8.0e5, "free_share": 5.0e5, "total_mv": 4.0e5, "circ_mv": 3.0e5}


class FakeMongo:
    """假 Mongo 读连接：交易日历 / 股票基础信息 / 沪深300 日K / 未复权收盘价。"""

    def __init__(self, days_iso, bench_until=None, up=True):
        self.days = list(days_iso)
        self.bench_until = bench_until
        self.up = up
        self.closed = False

    def check(self):
        return (True, "ok") if self.up else (False, "connection refused")

    def close(self):
        self.closed = True

    def trading_days(self, start, end):
        return [d for d in self.days if start <= d <= end]

    def stock_basic(self):
        return pd.DataFrame([{"inst": i, "name": NAMES[i], "list_date": "20100101"} for i in INSTS],
                            columns=["inst", "name", "list_date"])

    def index_bars(self, code, start, end):
        if not self.up:
            raise Exception("should not be called")
        days = [d for d in self.days if start <= d <= end]
        if self.bench_until is not None:
            days = [d for d in days if d <= self.bench_until]
        return pd.DataFrame([{"date": d, "open": 4000.0, "high": 4010.0, "low": 3990.0, "close": 4000.0,
                              "volume": 1.0e9, "amount": 4.0e12} for d in days],
                            columns=["date", "open", "high", "low", "close", "volume", "amount"])

    def stock_closes(self, day):
        return pd.Series({i: 10.4 for i in INSTS}, dtype=float)


class RunnerCase(ServiceCase):
    """公共夹具：最近几个交易日的假数据源、收紧的股票池口径（短窗口也能入池）。"""

    def setUp(self):
        super().setUp()
        logging.getLogger("pool5d_service.pipeline").addHandler(logging.NullHandler())
        today = date.today()
        # 与 history_days=5 的滚动窗口对齐：只覆盖 [今天-5, 今天] 里的交易日
        self.days = [d.strftime("%Y%m%d") for d in pd.bdate_range(today - timedelta(days=5), today)]
        # Mongo 日历多取 40 个自然日（与 runner 的 FORWARD_DAYS 一致），供 forward / 期望日判断
        self.mongo_days_iso = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(today - timedelta(days=5),
                                                                              today + timedelta(days=40))]
        self.last_iso = self.days[-1][:4] + "-" + self.days[-1][4:6] + "-" + self.days[-1][6:]
        self.pool_yaml = self.root / "pool.yaml"
        self.pool_yaml.write_text(
            "ma_window: 2\npct_chg_min: 0.01\npct_chg_max: 0.10\n"
            "ret_n1: 3\nret_n1_min: -0.5\nret_n1_max: 0.5\nret_n2: 2\nret_n2_min: -0.5\nret_n2_max: 0.5\n"
            "amount_window: 2\namount_min: 0.0\ncirc_mv_min: 0.0\nmin_listed_days: 2\nexclude_st: true\n",
            encoding="utf-8")

    def _sync(self, tushare, mongo=None, **overrides):
        values = dict(data_dir=self.root / "data", history_days=5, workers=1, recompute_days=3, keep_days=120,
                      feature_set="f158x", pool_config=self.pool_yaml, mongo_uri="mongodb://svc:pw@127.0.0.1/db",
                      mongo_db="testdb", tushare_token="t0k3n", reconcile=True, **overrides)
        opts = runner.Options(**values)
        with mock.patch.object(runner, "TushareClient", lambda token, pace=0.0, log=None: tushare), \
                mock.patch.object(runner, "MongoReader", lambda *a, **kw: mongo):
            return runner.run_sync(opts, log=_noop, trigger="test")

    def layout(self) -> Layout:
        return Layout(self.root / "data")


class TestSuccessAndNotReady(RunnerCase):
    def test_not_ready_then_success_then_skip_then_force(self):
        """当日指标未发布 -> 4 未就绪（新目录被清理）；发布后重跑 -> 0 成功；再跑 -> skipped；force -> 重建。"""
        lay = self.layout()
        ts = FakeTushare(self.days, basic_until=self.days[-2])          # 今日 daily_basic 未发布
        mongo = FakeMongo(self.mongo_days_iso)
        # ---- 第 1 次：未就绪
        code, res = self._sync(ts, mongo)
        self.assertEqual(code, runner.EXIT_NOT_READY)
        self.assertEqual(res["status"], "not_ready")
        self.assertIn("circ_mv", res["message"])
        self.assertIsNone(res["ready_date"])
        last_run = json.loads((lay.state_dir / "last_run.json").read_text(encoding="utf-8"))
        self.assertEqual(last_run["status"], "not_ready")
        self.assertEqual(last_run["stage"], "done")
        self.assertEqual(last_run["trigger"], "test")
        self.assertIn("circ_mv", last_run["message"])
        # 新目录被清理，current 未切换，快照未生成
        self.assertEqual([d.name for d in lay.datasets_dir.iterdir() if d.is_dir()], [])
        self.assertFalse(lay.current_file.exists())
        self.assertEqual(list(lay.snapshots_dir.glob("*.parquet")), [])
        state = json.loads((lay.state_dir / "state.json").read_text(encoding="utf-8"))
        self.assertNotIn("ready_date", state)
        window_start = state["window_start"]
        # ---- 第 2 次：今日指标发布 -> 完整重建成功
        ts.basic_until = self.days[-1]
        code, res = self._sync(ts, mongo)
        self.assertEqual(code, runner.EXIT_OK)
        self.assertEqual(res["status"], "succeeded")
        self.assertEqual(res["ready_date"], self.last_iso)
        self.assertEqual(res["target_date"], self.last_iso)
        self.assertEqual(res["calendar_source"], "mongo")
        self.assertEqual(res["sizes"], {"pool": 2, "u2": 2, "u3": 2})    # ST 一只被剔除，其余最后一天 +4% 全入池
        self.assertEqual(res["n_stocks"], 3)
        self.assertEqual(res["listed_date_unknown"], 0)
        self.assertEqual(res["reconcile"], {"n_compared": 3, "n_mismatch": 0, "ok": True})
        build_id = res["dataset"]
        self.assertEqual((lay.current_file).read_text(encoding="utf-8"), build_id)
        self.assertEqual(lay.current_dataset(), lay.datasets_dir / build_id)
        state = json.loads((lay.state_dir / "state.json").read_text(encoding="utf-8"))
        self.assertEqual(state["ready_date"], self.last_iso)
        self.assertEqual(state["current"], build_id)
        self.assertEqual(state["calendar_source"], "mongo")
        self.assertEqual(state["n_stocks"], 3)
        self.assertEqual(state["window_start"], window_start)           # 窗口起点固定不漂移
        self.assertEqual(state["feature_set"], "f158x")
        # 快照与名单
        snap_json = json.loads((lay.snapshots_dir / f"{self.last_iso}.json").read_text(encoding="utf-8"))
        self.assertTrue((lay.snapshots_dir / f"{self.last_iso}.parquet").exists())
        self.assertEqual(snap_json["u2"], ["SH600000", "SH600001"])
        self.assertEqual(snap_json["pool"], ["SH600000", "SH600001"])
        self.assertEqual(snap_json["u3"], ["SH600000", "SH600001"])     # ST 一只连 u3 都进不了
        self.assertEqual(snap_json["n_rows"], 3)
        self.assertEqual(snap_json["date"], self.last_iso)
        # 日历 / 名称 / 对账三份状态文件
        cal = json.loads((lay.state_dir / "calendar.json").read_text(encoding="utf-8"))
        self.assertEqual(cal["calendar"], [d[:4] + "-" + d[4:6] + "-" + d[6:] for d in self.days])
        self.assertTrue(cal["forward"])                                 # 日历多取 40 天做"期望日"判断
        self.assertEqual(cal["ready_date"], self.last_iso)
        names = json.loads((lay.state_dir / "names.json").read_text(encoding="utf-8"))
        self.assertEqual(names["names"], NAMES)
        rec = json.loads((lay.state_dir / "reconcile.json").read_text(encoding="utf-8"))
        self.assertTrue(rec["ok"])
        last_run = json.loads((lay.state_dir / "last_run.json").read_text(encoding="utf-8"))
        self.assertEqual(last_run["status"], "succeeded")
        self.assertGreaterEqual(last_run["duration_s"], 0.0)
        self.assertEqual(last_run["ready_date"], self.last_iso)
        # ---- 第 3 次：数据没变化 -> skipped，不再重建
        n_datasets_before = len([d for d in lay.datasets_dir.iterdir() if d.is_dir()])
        code, res = self._sync(ts, mongo)
        self.assertEqual((code, res["status"]), (runner.EXIT_OK, "skipped"))
        self.assertEqual(res["ready_date"], self.last_iso)
        self.assertEqual(len([d for d in lay.datasets_dir.iterdir() if d.is_dir()]), n_datasets_before)
        # ---- 第 4 次：force 强制重建
        code, res = self._sync(ts, mongo, force=True)
        self.assertEqual((code, res["status"]), (runner.EXIT_OK, "succeeded"))
        dirs = sorted(d.name for d in lay.datasets_dir.iterdir() if d.is_dir())
        self.assertEqual(len(dirs), 2)                                  # 上一版保留，更早的清掉
        self.assertIn(res["dataset"], dirs)
        self.assertEqual((lay.current_file).read_text(encoding="utf-8"), res["dataset"])

    def test_data_set_contents_after_success(self):
        """成功后的数据集可用性抽查：日历文件、instruments 数量、快照 parquet 的列。"""
        lay = self.layout()
        ts = FakeTushare(self.days, basic_until=self.days[-1])
        mongo = FakeMongo(self.mongo_days_iso)
        code, res = self._sync(ts, mongo)
        self.assertEqual(code, runner.EXIT_OK)
        ds = lay.datasets_dir / res["dataset"]
        cal = (ds / "calendars" / "day.txt").read_text(encoding="utf-8").split()
        self.assertEqual(cal[-1], self.last_iso)
        insts = (ds / "instruments" / "all.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(insts), 4)                                 # 3 只股票 + 沪深300
        import pandas as pd

        snap = pd.read_parquet(lay.snapshots_dir / f"{self.last_iso}.parquet")
        self.assertEqual(sorted(snap["instrument"]), sorted(INSTS))
        self.assertIn("close", snap.columns)


class TestFailurePaths(RunnerCase):
    def test_calendar_gap_exits_1(self):
        """交易日历说开市但行情缺了一天：以 1 失败退出，错误信息写明缺口，数据集目录清空。"""
        lay = self.layout()
        ts = FakeTushare(self.days, basic_until=self.days[-1], missing_daily={self.days[1]})
        mongo = FakeMongo(self.mongo_days_iso)
        code, res = self._sync(ts, mongo)
        self.assertEqual(code, runner.EXIT_ERROR)
        self.assertEqual(res["status"], "failed")
        self.assertIn("行情有缺口", res["error"])
        last_run = json.loads((lay.state_dir / "last_run.json").read_text(encoding="utf-8"))
        self.assertEqual(last_run["status"], "failed")
        self.assertFalse(lay.current_file.exists())
        self.assertEqual([d.name for d in lay.datasets_dir.iterdir() if d.is_dir()], [])

    def test_busy_when_lock_is_held(self):
        """已有流水线在跑（文件锁被占）：以 3 退出，不写 last_run.json。"""
        from filelock import FileLock

        lay = self.layout()
        lay.state_dir.mkdir(parents=True)
        lock = FileLock(str(lay.state_dir / "pipeline.lock"))
        lock.acquire()
        self.addCleanup(lock.release)
        ts = FakeTushare(self.days, basic_until=self.days[-1])
        mongo = FakeMongo(self.mongo_days_iso)
        code, res = self._sync(ts, mongo)
        self.assertEqual((code, res["status"]), (runner.EXIT_BUSY, "busy"))
        self.assertFalse((lay.state_dir / "last_run.json").exists())

    def test_mongo_down_falls_back_to_tushare_calendar(self):
        """Mongo 不可用：交易日历回退 Tushare trade_cal，流程照常成功，来源标记为 tushare。"""
        lay = self.layout()
        ts = FakeTushare(self.days, basic_until=self.days[-1])
        mongo = FakeMongo([], up=False)
        code, res = self._sync(ts, mongo)
        self.assertEqual((code, res["status"]), (runner.EXIT_OK, "succeeded"))
        self.assertEqual(res["calendar_source"], "tushare")
        state = json.loads((lay.state_dir / "state.json").read_text(encoding="utf-8"))
        self.assertEqual(state["calendar_source"], "tushare")
        self.assertIsNone(res["reconcile"])                             # 没有 Mongo 就不对账
        names = json.loads((lay.state_dir / "names.json").read_text(encoding="utf-8"))
        self.assertEqual(names["names"], {})                            # 基础信息来自 Mongo，此时为空
        self.assertTrue(mongo.closed)                                   # 连接被正常关闭


if __name__ == "__main__":
    unittest.main()
