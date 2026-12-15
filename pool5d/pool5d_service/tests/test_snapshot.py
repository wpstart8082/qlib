"""snapshot 的单元测试：快照日期窗口、裁剪、按 bin 读名单、原子落盘，以及 qlib 实算的快照特征
与 predict.live_features 即时计算逐格一致（float32）。"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from pool5d.config import Paths
from pool5d.data_ext import write_bin
from pool5d_service.pipeline.layout import Layout
from pool5d_service.pipeline.snapshot import (
    LOOKBACK_DAYS,
    complete_from,
    days_to_build,
    flags_on_day,
    load_snapshot_frame,
    prune_snapshots,
    write_json_atomic,
    write_snapshots,
)
from pool5d_service.tests.helpers import ServiceCase

CAL = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2024-01-02", periods=30)]
CAL200 = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2024-01-02", periods=200)]
INSTS3 = ["SH600000", "SH600001", "SH600004"]


def _noop(_msg: str) -> None:
    pass


def _write_day_file(snapshots_dir: Path, day: str) -> None:
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    (snapshots_dir / f"{day}.parquet").write_bytes(b"x")
    (snapshots_dir / f"{day}.json").write_text("{}", encoding="utf-8")


class TestCompleteFrom(unittest.TestCase):
    def test_first_day_with_full_lookback(self):
        """第一个"回看完整"的交易日 = 窗口起点 + LOOKBACK_DAYS 自然日之后（含当天）的第一个交易日。"""
        # 2024-01-02 + 150 天 = 2024-05-31（周五，闰年），落在 200 日的日历里
        self.assertEqual((pd.Timestamp(CAL200[0]) + pd.Timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%d"),
                         "2024-05-31")
        self.assertEqual(complete_from(CAL200, CAL200[0]), "2024-05-31")
        # 反推窗口起点使 limit 恰好落在周六（06-01）：取其后第一个交易日（06-03 周一）
        window = (pd.Timestamp("2024-06-01") - pd.Timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%d")
        self.assertEqual(complete_from(CAL200, window), "2024-06-03")

    def test_calendar_too_short_falls_back_to_last_day(self):
        """日历太短（没有一个日期回看完整）时退回最后一天（空日历由 days_to_build 的前置守卫拦下）。"""
        self.assertEqual(complete_from(CAL[:3], CAL[0]), CAL[2])
        self.assertEqual(complete_from(CAL[:1], CAL[0]), CAL[0])


class TestDaysToBuild(ServiceCase):
    def test_recompute_tail_plus_missing_files(self):
        """最近 recompute_days 个交易日重算，其余只补缺快照文件的；起点受回看完整日与 keep_days 共同约束。"""
        snaps = self.root / "snaps"
        # 回看完整的起点 = 2024-01-02 + 150 天后的第一个交易日（约 idx 125），比 keep_days 的起点早
        self.assertLess(CAL200.index(complete_from(CAL200, CAL200[0])), 190)
        for k in (190, 192):                                        # 已有快照：idx 190、192
            _write_day_file(snaps, CAL200[k])
        # keep_days=10 -> 起点 idx 190；recompute=3 -> 最后 3 天必算，其余只补缺
        got = days_to_build(CAL200, CAL200[0], recompute_days=3, keep_days=10, snapshots_dir=snaps)
        self.assertEqual([CAL200.index(d) for d in got], [191, 193, 194, 195, 196, 197, 198, 199])

    def test_lookback_incomplete_days_excluded(self):
        """回看还不完整的日期（日历太短）不出快照：只剩最后一天在重算窗口里。"""
        got = days_to_build(CAL, CAL[0], recompute_days=3, keep_days=120, snapshots_dir=self.root / "empty")
        self.assertEqual(got, [CAL[-1]])                            # complete_from 退到日历最后一天

    def test_keep_days_bounds_the_window(self):
        """keep_days 更小时窗口被裁到最近 keep_days 个交易日。"""
        snaps = self.root / "snaps"
        for k in (190, 192):
            _write_day_file(snaps, CAL200[k])
        got = days_to_build(CAL200, CAL200[0], recompute_days=3, keep_days=5, snapshots_dir=snaps)
        self.assertEqual([CAL200.index(d) for d in got], [195, 196, 197, 198, 199])
        # 回看完整日早于窗口起点之外（window_start 很早）：起点只由 keep_days 决定
        got2 = days_to_build(CAL200, "2010-01-01", recompute_days=3, keep_days=5, snapshots_dir=snaps)
        self.assertEqual([CAL200.index(d) for d in got2], [195, 196, 197, 198, 199])

    def test_empty_calendar(self):
        self.assertEqual(days_to_build([], "2010-01-01", 3, 120, self.root), [])


class TestPruneSnapshots(ServiceCase):
    def test_keeps_newest_pairs(self):
        """只保留最近 keep_days 个交易日的 parquet + json 对，返回删除的个数。"""
        snaps = self.root / "snaps"
        for day in CAL[:5]:
            _write_day_file(snaps, day)
        removed = prune_snapshots(snaps, keep_days=2)
        self.assertEqual(removed, 3)
        self.assertEqual(sorted(p.stem for p in snaps.glob("*.parquet")), [CAL[3], CAL[4]])
        self.assertEqual(sorted(p.stem for p in snaps.glob("*.json")), [CAL[3], CAL[4]])

    def test_nothing_to_prune(self):
        snaps = self.root / "snaps"
        for day in CAL[:2]:
            _write_day_file(snaps, day)
        self.assertEqual(prune_snapshots(snaps, keep_days=2), 0)
        self.assertEqual(prune_snapshots(snaps, keep_days=120), 0)


class TestFlagsOnDay(ServiceCase):
    def setUp(self):
        super().setUp()
        ds = self.root / "ds"
        (ds / "calendars").mkdir(parents=True)
        (ds / "calendars" / "day.txt").write_text("\n".join(CAL) + "\n", encoding="utf-8")
        (ds / "instruments").mkdir(parents=True)
        rows = [f"{i}\t{CAL[0]}\t{CAL[-1]}" for i in INSTS3 + ["SH000300"]]
        (ds / "instruments" / "all.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
        write_bin(ds / "features" / "sh600000" / "u2.day.bin", 0, np.ones(len(CAL)))
        one = np.full(len(CAL), np.nan)
        one[3] = 1.0
        write_bin(ds / "features" / "sh600001" / "u2.day.bin", 0, one)
        write_bin(ds / "features" / "sh600004" / "u2.day.bin", 2, np.array([0.0, 1.0, 1.0, 1.0]))   # 覆盖 idx 2..5
        write_bin(ds / "features" / "sh000300" / "pool.day.bin", 0, np.ones(len(CAL)))
        self.ds = ds

    def test_members_and_coverage_edges(self):
        """名单直接读 bin：只算股票、bin 覆盖不到该日（起点外 / 越过终点）的不算。"""
        self.assertEqual(flags_on_day(self.ds, CAL, CAL[3], "u2"), INSTS3)      # 三只都在（SH600004 覆盖 2..5）
        self.assertEqual(flags_on_day(self.ds, CAL, CAL[1], "u2"), ["SH600000"])  # SH600004 的 bin 还没开始
        self.assertEqual(flags_on_day(self.ds, CAL, CAL[7], "u2"), ["SH600000"])  # SH600004 的 bin 已结束
        self.assertEqual(flags_on_day(self.ds, CAL, CAL[3], "pool"), [])          # 只有指数写了 pool bin -> 空
        self.assertEqual(flags_on_day(self.ds, CAL, CAL[0], "u2"), ["SH600000"])


class TestWriteSnapshots(ServiceCase):
    def setUp(self):
        super().setUp()
        ds = self.root / "ds"
        (ds / "calendars").mkdir(parents=True)
        (ds / "calendars" / "day.txt").write_text("\n".join(CAL) + "\n", encoding="utf-8")
        (ds / "instruments").mkdir(parents=True)
        rows = [f"{i}\t{CAL[0]}\t{CAL[-1]}" for i in INSTS3]
        (ds / "instruments" / "all.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
        write_bin(ds / "features" / "sh600000" / "u2.day.bin", 0, np.ones(len(CAL)))
        write_bin(ds / "features" / "sh600000" / "u3.day.bin", 0, np.ones(len(CAL)))
        write_bin(ds / "features" / "sh600000" / "pool.day.bin", 0, np.ones(len(CAL)))
        write_bin(ds / "features" / "sh600001" / "u2.day.bin", 0, np.zeros(len(CAL)))
        write_bin(ds / "features" / "sh600001" / "u3.day.bin", 0, np.ones(len(CAL)))
        write_bin(ds / "features" / "sh600001" / "pool.day.bin", 0, np.zeros(len(CAL)))
        write_bin(ds / "features" / "sh600004" / "u2.day.bin", 0, np.zeros(len(CAL)))
        write_bin(ds / "features" / "sh600004" / "u3.day.bin", 0, np.ones(len(CAL)))
        write_bin(ds / "features" / "sh600004" / "pool.day.bin", 0, np.zeros(len(CAL)))
        self.ds = ds
        self.layout = Layout(self.root / "data")

    @staticmethod
    def _frame(day: str) -> pd.DataFrame:
        idx = pd.MultiIndex.from_product([[pd.Timestamp(day)], INSTS3], names=["datetime", "instrument"])
        return pd.DataFrame({"close": [10.0, 20.0, 30.0], "amount": [3.0e8, 5.0e8, 7.0e8]}, index=idx)

    def test_pairs_written_atomically_with_meta(self):
        """快照 parquet + 名单 json 成对落盘（临时文件不残留），meta 里的名单来自 bin。"""
        days = CAL[:3]
        frames = {d: self._frame(d) for d in days}
        written = write_snapshots(frames, self.layout, self.ds, CAL, "f158x", keep_days=120, log=_noop)
        self.assertEqual([w["date"] for w in written], days)
        snaps = self.layout.snapshots_dir
        self.assertEqual(sorted(p.stem for p in snaps.glob("*.parquet")), days)
        self.assertEqual(list(snaps.glob("*.tmp")), [])             # 原子写：没有半成品
        df = pd.read_parquet(snaps / f"{days[0]}.parquet")
        self.assertEqual(df["instrument"].tolist(), INSTS3)         # 排好序的 index
        self.assertEqual(sorted(df.columns), ["amount", "close", "instrument"])
        meta = json.loads((snaps / f"{days[0]}.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["date"], days[0])
        self.assertEqual(meta["u2"], ["SH600000"])                  # 只有 SH600000 的 u2 是 1
        self.assertEqual(meta["u3"], INSTS3)
        self.assertEqual(meta["pool"], ["SH600000"])
        self.assertEqual((meta["u2_size"], meta["pool_size"], meta["n_rows"]), (1, 1, 3))
        self.assertEqual(meta["feature_set"], "f158x")
        self.assertEqual(meta["dataset"], self.ds.name)
        self.assertTrue(meta["built_at"])
        for w in written:
            self.assertEqual((w["n_rows"], w["u2_size"], w["pool_size"]), (3, 1, 1))

    def test_empty_day_skipped_and_prune_applied(self):
        """没有行情的交易日跳过（不落文件）；写完按 keep_days 裁掉最旧的。"""
        frames = {d: self._frame(d) for d in CAL[:3]}
        frames[CAL[1]] = pd.DataFrame()                             # 当天没有任何有行情的股票
        written = write_snapshots(frames, self.layout, self.ds, CAL, "f158x", keep_days=2, log=_noop)
        self.assertEqual([w["date"] for w in written], [CAL[0], CAL[2]])
        snaps = self.layout.snapshots_dir
        self.assertEqual(sorted(p.stem for p in snaps.glob("*.parquet")), [CAL[0], CAL[2]])   # keep_days=2，本来就只有两个
        self.assertFalse((snaps / f"{CAL[1]}.parquet").exists())
        self.assertFalse((snaps / f"{CAL[1]}.json").exists())
        # 三个整天 + keep_days=2：最旧的一天连 parquet 带 json 一起被裁
        frames3 = {d: self._frame(d) for d in CAL[:3]}
        write_snapshots(frames3, self.layout, self.ds, CAL, "f158x", keep_days=2, log=_noop)
        self.assertEqual(sorted(p.stem for p in snaps.glob("*.parquet")), [CAL[1], CAL[2]])
        self.assertEqual(sorted(p.stem for p in snaps.glob("*.json")), [CAL[1], CAL[2]])


class TestWriteJsonAtomic(ServiceCase):
    def test_roundtrip_and_no_tmp(self):
        """json 原子写：中文不转义、父目录自动创建、临时文件不残留。"""
        p = self.root / "a" / "b" / "x.json"
        write_json_atomic({"date": "2024-01-02", "名": "贵州茅台"}, p)
        obj = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(obj["名"], "贵州茅台")
        self.assertEqual(list(p.parent.glob("*.tmp")), [])


class TestLoadSnapshotFrame(ServiceCase):
    """qlib 实算：快照丢掉停牌行，且与 predict.live_features 即时算出的同一列逐格一致。"""

    DAYS = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2023-06-01", periods=120)]

    def setUp(self):
        super().setUp()
        ds = self.root / "ds"
        cal = self.DAYS
        (ds / "calendars").mkdir(parents=True)
        (ds / "calendars" / "day.txt").write_text("\n".join(cal) + "\n", encoding="utf-8")
        (ds / "instruments").mkdir(parents=True)
        (ds / "instruments" / "all.txt").write_text(
            "".join(f"{i}\t{cal[0]}\t{cal[-1]}\n" for i in INSTS3), encoding="utf-8")
        rng = np.random.default_rng(7)
        for k, inst in enumerate(INSTS3):
            close = (10.0 + 5.0 * k) * np.cumprod(1.0 + rng.normal(0.0, 0.01, len(cal)))
            df = pd.DataFrame({"open": close * 0.99, "high": close * 1.01, "low": close * 0.98, "close": close,
                               "volume": rng.uniform(2e6, 2e7, len(cal)), "factor": 1.0,
                               "circ_mv": 5.0e9 + 1.0e9 * k, "turnover_rate": 1.5, "volume_ratio": 1.0})
            df["amount"] = close * df["volume"]
            if inst == "SH600004":                                  # 只有这一只在末日停牌
                df.loc[len(df) - 1, ["open", "high", "low", "close", "volume", "amount"]] = np.nan
            d = ds / "features" / inst.lower()
            for col in df.columns:
                write_bin(d / f"{col}.day.bin", 0, df[col].to_numpy(dtype=float))
        self.ds = ds
        self.paths = Paths(repo_root=self.root, base_dir=ds, data_root=self.root / "data", ext_dir=ds,
                           ext_raw_dir=self.root / "raw", feature_dir=self.root / "feat",
                           pool_dir=self.root / "pool", outputs_dir=self.root / "outputs")

    def test_matches_live_features(self):
        from pool5d.features import feature_fields
        from pool5d.predict import live_features

        last = self.DAYS[-1]
        frames = load_snapshot_frame(self.paths, "f158x", [last], workers=1, log=_noop)
        self.assertEqual(list(frames), [last])
        snap = frames[last]
        self.assertEqual(list(snap.index.names), ["instrument", "datetime"])
        # 停牌的 SH600004（末日 close 为 NaN）被丢掉
        self.assertEqual(sorted(set(snap.index.get_level_values("instrument"))), ["SH600000", "SH600001"])
        self.assertFalse(np.isnan(snap["close"].to_numpy(dtype=float)).any())
        # 与即时计算同一列完全一致（float32）：全部基础特征 + close 明细（快照不含截面排名 P_RANK_*）
        day, _xwin, missing = live_features(INSTS3, "f158x", last)
        self.assertEqual(missing, ["SH600004"])
        self.assertTrue(any(c.startswith("P_RANK_") for c in day.columns))
        names, _exprs = feature_fields("f158x")                     # 不含 P_RANK_* 的基础特征列
        common = list(names) + ["close"]
        a = snap[common].sort_index()
        b = day[common].swaplevel().sort_index()                    # live_features 的 index 是 (datetime, instrument)
        self.assertEqual(list(a.index), list(b.index))
        np.testing.assert_array_equal(a.to_numpy(dtype=np.float32), b.to_numpy(dtype=np.float32),
                                      err_msg="快照特征应与 live_features 即时计算逐格一致")
        self.assertEqual(len(a), 2)


if __name__ == "__main__":
    unittest.main()
