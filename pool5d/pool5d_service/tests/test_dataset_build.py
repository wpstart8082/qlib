"""dataset_build 与 layout 的单元测试：前复权换算、bin/instruments 落盘、qlib 可读性、current 切换辅助。

前复权口径（dataset_build 模块约定）：OHLC × F(t)/F(最新因子)，F 按交易日取值、向前填充，
早于首个因子日 F 记 1.0；volume 手→股 ×100，amount 千元→元 ×1000。测试里的期望值都按该
公式独立重算，不引用被测函数。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from pool5d.config import Paths
from pool5d.data_ext import read_bin
from pool5d_service.pipeline.dataset_build import BENCH, build_dataset, prep_daily, prep_factors, qfq_factors
from pool5d_service.pipeline.layout import Layout
from pool5d_service.tests.helpers import ServiceCase

CAL = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]      # 5 个交易日


def _noop(_msg: str) -> None:
    pass


def expected_qfq(date_ints, factor_dates, factor_values):
    """独立实现模块口径：F(t) = 首个因子日之前记 1.0，否则最近一个 <= t 的因子值；前复权 = F(t)/F(最新)。"""
    anchor = float(factor_values[-1])
    out = []
    for d in date_ints:
        f = 1.0
        for fd, fv in zip(factor_dates, factor_values):
            if fd <= d:
                f = float(fv)
        out.append(f / anchor if anchor > 0 else 1.0)
    return np.array(out, dtype=np.float64)


def make_daily() -> pd.DataFrame:
    """行情帧：600000 五天（含 d3 重复行、一条日历外行）、600001 四天（d3 停牌、无因子）、
    600004 五天（单因子行、一条收盘价为 0 的坏行）、指数与北交所各一行（应被过滤）。"""
    def row(ts, d, o, h, l, c, vol=15000.0, amt=15600.0):
        return {"ts_code": ts, "trade_date": d, "open": o, "high": h, "low": l, "close": c, "pre_close": c, "vol": vol, "amount": amt}

    rows = []
    days = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]
    for d, c in zip(days, [10.0, 11.0, 12.0, 13.0, 14.0]):
        rows.append(row("600000.SH", d, c - 0.5, c + 1.0, c - 1.0, c))
    rows.append(row("600000.SH", "2024-01-04", 12.3, 12.3, 12.3, 12.5))        # d3 的重复行，取最后一行
    rows.append(row("600000.SH", "2024-01-06", 1.0, 1.0, 1.0, 1.0))            # 周六，日历外
    for d, c in zip(["2024-01-02", "2024-01-03", "2024-01-05", "2024-01-08"], [20.0, 21.0, 22.0, 23.0]):
        rows.append(row("600001.SH", d, c - 0.5, c + 1.0, c - 1.0, c))         # 01-04 停牌：没有行情行
    for d, c in zip(days, [30.0, 30.0, 30.0, 30.0, 31.0]):
        rows.append(row("600004.SH", d, c - 0.5, c + 1.0, c - 1.0, c))
    rows.append(row("600004.SH", "2024-01-07", 0.0, 0.0, 0.0, 0.0))            # 收盘价 0：直接剔除
    rows.append(row("000300.SH", "2024-01-02", 4000.0, 4000.0, 4000.0, 4000.0))  # 指数：过滤
    rows.append(row("430047.BJ", "2024-01-02", 5.0, 5.0, 5.0, 5.0))            # 北交所：过滤
    return pd.DataFrame(rows)


def make_factors() -> pd.DataFrame:
    return pd.DataFrame({
        "ts_code": ["600000.SH", "600000.SH", "600004.SH"],
        "trade_date": ["2024-01-03", "2024-01-05", "2024-01-02"],
        "adj_factor": [2.0, 4.0, 1.0],
    })


def make_bench() -> pd.DataFrame:
    rows = [{"date": d, "open": c - 5.0, "high": c + 10.0, "low": c - 10.0, "close": c, "volume": 1.0e9, "amount": 4.0e12}
            for d, c in zip(CAL, [4000.0, 4010.0, 4005.0, 4030.0, 4040.0])]
    rows.append({"date": "2024-01-04", "open": 1.0, "high": 1.0, "low": 1.0, "close": 9999.0, "volume": 1.0, "amount": 1.0})  # 重复行取后值
    rows.append({"date": "2024-01-06", "open": 1.0, "high": 1.0, "low": 1.0, "close": 5000.0, "volume": 1.0, "amount": 1.0})  # 日历外
    return pd.DataFrame(rows)


class TestQfqFactors(unittest.TestCase):
    def test_forward_fill_and_anchor(self):
        """F(t) 向前填充、早于首个因子日记 1.0、统一除以最新因子。"""
        f = qfq_factors(np.array([20240102, 20240103, 20240104, 20240105, 20240108]),
                        np.array([20240103, 20240105]), np.array([2.0, 4.0]))
        np.testing.assert_allclose(f, expected_qfq(
            [20240102, 20240103, 20240104, 20240105, 20240108], [20240103, 20240105], [2.0, 4.0]), atol=0)
        self.assertAlmostEqual(f[0], 0.25)     # F=1.0（早于首个因子日） / 4.0
        self.assertAlmostEqual(f[1], 0.5)      # F=2.0 / 4.0
        self.assertAlmostEqual(f[2], 0.5)      # F 向前填充到 2.0
        self.assertEqual(f[3], 1.0)

    def test_anchor_zero_falls_back_to_ones(self):
        """最新因子为 0（坏数据）时不做除法，因子全部记 1.0。"""
        f = qfq_factors(np.array([1, 2, 3]), np.array([2, 3]), np.array([2.0, 0.0]))
        np.testing.assert_array_equal(f, np.ones(3))


class TestPrep(unittest.TestCase):
    def test_prep_daily_filters_and_dedups(self):
        """只留沪深 A 股；close 缺失/<=0 剔除；(inst, d) 重复取最后一行；日期统一成 YYYYMMDD 并排序。"""
        df = prep_daily(make_daily())
        self.assertEqual(set(df["inst"]), {"SH600000", "SH600001", "SH600004"})
        self.assertEqual(len(df), 6 + 4 + 5)                       # 600000 含日历外的周六行（prep 不做日历过滤）
        g = df[df["inst"] == "SH600000"]
        self.assertEqual(g["d"].tolist(), ["20240102", "20240103", "20240104", "20240105", "20240106", "20240108"])
        self.assertEqual(float(g["close"].iloc[2]), 12.5)          # 重复行保留最后一行
        self.assertEqual(sorted(g["d"].tolist()), g["d"].tolist())  # 已排序
        # 指数、北交所、收盘价 0、NaN 收盘的行都不在
        self.assertNotIn("SH000300", set(df["inst"]))
        self.assertNotIn("BJ430047", set(df["inst"]))

    def test_prep_daily_drops_nan_close(self):
        df = make_daily()
        df.loc[len(df)] = {"ts_code": "600000.SH", "trade_date": "2024-01-08", "open": np.nan, "high": np.nan,
                           "low": np.nan, "close": np.nan, "pre_close": np.nan, "vol": 1.0, "amount": 1.0}
        out = prep_daily(df)
        g = out[out["inst"] == "SH600000"]
        self.assertEqual(len(g), 6)                                # NaN 收盘的那行被剔除（不是 7 行）

    def test_prep_factors_groups_and_sorts(self):
        fac = prep_factors(make_factors())
        self.assertEqual(set(fac), {"SH600000", "SH600004"})
        d, v = fac["SH600000"]
        np.testing.assert_array_equal(d, np.array([20240103, 20240105], dtype=np.int64))
        np.testing.assert_array_equal(v, np.array([2.0, 4.0]))
        d4, v4 = fac["SH600004"]
        self.assertEqual((d4.tolist(), v4.tolist()), ([20240102], [1.0]))
        self.assertEqual(prep_factors(None), {})
        self.assertEqual(prep_factors(pd.DataFrame()), {})


class TestBuildDataset(ServiceCase):
    def _build(self, daily=None, factors=None, bench=None, calendar=None):
        out = self.root / "ds"
        res = build_dataset(daily if daily is not None else make_daily(), factors, calendar or CAL, out,
                            bench_bars=bench, log=_noop)
        return out, res

    def test_bins_values_and_units(self):
        """bin 内容逐格核对：OHLC×因子、vol×100、amount×1000、无因子按 1.0、停牌日 NaN、起始下标正确。"""
        ds, res = self._build(factors=make_factors(), bench=make_bench())
        # SH600000：因子 [0.25, 0.5, 0.5, 1.0, 1.0]（独立按口径公式重算）
        f = expected_qfq([20240102, 20240103, 20240104, 20240105, 20240108], [20240103, 20240105], [2.0, 4.0])
        raw_close = np.array([10.0, 11.0, 12.5, 13.0, 14.0])       # d3 取重复行的 12.5
        start, close = read_bin(ds / "features" / "sh600000" / "close.day.bin")
        self.assertEqual(start, 0)
        np.testing.assert_allclose(close, (raw_close * f).astype(np.float32), rtol=0, atol=0)
        _, factor = read_bin(ds / "features" / "sh600000" / "factor.day.bin")
        np.testing.assert_allclose(factor, f.astype(np.float32), rtol=0, atol=0)
        _, volume = read_bin(ds / "features" / "sh600000" / "volume.day.bin")
        np.testing.assert_allclose(volume, np.full(5, 15000.0 * 100.0, dtype=np.float32), rtol=0, atol=0)   # 手 -> 股
        _, amount = read_bin(ds / "features" / "sh600000" / "amount.day.bin")
        np.testing.assert_allclose(amount, np.full(5, 15600.0 * 1000.0, dtype=np.float32), rtol=0, atol=0)  # 千元 -> 元
        _, open_ = read_bin(ds / "features" / "sh600000" / "open.day.bin")
        raw_open = np.array([9.5, 10.5, 12.3, 12.5, 13.5])         # d3 的开盘价取重复行的 12.3
        np.testing.assert_allclose(open_, (raw_open * f).astype(np.float32), rtol=0, atol=0)
        # SH600001：没有复权因子 -> 因子 1.0、价格原样；d3 停牌补 NaN
        start, close = read_bin(ds / "features" / "sh600001" / "close.day.bin")
        self.assertEqual(start, 0)
        expected = np.array([20.0, 21.0, np.nan, 22.0, 23.0], dtype=np.float32)
        np.testing.assert_allclose(close, expected, rtol=0, atol=0, equal_nan=True)
        _, factor = read_bin(ds / "features" / "sh600001" / "factor.day.bin")
        np.testing.assert_array_equal(factor, np.array([1.0, 1.0, np.nan, 1.0, 1.0], dtype=np.float32))
        # SH600004：只有 d1 的因子行且为 1.0，价格不变
        _, close = read_bin(ds / "features" / "sh600004" / "close.day.bin")
        np.testing.assert_allclose(close, np.array([30.0, 30.0, 30.0, 30.0, 31.0], dtype=np.float32), rtol=0, atol=0)
        # 基准指数：不复权，factor 恒 1；重复行取后值 9999
        start, close = read_bin(ds / "features" / BENCH.lower() / "close.day.bin")
        self.assertEqual(start, 0)
        np.testing.assert_allclose(close, np.array([4000.0, 4010.0, 9999.0, 4030.0, 4040.0], dtype=np.float32), rtol=0, atol=0)
        _, factor = read_bin(ds / "features" / BENCH.lower() / "factor.day.bin")
        np.testing.assert_array_equal(factor, np.ones(5, dtype=np.float32))
        # 统计信息
        info = res["info"]
        self.assertEqual(info["n_stocks"], 3)
        self.assertEqual(info["n_instruments"], 4)                 # 3 只股票 + 指数
        self.assertEqual(info["n_rows"], 14)
        self.assertEqual(info["n_rows_outside_calendar"], 1)       # 周六那行
        self.assertEqual(info["n_rows_without_factor"], 4)         # SH600001 的 4 行
        self.assertEqual((info["calendar_first"], info["calendar_last"]), (CAL[0], CAL[-1]))
        self.assertEqual(res["first_days"], {i: CAL[0] for i in ("SH600000", "SH600001", "SH600004")})

    def test_bin_starts_after_calendar_prefix(self):
        """股票不在日历首日开始时，bin 的起始下标指向它的第一个交易日，之前的格子在 bin 外。"""
        daily = make_daily()
        daily = daily[daily["trade_date"] != "2024-01-02"]         # 三只股票都从 d2 开始
        ds, _res = self._build(daily=daily)
        for inst in ("SH600001",):
            start, close = read_bin(ds / "features" / inst.lower() / "close.day.bin")
            self.assertEqual(start, 1)
            self.assertEqual(len(close), 4)
        lines = (ds / "instruments" / "all.txt").read_text(encoding="utf-8").splitlines()
        row = {l.split("\t")[0]: l.split("\t")[1:] for l in lines}
        self.assertEqual(row["SH600000"][0], CAL[1])               # instruments 里的起始日 = 它的第一个交易日

    def test_calendar_and_instruments_files(self):
        """calendars/day.txt 逐行等于日历；instruments/all.txt 排序、三列、起止日正确。"""
        ds, _res = self._build(factors=make_factors(), bench=make_bench())
        self.assertEqual((ds / "calendars" / "day.txt").read_text(encoding="utf-8"), "\n".join(CAL) + "\n")
        lines = (ds / "instruments" / "all.txt").read_text(encoding="utf-8").splitlines()
        rows = [tuple(l.split("\t")) for l in lines]
        self.assertEqual([r[0] for r in rows], sorted([r[0] for r in rows]))
        self.assertEqual(rows, [("SH000300", CAL[0], CAL[-1]), ("SH600000", CAL[0], CAL[-1]),
                                ("SH600001", CAL[0], CAL[-1]), ("SH600004", CAL[0], CAL[-1])])

    def test_suspended_day_has_no_row_value_but_bin_covers_span(self):
        """停牌日不写行情值（bin 内补 NaN），且 bin 覆盖该股第一个到最后一个交易日。"""
        ds, _res = self._build(factors=make_factors())
        start, close = read_bin(ds / "features" / "sh600001" / "close.day.bin")
        self.assertEqual((start, len(close)), (0, 5))
        self.assertTrue(np.isnan(close[2]))
        self.assertFalse(np.isnan(close[[0, 1, 3, 4]]).any())

    def test_empty_inputs_raise(self):
        """空日历、或窗口内没有任何沪深 A 股行情时报错。"""
        with self.assertRaises(ValueError):
            build_dataset(make_daily(), None, [], self.root / "ds", log=_noop)
        with self.assertRaises(ValueError):
            build_dataset(make_daily()[make_daily()["ts_code"].isin(["000300.SH", "430047.BJ"])], None, CAL,
                          self.root / "ds", log=_noop)

    def test_qlib_loads_dataset_and_features(self):
        """数据集能被 qlib.init(provider_uri) 加载：D.features 读回 float32 的前复权价与原值量。"""
        ds, _res = self._build(factors=make_factors())
        from qlib.data import D

        from pool5d.bootstrap import init_qlib

        paths = Paths(repo_root=self.root, base_dir=ds, data_root=self.root / "data", ext_dir=ds,
                      ext_raw_dir=self.root / "raw", feature_dir=self.root / "feat", pool_dir=self.root / "pool",
                      outputs_dir=self.root / "outputs")
        init_qlib(paths, kernels=1)
        df = D.features(["SH600000", "SH600001"], ["$close", "$volume", "$amount", "$factor"],
                        start_time=CAL[0], end_time=CAL[-1], freq="day")
        got = df["$close"].unstack("instrument")
        f = expected_qfq([20240102, 20240103, 20240104, 20240105, 20240108], [20240103, 20240105], [2.0, 4.0])
        exp600 = (np.array([10.0, 11.0, 12.5, 13.0, 14.0]) * f).astype(np.float32)
        np.testing.assert_allclose(got["SH600000"].to_numpy(dtype=np.float32), exp600, rtol=1e-6)
        exp601 = np.array([20.0, 21.0, np.nan, 22.0, 23.0], dtype=np.float32)
        np.testing.assert_allclose(got["SH600001"].to_numpy(dtype=np.float32), exp601, rtol=1e-6, equal_nan=True)
        self.assertEqual(df["$close"].to_numpy().dtype, np.float32)     # bin 按 float32 落盘
        vol = df["$volume"].unstack("instrument")["SH600000"].to_numpy()
        np.testing.assert_allclose(vol, np.full(5, 1_500_000.0), rtol=1e-6)     # 手 -> 股
        amt = df["$amount"].unstack("instrument")["SH600000"].to_numpy()
        np.testing.assert_allclose(amt, np.full(5, 15_600_000.0), rtol=1e-6)    # 千元 -> 元


class TestLayout(ServiceCase):
    def test_directory_convention(self):
        """数据卷的目录约定：raw 层、产物层、状态层都在 data_dir 下。"""
        lay = Layout(self.root / "data")
        self.assertEqual(lay.raw_dir, self.root / "data" / "raw")
        self.assertEqual(lay.daily_dir, self.root / "data" / "raw" / "daily")
        self.assertEqual(lay.factor_dir, self.root / "data" / "raw" / "adj_factor")
        self.assertEqual(lay.ext_raw_dir, self.root / "data" / "raw" / "ext_raw")
        self.assertEqual(lay.datasets_dir, self.root / "data" / "datasets")
        self.assertEqual(lay.snapshots_dir, self.root / "data" / "snapshots")
        self.assertEqual(lay.pool_dir, self.root / "data" / "pool")
        self.assertEqual(lay.state_dir, self.root / "data" / "state")
        self.assertEqual(lay.current_file, self.root / "data" / "datasets" / "CURRENT")

    def test_current_dataset_validation(self):
        """current 指向的目录必须含 calendars/day.txt，否则视为不可用返回 None。"""
        lay = Layout(self.root / "data")
        self.assertIsNone(lay.current_dataset())                   # 没有 CURRENT 文件
        lay.datasets_dir.mkdir(parents=True)
        lay.current_file.write_text("ds1", encoding="utf-8")
        (lay.datasets_dir / "ds1").mkdir()
        self.assertIsNone(lay.current_dataset())                   # 目录不完整
        (lay.datasets_dir / "ds1" / "calendars").mkdir()
        (lay.datasets_dir / "ds1" / "calendars" / "day.txt").write_text("2024-01-02\n", encoding="utf-8")
        self.assertEqual(lay.current_dataset(), lay.datasets_dir / "ds1")

    def test_paths_maps_pool5d_paths(self):
        """Layout.paths：base_dir = ext_dir = 数据集目录，ext_raw_dir/pool_dir 回到数据卷。"""
        lay = Layout(self.root / "data")
        ds = self.root / "data" / "datasets" / "b1"
        p = lay.paths(ds, self.root)
        self.assertIsInstance(p, Paths)
        self.assertEqual((p.repo_root, p.base_dir, p.ext_dir), (self.root, ds, ds))
        self.assertEqual(p.ext_raw_dir, self.root / "data" / "raw" / "ext_raw")
        self.assertEqual(p.pool_dir, self.root / "data" / "pool")
        self.assertEqual(p.mlruns_dir, self.root / "data" / "outputs" / "mlruns")


if __name__ == "__main__":
    unittest.main()
