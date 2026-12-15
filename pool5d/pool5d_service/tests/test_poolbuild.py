"""poolbuild 的单元测试：listed_offsets 的推算口径、offset 对股票池成员的影响、pool.parquet 明细。

期望值独立按公式重算：日历覆盖到上市日时偏移 = 首个交易日与上市日之间的交易日数，
覆盖不到时 = 自然日差 × 0.66；建池结果与 pool5d.pool 自己的 eval_instrument 对照。
"""

from __future__ import annotations

import sys
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from pool5d.config import Paths
from pool5d.data_ext import read_bin, write_bin
from pool5d.pool import PoolParams, eval_instrument, feature_dir
from pool5d_service.pipeline.poolbuild import build_pool, listed_offsets, pool_detail
from pool5d_service.tests.helpers import ServiceCase

CAL = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2024-01-02", periods=20)]
CAL70 = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2023-09-01", periods=70)]


def _noop(_msg: str) -> None:
    pass


def make_basic(rows: list[tuple[str, str | None]]) -> pd.DataFrame:
    return pd.DataFrame([{"inst": i, "name": "股票", "list_date": ld} for i, ld in rows])


class TestListedOffsets(ServiceCase):
    def test_listed_inside_window_counts_trading_days(self):
        """上市日在日历内：偏移 = 上市日到窗口内首个交易日之间的交易日数（独立按定义重算）。"""
        first = CAL[5]
        basic = make_basic([("SH600000", CAL[2].replace("-", ""))])
        offsets, unknown = listed_offsets({inst: first for inst in ("SH600000", "SH600001")}, basic, CAL, 60)
        expected = CAL.index(first) - CAL.index(CAL[2])            # 独立计算：两个日期之间的交易日数
        self.assertEqual(offsets["SH600000"], expected)
        self.assertEqual(offsets["SH600000"], 3)
        # 窗口内才上市的股票偏移为 0；上市晚于窗口内首日也是 0
        self.assertEqual(offsets["SH600001"], 0)                   # basic 里没有它的上市日 -> 按"窗口内才上市"保守处理
        self.assertEqual(unknown, 1)

    def test_listed_after_first_day_is_zero(self):
        """上市日 >= 窗口内首个交易日（含相等）：偏移 0，不计 unknown。"""
        first = CAL[5]
        basic = make_basic([("SH600000", CAL[5].replace("-", "")), ("SH600001", CAL[9].replace("-", ""))])
        offsets, unknown = listed_offsets({"SH600000": first, "SH600001": first}, basic, CAL, 60)
        self.assertEqual(offsets, {"SH600000": 0, "SH600001": 0})
        self.assertEqual(unknown, 0)

    def test_listed_before_window_estimated_by_natural_days(self):
        """上市比日历起点还早：自然日差 × 0.66 估算，老股票不会在窗口里重新数上市天数。"""
        iso = (date.fromisoformat(CAL[0]) - timedelta(days=1000)).strftime("%Y%m%d")
        basic = make_basic([("SH600000", iso)])
        offsets, unknown = listed_offsets({"SH600000": CAL[0]}, basic, CAL, 60)
        gap = (date.fromisoformat(CAL[0]) - date.fromisoformat(iso)).days    # 独立按公式重算（自然日差）
        self.assertEqual(gap, 1000)
        self.assertEqual(offsets["SH600000"], int(gap * 0.66))
        self.assertEqual(offsets["SH600000"], 660)
        self.assertEqual(unknown, 0)

    def test_missing_list_date(self):
        """缺上市日期：窗口首日就有行情的老股补满 min_listed_days，中途才出现的新股从 0 数起。"""
        basic = make_basic([("SH600002", "bad-date")])             # 上市日期字段坏了同样按缺失处理
        offsets, unknown = listed_offsets({"SH600000": CAL[0], "SH600001": CAL[5], "SH600002": CAL[0]},
                                          basic, CAL, 30)
        self.assertEqual(offsets["SH600000"], 30)                  # 老股：补满 30
        self.assertEqual(offsets["SH600001"], 0)                   # 新股：保守记 0
        self.assertEqual(offsets["SH600002"], 30)
        self.assertEqual(unknown, 3)
        # basic 整表为空：全部按缺失处理
        offsets2, unknown2 = listed_offsets({"SH600000": CAL[0]}, pd.DataFrame(columns=["inst", "name", "list_date"]),
                                            CAL, 30)
        self.assertEqual((offsets2["SH600000"], unknown2), (30, 1))


class TestBuildPool(ServiceCase):
    def _write_dataset(self, ds: Path) -> Paths:
        """70 个交易日的单股票数据集：第 32 个交易日跳涨 4% 后横盘（与 pool 口径用例同构）。"""
        (ds / "calendars").mkdir(parents=True)
        (ds / "calendars" / "day.txt").write_text("\n".join(CAL70) + "\n", encoding="utf-8")
        (ds / "instruments").mkdir(parents=True)
        (ds / "instruments" / "all.txt").write_text(f"SH600000\t{CAL70[0]}\t{CAL70[-1]}\n", encoding="utf-8")
        close = np.full(70, 10.0)
        close[31:] = 10.4
        fdir = ds / "features" / "sh600000"
        write_bin(fdir / "close.day.bin", 0, close)
        write_bin(fdir / "amount.day.bin", 0, np.full(70, 3.0e8))
        write_bin(fdir / "circ_mv.day.bin", 0, np.full(70, 5.0e9))
        write_bin(fdir / "is_st.day.bin", 0, np.zeros(70))
        return Paths(repo_root=self.root, base_dir=ds, data_root=self.root / "data", ext_dir=ds,
                     ext_raw_dir=self.root / "raw", feature_dir=self.root / "feat",
                     pool_dir=self.root / "pool", outputs_dir=self.root / "outputs")

    def test_offset_changes_pool_membership_vs_no_offset(self):
        """滚动窗口数据集：不带 offset 时上市天数从 1 重数、整段窗口进不了池；带 offset 后老股正常入池。"""
        ds = self.root / "ds"
        paths = self._write_dataset(ds)
        params = self.root / "pool.yaml"
        params.write_text("ma_window: 5\n", encoding="utf-8")
        # 无 offset：第 32 个交易日上市天数只有 32，不到 min_listed_days=60
        res0 = build_pool(paths, {}, params, log=_noop)
        self.assertEqual(res0.daily_size["pool"].sum(), 0)
        self.assertEqual(int(res0.daily_size["u3"].iloc[31]), 0)   # u3 同样被上市天数卡住
        self.assertEqual(int(res0.daily_size["u3"].iloc[-1]), 1)   # 窗口末尾上市天数够 60
        detail0 = pd.read_parquet(paths.pool_dir / "pool.parquet")
        self.assertEqual(len(detail0), 0)
        # 与 pool.py 自己的 eval_instrument 对照：默认口径第 32 天确实不在池内
        p = PoolParams(ma_window=5)
        self.assertFalse(eval_instrument(feature_dir(ds, "SH600000"), p)[4]["pool"][31])
        # 带 offset=100：第 32 个交易日上市天数 = 132，全部条件满足，入池
        res1 = build_pool(paths, {"SH600000": 100}, params, log=_noop)
        self.assertEqual(res1.daily_size["pool"].tolist(), [0] * 31 + [1] + [0] * 38)   # 横盘日涨幅 0 不入池
        self.assertEqual(res1.daily_size["u3"].sum(), 70)          # u3 只看市值/非ST/上市天数，全程在池
        self.assertTrue(eval_instrument(feature_dir(ds, "SH600000"), p, listed_offset=100)[4]["pool"][31])
        start, flag = read_bin(ds / "features" / "sh600000" / "pool.day.bin")
        self.assertEqual((start, float(flag[31])), (0, 1.0))
        self.assertEqual((start, float(flag[30])), (0, 0.0))       # 第 31 天 +0% 不满足涨幅条件

    def test_pool_detail_parquet_columns_and_rows(self):
        """pool.parquet 是逐日成员明细，列为建池口径的八列；pool_detail 按交易日过滤。"""
        ds = self.root / "ds"
        paths = self._write_dataset(ds)
        params = self.root / "pool.yaml"
        params.write_text("ma_window: 5\n", encoding="utf-8")
        build_pool(paths, {"SH600000": 100}, params, log=_noop)
        detail = pd.read_parquet(paths.pool_dir / "pool.parquet")
        self.assertEqual(list(detail.columns),
                         ["trade_date", "inst", "close", "pct_chg", "ret5", "ret3", "amt20", "circ_mv"])
        self.assertEqual(len(detail), 1)
        self.assertEqual(detail["inst"].iloc[0], "SH600000")
        self.assertEqual(detail["trade_date"].iloc[0], CAL70[31])
        self.assertAlmostEqual(float(detail["pct_chg"].iloc[0]), 0.04, places=6)      # 10.4/10 - 1
        self.assertAlmostEqual(float(detail["close"].iloc[0]), 10.4, places=6)
        self.assertAlmostEqual(float(detail["amt20"].iloc[0]), 3.0e8, places=3)
        self.assertAlmostEqual(float(detail["circ_mv"].iloc[0]), 5.0e9, places=3)
        # pool_detail 按日过滤：入池那天有 1 行，别的日子 0 行
        self.assertEqual(len(pool_detail(paths.pool_dir, CAL70[31])), 1)
        self.assertEqual(len(pool_detail(paths.pool_dir, CAL70[32])), 0)
        # 不存在的明细文件返回空表
        self.assertTrue(pool_detail(self.root / "nope", CAL70[31]).empty)
        # 逐日规模与按年统计两份产物也在
        size = pd.read_parquet(paths.pool_dir / "pool_size_daily.parquet")
        self.assertEqual(list(size.columns), ["trade_date", "pool", "u2", "u3"])
        self.assertTrue((paths.pool_dir / "pool_size_by_year.csv").exists())
        self.assertTrue((paths.pool_dir / "pool_funnel_by_year.csv").exists())


if __name__ == "__main__":
    unittest.main()
