"""股票池口径的单元测试：python -m unittest discover tests -v

用合成行情逐条覆盖每个条件的边界（严格大于/小于）、停牌日的窗口口径、ST 与上市天数的隐含条件。
每个用例只违反被测的那一个条件，其余条件全部满足。
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pool5d.data_ext import read_bin, write_bin  # noqa: E402
from pool5d.pool import (  # noqa: E402
    PoolParams,
    eval_instrument,
    pool_on_date,
    read_calendar,
    rolling_mean_full,
    rolling_ret,
    rule_pool,
    rule_u2,
    rule_u3,
    scan_universes,
    traded_features,
)

P = PoolParams()
N = 100


def feats(close: np.ndarray) -> dict:
    """成交额 3 亿、流通市值 50 亿、非 ST 的中间量。"""
    n = len(close)
    return traded_features(close, np.full(n, 3e8), np.full(n, 5e9), np.zeros(n), P)


def good() -> dict:
    """最后一天满足全部条件的中间量（涨幅 4%，3 日 / 5 日涨幅 4.02%）。"""
    return feats(with_tail([100.0, 100.0, 100.0, 100.0, 104.0]))


def with_tail(tail: list[float], n: int = N) -> np.ndarray:
    """长度 n 的收盘价：前段每日 +0.5% 并以 100.0 结束，最后 len(tail) 天换成指定值。

    这样最后一天的 5 日涨幅 = tail[-1] / 100 - 1，便于精确控制各条件。
    """
    base = 100.0 * 1.005 ** np.arange(len(tail) - n + 1, 1)   # 最后一位是 100.0
    return np.concatenate([base, np.asarray(tail, dtype=float)])


def last_day_in_pool(close: np.ndarray) -> bool:
    return bool(rule_pool(feats(close), P)[-1])


class TestWindows(unittest.TestCase):
    def test_rolling_mean_full_window(self):
        m = rolling_mean_full(np.arange(1, 8, dtype=float), 3)
        self.assertTrue(np.isnan(m[:2]).all())
        np.testing.assert_allclose(m[2:], [2.0, 3.0, 4.0, 5.0, 6.0])

    def test_rolling_mean_is_backward_looking(self):
        # 第 i 位的均值只依赖 <= i 的数据：改动未来不影响过去（无未来函数）
        x = np.arange(1, 101, dtype=float)
        m1 = rolling_mean_full(x, 60)
        x2 = x.copy()
        x2[80:] = 1e6
        np.testing.assert_array_equal(m1[:80], rolling_mean_full(x2, 60)[:80])

    def test_rolling_ret(self):
        x = np.array([10.0, 11.0, 12.1, 13.31, 14.641, 16.1051])
        r5 = rolling_ret(x, 5)
        self.assertTrue(np.isnan(r5[:5]).all())
        self.assertAlmostEqual(r5[5], 0.61051, places=10)
        self.assertAlmostEqual(rolling_ret(x, 1)[1], 0.10, places=12)


class TestBoundaries(unittest.TestCase):
    def test_baseline_is_in_pool(self):
        self.assertTrue(last_day_in_pool(with_tail([100.0, 100.0, 100.0, 100.0, 104.0])))

    def test_pct_chg_strict_bounds(self):
        def ok(last: float) -> np.ndarray:
            return with_tail([100.0, 100.0, 100.0, 100.0, last])

        self.assertFalse(last_day_in_pool(ok(102.99)))   # 涨幅 2.99%
        self.assertTrue(last_day_in_pool(ok(103.01)))    # 涨幅 3.01%
        self.assertTrue(last_day_in_pool(ok(108.99)))    # 涨幅 8.99%
        self.assertFalse(last_day_in_pool(ok(109.01)))   # 涨幅 9.01%

    def test_ret5_upper_bound(self):
        # 最后一天 +5.0%、3 日涨幅 9.2%，但 5 日累计 +13.65% -> 5 日涨幅越界
        self.assertFalse(last_day_in_pool(with_tail([102.0, 104.04, 106.12, 108.24, 113.65])))

    def test_ret5_lower_bound(self):
        # 最后一天 +4.2%、3 日涨幅 6.5%，但 5 日累计 -1.0% -> 越界
        self.assertFalse(last_day_in_pool(with_tail([97.0, 93.0, 94.0, 95.0, 99.0])))

    def test_ret3_bounds(self):
        # 3 天的 tail：close[T-3] = 100.0，最后一天涨幅 +3.5%，3 日涨幅 = z / 100 - 1
        self.assertTrue(last_day_in_pool(with_tail([98.9, 97.61, 101.03])))     # 3 日涨幅 1.03%
        self.assertFalse(last_day_in_pool(with_tail([98.9, 97.005, 100.40])))   # 3 日涨幅 0.40% < 0.5%

    def test_ma60_must_be_below_close(self):
        f = good()
        self.assertTrue(rule_pool(f, P)[-1])
        f2 = dict(f)
        f2["ma"] = f["close"].copy()   # 收盘价恰好等于均线：不满足"站上"
        self.assertFalse(rule_pool(f2, P)[-1])

    def test_amount_strictly_greater(self):
        f = good()
        f["amt"][-1] = 2.0e8
        self.assertFalse(rule_pool(f, P)[-1])
        f["amt"][-1] = 2.0e8 + 1.0
        self.assertTrue(rule_pool(f, P)[-1])

    def test_circ_mv_strictly_greater(self):
        f = good()
        f["circ_mv"][-1] = 3.0e9
        self.assertFalse(rule_pool(f, P)[-1])
        f["circ_mv"][-1] = 3.0e9 + 1.0
        self.assertTrue(rule_pool(f, P)[-1])

    def test_st_excluded_and_unknown_st_excluded(self):
        f = good()
        f["is_st"][-1] = 1.0
        self.assertFalse(rule_pool(f, P)[-1])
        self.assertFalse(rule_u3(f, P)[-1])
        f["is_st"][-1] = np.nan   # 不在 ST 数据覆盖范围：无法确认非 ST，同样剔除
        self.assertFalse(rule_pool(f, P)[-1])
        self.assertFalse(rule_u2(f, P)[-1])
        f["is_st"][-1] = 0.0
        self.assertTrue(rule_pool(f, P)[-1])

    def test_min_listed_days(self):
        # 前 59 天平盘、第 60 天 +4%：均线等条件都满足，是否入池只取决于上市天数
        close = np.concatenate([np.full(59, 100.0), [104.0, 104.0]])
        p60 = PoolParams(ma_window=5, min_listed_days=60)
        p61 = PoolParams(ma_window=5, min_listed_days=61)
        self.assertTrue(rule_pool(feats(close), p60)[59])
        self.assertFalse(rule_pool(feats(close), p61)[59])
        self.assertFalse(rule_pool(feats(close), p60)[58])   # 第 59 天：ret5 不可算

    def test_universes_are_nested(self):
        f = good()
        m3, m2, m1 = rule_u3(f, P), rule_u2(f, P), rule_pool(f, P)
        self.assertFalse((m1 & ~m2).any())
        self.assertFalse((m2 & ~m3).any())
        self.assertLessEqual(m1.sum(), m2.sum())
        self.assertLessEqual(m2.sum(), m3.sum())

    def test_u3_requires_circ_mv_above_threshold(self):
        # u3 = 非 ST、流通市值 > 30 亿、当日有成交：市值恰好等于门槛或未知都不算
        f = good()
        f["circ_mv"][-1] = 3.0e9
        self.assertFalse(rule_u3(f, P)[-1])
        f["circ_mv"][-1] = 3.0e9 + 1.0
        self.assertTrue(rule_u3(f, P)[-1])
        f["circ_mv"][-1] = np.nan
        self.assertFalse(rule_u3(f, P)[-1])


class TestInstrument(unittest.TestCase):
    CAL = [f"2020-01-{d:02d}" for d in range(1, 31)] + [f"2020-02-{d:02d}" for d in range(1, 29)] + [f"2020-03-{d:02d}" for d in range(1, 13)]

    def _write(self, root: Path, close: np.ndarray) -> Path:
        (root / "calendars").mkdir(parents=True)
        (root / "calendars" / "day.txt").write_text("\n".join(self.CAL) + "\n", encoding="utf-8")
        (root / "instruments").mkdir()
        (root / "instruments" / "all.txt").write_text(f"SH600000\t{self.CAL[0]}\t{self.CAL[-1]}\n", encoding="utf-8")
        d = root / "features" / "sh600000"
        n = len(close)
        write_bin(d / "close.day.bin", 0, close)
        write_bin(d / "amount.day.bin", 0, np.full(n, 3e8))
        write_bin(d / "circ_mv.day.bin", 0, np.full(n, 5e9))
        write_bin(d / "is_st.day.bin", 0, np.zeros(n))
        return d

    def test_suspension_windows_count_traded_days(self):
        # 70 个日历日里有 10 天停牌，只有 60 个交易日：窗口按"有成交的交易日"数
        close = np.full(70, 10.0)
        close[5:15] = np.nan                      # 10 个停牌日
        close[-3:] = [10.05, 10.20, 10.60]        # 最后一天 +3.92%，3 日 / 5 日涨幅 6.0%
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = self._write(root, close)
            res = eval_instrument(d, P)
            self.assertEqual(res[0], 0)            # 日历起始下标
            self.assertEqual(res[1], 70)           # close 字段长度
            ti = res[2]
            self.assertEqual(len(ti), 60)
            self.assertEqual(ti[59], 69)           # 第 60 个交易日落在日历下标 69（含 10 个停牌日）
            masks = res[4]
            self.assertEqual(masks["pool"].dtype, np.dtype(bool))
            self.assertFalse(masks["pool"][:59].any())
            self.assertTrue(masks["pool"][-1])
            self.assertFalse(masks["pool"][-2])    # +1.49% 不满足涨幅 > 3%
            # 每日推理与建池走同一条代码路径
            day = pool_on_date(root, self.CAL[-1], P)
            self.assertEqual(day["inst"].tolist(), ["SH600000"])
            # bin 是 float32，价差精度到 1e-7 量级
            self.assertAlmostEqual(float(day["pct_chg"].iloc[0]), 10.60 / 10.20 - 1, places=6)
            self.assertEqual(len(pool_on_date(root, self.CAL[-2], P)), 0)
            self.assertEqual(read_calendar(root), self.CAL)

    def test_listed_offset_for_rolling_window(self):
        # 只保留最近一段的滚动窗口数据集：老股票的序列从窗口起点开始，要把起点之前已上市的天数补上，
        # 否则上市天数从 1 重新数，窗口内第 60 个交易日之前整段进不了股票池
        close = np.full(70, 10.0)
        close[31:] = 10.4                         # 第 32 个交易日 +4%，此后横盘
        p = PoolParams(ma_window=5)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = self._write(root, close)
            # 默认（全历史口径）行为不变：第 32 天上市天数不够，不入池
            self.assertFalse(eval_instrument(d, p)[4]["pool"][31])
            self.assertFalse(eval_instrument(d, p, listed_offset=100)[4]["pool"][30])   # +0% 不满足涨幅
            self.assertTrue(eval_instrument(d, p, listed_offset=100)[4]["pool"][31])
            # 建池与每日推理走同一条路径
            res = scan_universes(root, p, write=True, listed_offsets={"SH600000": 100})
            self.assertEqual(int(res.daily_size["pool"].iloc[31]), 1)
            start, flag = read_bin(d / "pool.day.bin")
            self.assertEqual((start, flag[31]), (0, 1.0))
            self.assertEqual(len(pool_on_date(root, self.CAL[31], p, listed_offsets={"SH600000": 100})), 1)
            self.assertEqual(len(pool_on_date(root, self.CAL[31], p)), 0)


if __name__ == "__main__":
    unittest.main()
