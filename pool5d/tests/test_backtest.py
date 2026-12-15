"""回测口径的单元测试：python -m unittest discover tests -v

用 tests/synthetic.py 的合成行情验证：
  - 时点对齐：T-1 的股票池与分数、T 日开盘买入、持有 5 个交易日后在 T+5 开盘卖出；
  - 涨停开盘买不进（顺延给下一名）但可以卖、跌停开盘卖不出（顺延）、停牌不可交易；
  - 资金分配公式、当日卖出不回买；
  - 等权基准的解析计算与引擎回测逐日一致；
  - 指标与 qlib risk_analysis(mode="product") 一致。
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pool5d.backtest import (  # noqa: E402
    BacktestSpec,
    build_exchange,
    equal_weight_analytic,
    empty_scores,
    load_prices,
    make_scores,
    perf_stats,
    pool_map,
    random_scores,
    round_trips,
    run_backtest,
    run_scores,
    scale_costs,
)
from pool5d.bootstrap import init_qlib  # noqa: E402
from pool5d.strategy import HoldNDaysStrategy  # noqa: E402
from tests.synthetic import INDEX, STOCKS, SyntheticMarket  # noqa: E402

A, B, C, D, E, F = STOCKS
CAL = SyntheticMarket().cal


def pool_df(days: dict[int, list[str]]) -> pd.DataFrame:
    return pd.DataFrame([{"trade_date": CAL[d], "inst": i} for d, insts in days.items() for i in insts])


def spec(start: int, end: int, **kw) -> BacktestSpec:
    return BacktestSpec(start=CAL[start], end=CAL[end], **kw)


def run(market_pool: pd.DataFrame, scores: pd.Series, sp: BacktestSpec, sizing: str = "topk", exchange=None):
    if exchange is None:
        exchange = build_exchange(sp, codes="all")
    strategy = HoldNDaysStrategy(signal=scores, hold_days=sp.hold_days, topk=sp.topk, sizing=sizing,
                                 invest_ratio=sp.invest_ratio, pool=pool_map(market_pool))
    return run_backtest(exchange, strategy, sp)


class BacktestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        root = Path(cls.tmp.name)
        cls.market = cls.make_market()
        cls.market.write(root / "qlib")
        init_qlib(provider_uri=root / "qlib", kernels=1, mlruns_dir=root / "mlruns")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def make_market(cls) -> SyntheticMarket:
        return SyntheticMarket()

    def assertTrade(self, trades: pd.DataFrame, idx: int, day: int, inst: str, side: str):
        row = trades.iloc[idx]
        self.assertEqual(row["side"], side)
        self.assertEqual(row["inst"], inst)
        self.assertEqual(str(row["date"].date()), CAL[day])

    def buy_amount(self, budget: float, price: float) -> float:
        return ((budget / price + 0.1) // 100) * 100


class TestTiming(BacktestCase):
    def test_buy_next_open_and_sell_after_five_days(self):
        pool = pool_df({5: [A]})
        scores = make_scores([CAL[5]], [A], [1.0])
        sp = spec(6, 14, topk=1)
        res = run(pool, scores, sp)
        tr = res.trades
        self.assertEqual(len(tr), 2)
        self.assertTrade(tr, 0, 6, A, "buy")     # T=5 的信号，T+1 开盘买
        self.assertTrade(tr, 1, 11, A, "sell")   # 持有 5 个交易日：6,7,8,9,10 -> 第 11 天开盘卖
        p_b, p_s = self.market.open_of(A, 6), self.market.open_of(A, 11)
        amt = self.buy_amount(950_000.0, p_b)
        self.assertAlmostEqual(tr["deal_amount"].iloc[0], amt, places=6)
        self.assertAlmostEqual(tr["price"].iloc[0], p_b, places=5)
        self.assertAlmostEqual(tr["price"].iloc[1], p_s, places=5)
        cost_b = max(amt * p_b * sp.open_cost, sp.min_cost)
        cost_s = amt * p_s * sp.close_cost
        self.assertAlmostEqual(res.report["account"].iloc[-1], 1e6 - amt * p_b - cost_b + amt * p_s - cost_s, delta=0.05)
        # 每日决策摘要：首日买入 1 只，之后持仓 1 只、无空位
        dec = res.decisions
        self.assertEqual(int(dec.loc[pd.Timestamp(CAL[6]), "buy"]), 1)
        self.assertEqual(int(dec.loc[pd.Timestamp(CAL[7]), "slots"]), 0)
        self.assertEqual(int(dec.loc[pd.Timestamp(CAL[11]), "sell"]), 1)
        # 逐笔回合：持有 5 个交易日，净收益 = 卖出净得 / 买入总付 - 1
        rt = round_trips(tr, [pd.Timestamp(d) for d in CAL])
        self.assertEqual(len(rt), 1)
        self.assertEqual(int(rt["hold_days"].iloc[0]), 5)
        self.assertAlmostEqual(rt["ret_net"].iloc[0], (amt * p_s - cost_s) / (amt * p_b + cost_b) - 1, places=9)

    def test_no_trade_without_pool_or_score(self):
        sp = spec(6, 20, topk=3)
        res = run(pool_df({}), empty_scores(), sp)
        self.assertTrue(res.trades.empty)
        self.assertTrue((res.report["account"] == 1e6).all())
        res2 = run(pool_df({5: [A]}), empty_scores(), sp)  # 入池但没有分数：不买
        self.assertTrue(res2.trades.empty)

    def test_sold_today_not_rebought(self):
        days = {d: [A] for d in range(5, 12)}  # 连续入池
        scores = make_scores([CAL[d] for d in days], [A] * len(days), [1.0] * len(days))
        sp = spec(6, 13, topk=1)
        tr = run(pool_df(days), scores, sp).trades
        self.assertEqual(tr["side"].tolist(), ["buy", "sell", "buy"])
        self.assertTrade(tr, 0, 6, A, "buy")
        self.assertTrade(tr, 1, 11, A, "sell")   # 卖出当日即使仍在池内也不回买
        self.assertTrade(tr, 2, 12, A, "buy")    # 下一日重新买入


class TestTradability(BacktestCase):
    @classmethod
    def make_market(cls) -> SyntheticMarket:
        m = super().make_market()
        m.limit_up(A, 6)        # 建仓日一字涨停
        m.suspend(C, 6)         # 建仓日停牌
        m.limit_up(D, 11)       # 退出日一字涨停
        m.limit_down(E, 11)     # 退出日一字跌停
        m.suspend(F, 11)        # 退出日停牌
        return m

    def test_limit_up_open_is_not_buyable_and_next_candidate_is_taken(self):
        pool = pool_df({5: [A, B]})
        scores = make_scores([CAL[5], CAL[5]], [A, B], [2.0, 1.0])
        tr = run(pool, scores, spec(6, 12, topk=1)).trades
        self.assertEqual(sorted(tr["side"].tolist()), ["buy", "sell"])
        self.assertTrue((tr["inst"] == B).all())  # A 涨停买不进，顺延给 B

    def test_suspended_is_not_buyable(self):
        pool = pool_df({5: [C]})
        tr = run(pool, make_scores([CAL[5]], [C], [1.0]), spec(6, 12, topk=1)).trades
        self.assertTrue(tr.empty)

    def test_limit_up_exit_is_sellable(self):
        pool = pool_df({5: [D]})
        scores = make_scores([CAL[5]], [D], [1.0])
        tr = run(pool, scores, spec(6, 14, topk=1)).trades
        self.assertTrade(tr, 1, 11, D, "sell")   # 涨停不影响卖出
        self.assertAlmostEqual(tr["price"].iloc[1], self.market.open_of(D, 11), places=5)

    def test_limit_down_exit_is_deferred(self):
        pool = pool_df({5: [E]})
        scores = make_scores([CAL[5]], [E], [1.0])
        res = run(pool, scores, spec(6, 14, topk=1))
        self.assertTrade(res.trades, 1, 12, E, "sell")   # 跌停日卖不出，顺延到下一日
        dec = res.decisions
        self.assertEqual(int(dec.loc[pd.Timestamp(CAL[11]), "sell"]), 0)
        self.assertEqual(int(dec.loc[pd.Timestamp(CAL[11]), "held"]), 1)

    def test_suspended_exit_is_deferred(self):
        pool = pool_df({5: [F]})
        scores = make_scores([CAL[5]], [F], [1.0])
        tr = run(pool, scores, spec(6, 14, topk=1)).trades
        self.assertTrade(tr, 1, 12, F, "sell")


class TestSizing(BacktestCase):
    def test_each_position_is_capped_by_topk(self):
        sp = spec(6, 8, topk=3)
        pool = pool_df({5: [A]})
        tr = run(pool, make_scores([CAL[5]], [A], [1.0]), sp).trades
        price = self.market.open_of(A, 6)
        amt = self.buy_amount(1e6 * 0.95 / 3, price)      # min(账户价值×95%/topk, 现金×95%/空位数)
        self.assertAlmostEqual(tr["deal_amount"].iloc[0], amt, places=6)
        self.assertLess(tr["value"].iloc[0], 1e6 * 0.95 / 3 + price * 100)

    def test_two_slots_split_equally(self):
        sp = spec(6, 8, topk=2)
        pool = pool_df({5: [A, B]})
        scores = make_scores([CAL[5], CAL[5]], [A, B], [1.0, 1.0])
        tr = run(pool, scores, sp).trades
        self.assertEqual(len(tr), 2)
        for inst, (_, row) in zip([A, B], tr.iterrows()):
            self.assertAlmostEqual(row["value"], self.buy_amount(475_000.0, self.market.open_of(inst, 6))
                                    * self.market.open_of(inst, 6), delta=1.0)


class TestEqualWeight(BacktestCase):
    @classmethod
    def make_market(cls) -> SyntheticMarket:
        m = super().make_market()
        for inst, day in [(A, 10), (B, 22), (C, 33), (D, 41)]:
            m.limit_up(inst, day)
        for inst, day in [(A, 21), (E, 12), (B, 40)]:
            m.limit_down(inst, day)
        for inst, day in [(F, 15), (C, 27), (A, 38)]:
            m.suspend(inst, day)
        return m

    def test_engine_matches_analytic(self):
        rng = np.random.default_rng(3)
        days = {d: [s for s in STOCKS if rng.random() < 0.35] for d in range(4, 45)}
        pool = pool_df(days)
        sp = spec(5, 43, trade_unit=None, min_cost=0.0)   # 解析版不取整、无最低佣金（截止日不能落在日历最后一天）
        scores = make_scores(pool["trade_date"], pool["inst"], np.ones(len(pool)))
        res = run(pool, scores, sp, sizing="equal")
        prices = load_prices(STOCKS, sp.start, sp.end)
        ana = equal_weight_analytic(prices, pool_map(pool), sp, calendar=CAL)
        self.assertTrue((res.trades["side"] == "buy").any())
        self.assertTrue((res.trades["side"] == "sell").any())
        # 引擎内部用 float32 行情做乘法，成交额有 1e-7 量级的舍入，所以只要求到 float32 精度
        np.testing.assert_allclose(res.report["account"].to_numpy(), ana["account"].to_numpy(), rtol=1e-6, atol=1e-3)
        np.testing.assert_allclose(res.report["net"].to_numpy(), ana["net"].to_numpy(), rtol=1e-4, atol=5e-7)
        self.assertEqual(len(scores), len(pool))

    def test_lot_rounding_and_min_cost_make_engine_differ(self):
        rng = np.random.default_rng(3)
        days = {d: [s for s in STOCKS if rng.random() < 0.35] for d in range(4, 45)}
        pool = pool_df(days)
        scores = make_scores(pool["trade_date"], pool["inst"], np.ones(len(pool)))
        real = run(pool, scores, spec(5, 44, account=20_000))                        # 真实约束：整手 + 最低佣金 5 元
        ideal = run(pool, scores, spec(5, 44, account=20_000, trade_unit=None, min_cost=0.0), sizing="equal")
        self.assertTrue((real.trades["side"] == "buy").any())
        self.assertTrue((ideal.trades["side"] == "buy").any())
        self.assertGreater(real.report["total_cost"].iloc[-1], ideal.report["total_cost"].iloc[-1])


class TestMetrics(BacktestCase):
    def test_perf_stats_match_qlib_risk_analysis(self):
        from qlib.contrib.evaluate import risk_analysis

        rng = np.random.default_rng(0)
        r = pd.Series(rng.normal(0.0005, 0.015, 500), index=pd.bdate_range("2023-01-02", periods=500))
        rep = pd.DataFrame({"net": r, "return": r + 0.0005, "cost": pd.Series(0.0005, index=r.index),
                            "turnover": 0.2, "value": 8e5, "account": 1e6, "bench": r * 0.8})
        s = perf_stats(rep)
        ref = risk_analysis(rep["return"] - rep["cost"], N=252, mode="product")["risk"]
        self.assertAlmostEqual(s["annual_return"], ref["annualized_return"], places=12)
        self.assertAlmostEqual(s["max_drawdown"], ref["max_drawdown"], places=12)
        self.assertAlmostEqual(s["turnover_annual"], 0.2 * 500 / (500 / 252))
        self.assertAlmostEqual(s["excess_annual"], s["annual_return"] - s["bench_annual_return"], places=12)

    def test_scaled_cost_exchange_equals_natively_built_exchange(self):
        pool = pool_df({5: [A, B, C]})
        scores = make_scores([CAL[5]] * 3, [A, B, C], [3.0, 2.0, 1.0])
        sp = spec(6, 30, topk=2)
        ex = build_exchange(sp, codes="all")
        via_copy = run(pool, scores, sp, exchange=scale_costs(ex, 2.0))
        direct = run(pool, scores, sp.scaled_costs(2.0))
        pd.testing.assert_frame_equal(via_copy.report, direct.report)
        self.assertLess(via_copy.report["account"].iloc[-1], run(pool, scores, sp, exchange=ex).report["account"].iloc[-1])

    def test_random_scores_are_reproducible_and_in_pool(self):
        pool = pool_df({5: [A, B], 6: [C]})
        s1, s2 = random_scores(pool, CAL[6], CAL[20], 1), random_scores(pool, CAL[6], CAL[20], 1)
        pd.testing.assert_series_equal(s1, s2)
        self.assertEqual(set(s1.index.get_level_values("instrument")), {A, B, C})
        res = run(pool, s1, spec(6, 20, topk=2))
        self.assertFalse(res.trades.empty)

    def test_end_on_last_calendar_day_is_clamped(self):
        # qlib 取交易步长要读截止日的下一个日历点，所以回测最多跑到日历倒数第二天
        pool = pool_df({40: [A]})
        scores = make_scores([CAL[40]], [A], [1.0])
        last = len(CAL) - 1
        res = run(pool, scores, spec(41, last, topk=1))
        self.assertEqual(str(res.report.index[-1].date()), CAL[last - 1])
        self.assertEqual(len(res.report), last - 1 - 41 + 1)


class TestEntryFilters(BacktestCase):
    """买入侧的两个过滤：次日开盘过滤（buyable）与分数门槛（min_score）。两者都只管买入，不影响卖出。"""

    def _run(self, pool, scores, sp, buyable=None):
        return run_scores(scores, pool_map(pool), sp, exchange=build_exchange(sp, codes="all"), buyable=buyable)

    def test_buyable_skips_filtered_stock_and_passes_slot_to_next(self):
        pool = pool_df({5: [A, B]})
        scores = make_scores([CAL[5], CAL[5]], [A, B], [2.0, 1.0])
        # 建仓日（第 6 天）A 低开被过滤，空位顺延给 B；第 11 天没有任何股票可买，但 B 照常卖出
        buyable = {pd.Timestamp(CAL[6]): frozenset([B]), pd.Timestamp(CAL[11]): frozenset()}
        tr = self._run(pool, scores, spec(6, 12, topk=1), buyable=buyable).trades
        self.assertEqual(sorted(tr["side"].tolist()), ["buy", "sell"])
        self.assertTrue((tr["inst"] == B).all())
        self.assertTrade(tr, 1, 11, B, "sell")

    def test_buyable_empty_keeps_cash(self):
        pool = pool_df({5: [A, B]})
        scores = make_scores([CAL[5], CAL[5]], [A, B], [2.0, 1.0])
        res = self._run(pool, scores, spec(6, 12, topk=1), buyable={})
        self.assertTrue(res.trades.empty)
        self.assertTrue((res.report["account"] == 1e6).all())

    def test_min_score_leaves_cash_until_a_score_passes(self):
        pool = pool_df({5: [A], 6: [B]})
        scores = make_scores([CAL[5], CAL[6]], [A, B], [0.5, 0.9])
        # 第 6 天（信号来自第 5 天）A 的分数 0.5 不过门槛 -> 留现金；第 7 天 B 的 0.9 过门槛 -> 买入
        tr = self._run(pool, scores, spec(6, 13, topk=1, min_score=0.7)).trades
        self.assertEqual(tr["side"].tolist(), ["buy", "sell"])
        self.assertTrue((tr["inst"] == B).all())
        self.assertTrade(tr, 0, 7, B, "buy")
        self.assertTrade(tr, 1, 12, B, "sell")
        # 不设门槛时第 6 天就买入 A
        tr2 = self._run(pool, scores, spec(6, 13, topk=1)).trades
        self.assertTrade(tr2, 0, 6, A, "buy")


if __name__ == "__main__":
    unittest.main()
