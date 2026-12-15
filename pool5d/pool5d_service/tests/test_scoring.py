"""评分引擎的单元测试 + 与命令行 predict 的等价性验证。

前半部分只用假特征表和桩模型，验证 resolve_instruments / score / _detail / pool_rows / expected_date 的语义。
后半部分（TestEquivalenceWithCli）在 tests/synthetic.py 的合成行情上真正搭一个 qlib 数据集，
把"建池 → 全市场特征快照 → 服务评分"与"命令行 live_features → score_day → build_output（含 predict.main 入口）"
各走一遍，逐项比较名次、分数、明细列和进入模型的特征矩阵——这是"服务分数 = 命令行分数"的直接证据。
"""
from __future__ import annotations

import argparse
import contextlib
import io
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from pool5d.bootstrap import init_qlib
from pool5d.features import CONTEXT_FIELDS, feature_names
from pool5d.predict import DETAIL_COLS, build_output, live_features, read_pool_file, score_day
from pool5d_service.app.model_manager import load_bundle
from pool5d_service.app.scoring import SNAPSHOT_DETAIL, ScoreError, expected_date, pool_rows, resolve_instruments, score
from pool5d_service.pipeline.snapshot import EXTRA
from pool5d_service.tests.helpers import INSTS, MODEL_COLS, StubModel, make_frame, write_bundle
from tests.synthetic import FIELDS, STOCKS, SyntheticMarket

DAY = "2024-05-10"
U2 = INSTS[0:4]
POOL = INSTS[1:5]
EXTRA_NAMES = [n for _, n in EXTRA]            # 快照里带的基础特征之外的明细列


def _ranks(ctx: pd.DataFrame) -> pd.DataFrame:
    """手工算候选集内的分位排名（pandas rank(pct=True) 在无并列时的取值），不依赖 features.add_context。"""
    out = ctx.copy()
    for name, base in CONTEXT_FIELDS:
        v = ctx[base].to_numpy(dtype=float)
        out[name] = np.array([(1 + int((v < x).sum())) / len(v) for x in v], dtype=np.float32)
    return out


def _rank_pct(values: np.ndarray) -> np.ndarray:
    """组内秩分位（无并列时的 rank(pct=True)）。"""
    return np.array([(1 + int((values < x).sum())) / len(values) for x in values])


def _bundle(cols: Sequence[str] = MODEL_COLS, universe: str = "u2", n_models: int = 1, topk: int = 3) -> dict:
    """内存里的模型包，结构与 load_bundle 读出来的相同。"""
    models = [StubModel(np.random.default_rng(100 + k).normal(size=len(cols)), seed=k) for k in range(n_models)]
    return {"name": "unit-test", "topk": topk, "cols": list(cols), "model_files": [f"model_{k}.joblib" for k in range(n_models)],
            "experiment": {"universe": universe, "feature_set": "f158x", "model": "xgb"}, "_models": models}


class TestResolveInstruments(unittest.TestCase):
    def test_none_means_pool(self):
        self.assertIsNone(resolve_instruments(None, 10))

    def test_code_forms_and_dedup(self):
        codes = ["600519.SH", "SH600519", "000858", "SZ300750", "600000", "600000.SH"]
        self.assertEqual(resolve_instruments(codes, 10), ["SH600519", "SZ000858", "SZ300750", "SH600000"])

    def test_too_many_counts_raw_codes(self):
        # 上限按传入的条数算（去重之前），重复代码也占名额
        with self.assertRaises(ScoreError) as cm:
            resolve_instruments(["600000"] * 5, 4)
        self.assertEqual(cm.exception.code, "too_many_instruments")
        self.assertIn("5", cm.exception.message)

    def test_bad_instrument(self):
        with self.assertRaises(ScoreError) as cm:
            resolve_instruments(["600000", "平安银行"], 10)
        self.assertEqual(cm.exception.code, "bad_instrument")
        self.assertIn("平安银行", cm.exception.message)


class TestExpectedDate(unittest.TestCase):
    DAYS = ["2024-05-09", "2024-05-10", "2024-05-13"]      # 周四、周五、下周一

    def test_before_expected_time_is_previous_trading_day(self):
        self.assertEqual(expected_date(self.DAYS, datetime(2024, 5, 10, 17, 59), "18:00"), "2024-05-09")

    def test_at_or_after_expected_time_is_today(self):
        self.assertEqual(expected_date(self.DAYS, datetime(2024, 5, 10, 18, 0), "18:00"), "2024-05-10")
        self.assertEqual(expected_date(self.DAYS, datetime(2024, 5, 10, 23, 30), "18:00"), "2024-05-10")

    def test_non_trading_day_is_the_last_trading_day_before_it(self):
        # 周六（不管到没到时间）、周日、周五凌晨开盘前
        self.assertEqual(expected_date(self.DAYS, datetime(2024, 5, 11, 10, 0), "18:00"), "2024-05-10")
        self.assertEqual(expected_date(self.DAYS, datetime(2024, 5, 12, 20, 0), "18:00"), "2024-05-10")
        self.assertEqual(expected_date(self.DAYS, datetime(2024, 5, 10, 9, 0), "18:00"), "2024-05-09")

    def test_future_days_in_calendar_are_ignored(self):
        # 日历里带着未来的交易日（行情源给的是全量日历）：周五早上仍期望周四的数据
        self.assertEqual(expected_date(self.DAYS, datetime(2024, 5, 10, 9, 0), "18:00"), "2024-05-09")

    def test_without_calendar_falls_back_to_weekdays(self):
        # 数据卷还没初始化、没有日历：按工作日近似
        self.assertEqual(expected_date([], datetime(2024, 5, 13, 9, 0), "18:00"), "2024-05-10")     # 周一开盘前 → 上周五
        self.assertEqual(expected_date([], datetime(2024, 5, 13, 19, 0), "18:00"), "2024-05-13")
        self.assertEqual(expected_date([], datetime(2024, 5, 12, 19, 0), "18:00"), "2024-05-10")    # 周日 → 上周五
        self.assertEqual(expected_date([], datetime(2024, 5, 11, 9, 0), "18:00"), "2024-05-10")

    def test_all_days_are_in_the_future(self):
        # 日历里还没有今天之前的交易日：退回日历的第一天
        self.assertEqual(expected_date(["2024-05-13", "2024-05-14"], datetime(2024, 5, 10, 19, 0), "18:00"), "2024-05-13")


class TestScore(unittest.TestCase):
    """假特征表 + 桩模型：候选集（在谁里面排名）、跳过、错误码、并列、集成、明细列。"""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.models_dir = Path(tmp.name) / "models"
        write_bundle(self.models_dir, "v1", universe="u2", topk=3)
        self.bundle = load_bundle(self.models_dir, "v1")
        self.frame = make_frame(seed=1)
        self.meta = {"date": DAY, "u2": list(U2), "pool": list(POOL), "u3": list(INSTS)}
        self.no_detail = pd.DataFrame()          # 没有建池明细：明细列取快照

    def _score(self, insts, bundle=None, topk=3, pool_detail=None, domain_pct=False, meta=None, frame=None):
        return score(bundle or self.bundle, self.frame if frame is None else frame, meta or self.meta, insts, topk, DAY,
                     self.no_detail if pool_detail is None else pool_detail, domain_pct=domain_pct)

    @staticmethod
    def _score_of(out: pd.DataFrame, inst: str) -> float:
        return float(out.loc[out["inst"] == inst, "score"].iloc[0])

    def _assert_scores(self, out: pd.DataFrame, ctx: pd.DataFrame, model) -> None:
        """out 里每只股票的分数 = 模型对"在 ctx 内排完名"的特征的预测（ctx 是候选集，可以比 out 大）。"""
        exp = model.predict(ctx[self.bundle["cols"]].to_numpy(np.float32))
        wanted = set(out["inst"])
        self.assertTrue(wanted <= set(ctx.index))
        for inst, s in zip(ctx.index, exp):
            if inst in wanted:
                self.assertAlmostEqual(self._score_of(out, inst), s, places=9)

    def test_default_is_the_pool_ranked_in_the_universe(self):
        r = self._score(None)
        # 候选集 = U2（4 只）∪ 股票池（4 只，其中 3 只与 U2 重叠）
        self.assertEqual((r.pool_size, r.u2_size, r.n_context), (4, 4, 5))
        self.assertEqual(sorted(r.out["inst"]), sorted(POOL))
        self.assertEqual(r.skipped, [])
        self.assertTrue(r.out["in_pool"].all())
        self.assertEqual(set(r.out.loc[r.out["in_u2"], "inst"]), {"SH600001", "SH600004", "SH600519"})   # SZ000001 不在 U2
        self._assert_scores(r.out, _ranks(self.frame.loc[sorted(set(U2) | set(POOL))]), self.bundle["_models"][0])

    def test_list_outside_the_universe_is_ranked_in_universe_plus_list(self):
        insts = [INSTS[5], INSTS[6]]                                   # 都不在 U2 里
        r = self._score(insts)
        self.assertEqual(r.n_context, 6)
        self.assertEqual(sorted(r.out["inst"]), sorted(insts))
        self.assertFalse(r.out["in_pool"].any())
        self.assertFalse(r.out["in_u2"].any())
        self._assert_scores(r.out, _ranks(self.frame.loc[sorted([*U2, *insts])]), self.bundle["_models"][0])

    def test_u1_model_ranks_within_the_list_only(self):
        insts = [INSTS[4], INSTS[5]]
        r = self._score(insts, bundle={**self.bundle, "experiment": {"universe": "u1"}})
        self.assertEqual(r.n_context, 2)
        ctx = _ranks(self.frame.loc[insts])
        self._assert_scores(r.out, ctx, self.bundle["_models"][0])
        # 如果错把 U2 也算进候选集，分数会不同
        wide = _ranks(self.frame.loc[sorted([*U2, *insts])])
        exp_wide = self.bundle["_models"][0].predict(wide[self.bundle["cols"]].to_numpy(np.float32))
        self.assertNotAlmostEqual(self._score_of(r.out, insts[0]), exp_wide[list(wide.index).index(insts[0])], places=6)

    def test_u3_model_ranks_in_u3(self):
        meta = {**self.meta, "u3": [INSTS[0], INSTS[7]]}
        r = self._score([INSTS[5]], bundle={**self.bundle, "experiment": {"universe": "u3"}}, meta=meta)
        self.assertEqual(r.n_context, 3)

    def test_unsupported_universe(self):
        with self.assertRaises(ScoreError) as cm:
            self._score([INSTS[0]], bundle={**self.bundle, "experiment": {"universe": "u9"}})
        self.assertEqual(cm.exception.code, "unsupported_universe")

    def test_stock_without_quote_is_skipped_not_scored(self):
        r = self._score([INSTS[0], "SH601318", INSTS[0]])
        self.assertEqual(r.skipped, [{"instrument": "601318.SH", "inst": "SH601318", "reason": "no_quote"}])
        self.assertEqual(list(r.out["inst"]), [INSTS[0]])
        self.assertEqual(r.n_context, 4)                               # 没有行情的代码不进候选集

    def test_no_scorable(self):
        with self.assertRaises(ScoreError) as cm:
            self._score(["SH601318"])
        self.assertEqual(cm.exception.code, "no_scorable")
        # 当日股票池为空也一样
        with self.assertRaises(ScoreError) as cm:
            self._score(None, meta={**self.meta, "pool": []})
        self.assertEqual(cm.exception.code, "no_scorable")

    def test_feature_mismatch(self):
        with self.assertRaises(ScoreError) as cm:
            self._score([INSTS[0]], bundle={**self.bundle, "cols": ["KMID", "NOPE", "P_RANK_TURN"]})
        self.assertEqual(cm.exception.code, "feature_mismatch")
        self.assertIn("NOPE", cm.exception.message)
        self.assertNotIn("P_RANK_TURN", cm.exception.message)          # 排名特征由服务自己算，不需要快照提供

    def test_seed_ensemble_and_domain_pct(self):
        write_bundle(self.models_dir, "ens", n_models=3, topk=2)
        b = load_bundle(self.models_dir, "ens")
        insts = [INSTS[5], INSTS[6]]
        r = self._score(insts, bundle=b, topk=2, domain_pct=True)
        ctx = _ranks(self.frame.loc[sorted([*U2, *insts])])
        raw = [m.predict(ctx[b["cols"]].to_numpy(np.float32)) for m in b["_models"]]
        sel = [i for i, inst in enumerate(ctx.index) if inst in insts]
        # 多模型集成：各模型的预测先换成"打分子集内"的秩分位再平均（predict.score_day 的口径）
        in_list = np.mean([_rank_pct(p[sel]) for p in raw], axis=0)
        # 域内分位：同一个换算，但在整个候选集（U2 ∪ 清单）内
        whole = np.mean([_rank_pct(p) for p in raw], axis=0)
        for k, pos in enumerate(sel):
            self.assertAlmostEqual(self._score_of(r.out, ctx.index[pos]), in_list[k], places=9)
            self.assertAlmostEqual(r.domain_pct[ctx.index[pos]], whole[pos], places=9)
        self.assertEqual(sorted(r.domain_pct), sorted([*U2, *insts]))
        self.assertEqual(list(r.out["suggest_hold"]), [True, True])

    def test_domain_pct_of_single_model_equals_its_score(self):
        insts = [INSTS[5], INSTS[6]]
        r = self._score(insts, domain_pct=True)
        for inst in insts:
            self.assertEqual(r.domain_pct[inst], self._score_of(r.out, inst))
        self.assertEqual(self._score(insts).domain_pct, {})              # 关掉就没有

    def test_ties_keep_instrument_order(self):
        frame = self.frame.copy()
        frame.loc[INSTS[6]] = frame.loc[INSTS[5]]                       # 两只股票特征完全相同
        r = self._score([INSTS[6], INSTS[5]], topk=1, frame=frame)
        self.assertEqual(list(r.out["inst"]), [INSTS[5], INSTS[6]])     # 快照按 instrument 排序 → 并列时按代码
        self.assertEqual(r.out["score"].iloc[0], r.out["score"].iloc[1])
        self.assertEqual(list(r.out["suggest_hold"]), [True, False])

    def test_topk_and_pool_pct(self):
        r = self._score(None, topk=2)
        self.assertEqual(list(r.out["rank"]), [1, 2, 3, 4])
        self.assertEqual(list(r.out["suggest_hold"]), [True, True, False, False])
        self.assertEqual(list(r.out["pool_pct"]), [1.0, 1 - 1 / 3, 1 - 2 / 3, 0.0])
        self.assertEqual(list(r.out["ts_code"]), [i[2:] + "." + i[:2] for i in r.out["inst"]])
        one = self._score([INSTS[5]], topk=5)
        self.assertEqual(list(one.out["pool_pct"]), [1.0])
        self.assertEqual(list(one.out["suggest_hold"]), [True])

    def test_detail_prefers_pool_rows_then_snapshot(self):
        pool = pd.DataFrame({"trade_date": [DAY], "inst": [POOL[0]], "close": [123.0], "pct_chg": [0.05], "ret5": [0.06],
                             "ret3": [0.04], "amt20": [3e8], "circ_mv": [5e10]})
        got = self._score([POOL[0], INSTS[5]], pool_detail=pool).out.set_index("inst")
        # 股票池成员：建池时落盘的数值，成交额 / 市值换成亿元
        self.assertEqual(got.loc[POOL[0], ["close", "pct_chg", "ret5", "ret3"]].tolist(), [123.0, 0.05, 0.06, 0.04])
        self.assertEqual(got.loc[POOL[0], ["amt20_yi", "circ_mv_yi"]].tolist(), [3.0, 500.0])
        # 其余股票：快照里的列（ret5 取 X_RET5）
        f = self.frame.loc[INSTS[5]]
        self.assertEqual(got.loc[INSTS[5], "close"], f["close"])
        self.assertEqual(got.loc[INSTS[5], "ret5"], f["X_RET5"])
        self.assertEqual(got.loc[INSTS[5], "pct_chg"], f["pct_chg"])
        self.assertAlmostEqual(got.loc[INSTS[5], "circ_mv_yi"], f["circ_mv"] / 1e8)

    def test_detail_falls_back_per_column(self):
        # 建池明细只有部分列、只覆盖清单里的一部分股票：缺的逐列从快照补
        pool = pd.DataFrame({"trade_date": [DAY], "inst": [POOL[0]], "close": [123.0]})
        got = self._score([POOL[0], INSTS[5]], pool_detail=pool).out.set_index("inst")
        self.assertEqual(got.loc[POOL[0], "close"], 123.0)
        self.assertEqual(got.loc[POOL[0], "pct_chg"], self.frame.loc[POOL[0], "pct_chg"])
        self.assertEqual(got.loc[INSTS[5], "close"], self.frame.loc[INSTS[5], "close"])

    def test_pool_rows(self):
        d = self.models_dir.parent / "pool"
        self.assertTrue(pool_rows(d, DAY).empty)                       # 还没有建过池
        rows = pd.DataFrame({"trade_date": [DAY, DAY, "2024-05-09"], "inst": list(INSTS[:3]), "close": [1.0, 2.0, 3.0]})
        d.mkdir()
        rows.to_parquet(d / "pool.parquet", index=False)
        self.assertEqual(list(pool_rows(d, DAY)["inst"]), list(INSTS[:2]))
        self.assertTrue(pool_rows(d, "2024-05-08").empty)
        (d / "pool.parquet").write_bytes(b"not a parquet file")        # 正在被改写等情况：退回快照里的明细列
        self.assertTrue(pool_rows(d, DAY).empty)


def _quiet(_msg: str) -> None:
    pass


def _shape(market: SyntheticMarket, inst: str, tail: Sequence[float], ramp: float = 0.006) -> None:
    """把一只股票整成"一路缓涨 + 最后 len(tail) 天按给定倍数走"：末日的涨跌幅、5 日 / 3 日收益由此精确控制。

    ramp 让收盘价稳定站在 60 日均线之上（末日的收盘 / 均线 ≈ 1.2，随机游走的波动盖不过去）。
    """
    df = market.data[inst]
    n = len(df)
    close = df["close"].to_numpy() * (1.0 + ramp) ** np.arange(n)
    anchor = n - len(tail) - 1
    for k, m in enumerate(tail, start=1):
        close[anchor + k] = close[anchor] * m
    df["close"] = close
    df["open"] = close * 1.002
    df["high"] = np.maximum(df["open"], close) * 1.01
    df["low"] = np.minimum(df["open"], close) * 0.99
    df["volume"] = df["volume"].to_numpy() * 20.0             # 成交额放大 20 倍：20 日均值远高于入池下限 2e8，且保留逐日的随机波动


class TestEquivalenceWithCli(unittest.TestCase):
    """在合成行情上验证：服务快照路径与命令行路径给出同一张表。

    数据集 = SyntheticMarket 的 6 只股票（末尾走势被整成"入池 / 只进 U2 / 两边都不在 / 末日停牌"几种情况）
    + 一只只上市了 30 个交易日的新股（回看 60 日的 Ref 类特征为空）+ 两只走势完全相同的股票（制造并列分数）+ 沪深300。
    模型是线性的桩模型（2 个种子，走秩分位集成），特征是 f158x 的全部 177 列。
    """

    YOUNG, TWIN_A, TWIN_B = "SH600006", "SH600007", "SH600008"
    DETAIL_OUT = ["close", "pct_chg", "ret5", "ret3", "amt20_yi", "circ_mv_yi"]

    @classmethod
    def setUpClass(cls):
        from pool5d.data_ext import write_bin
        from pool5d.pool import cmd_build
        from pool5d_service.app.snapshots import SnapshotStore
        from pool5d_service.pipeline.layout import Layout
        from pool5d_service.pipeline.snapshot import load_snapshot_frame, write_snapshots

        cls._cls_tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        root = Path(cls._cls_tmp.name)
        cls.layout = Layout(root / "data")
        cls.dataset = cls.layout.datasets_dir / "000001"
        market = SyntheticMarket(n_days=150, seed=11)
        cls.cal = market.cal
        cls.day, cls.prev = cls.cal[-1], cls.cal[-2]
        #                                  末日涨幅 →  5 日 / 3 日收益
        _shape(market, "SH600000", [1.00, 1.01, 1.02, 1.030, 1.025, 1.06000])   # +3.4%：入池，在 U2
        _shape(market, "SH600001", [1.00, 1.01, 1.02, 1.035, 1.045, 1.08000])   # +3.3%：入池，在 U2（前一天也在 U2）
        _shape(market, "SH600002", [1.00, 1.01, 1.02, 1.030, 1.020, 1.00980])   # -1.0%：只在 U3
        _shape(market, "SH600003", [1.00, 1.01, 1.02, 1.030, 1.030, 1.12785])   # +9.5%：在 U2，不入池
        _shape(market, "SH600005", [1.00, 1.01, 1.02, 1.030, 1.030, 1.05060])   # +2.0%：在 U2，涨幅不够入池
        _shape(market, "SH600004", [1.00, 1.01, 1.02, 1.030, 1.025, 1.06000])
        market.suspend("SH600003", 60)                                        # 中途停牌一天
        market.suspend("SH600004", 149)                                       # 末日停牌
        market.data[cls.TWIN_A] = market.data["SH600002"].copy()
        market.data[cls.TWIN_B] = market.data["SH600002"].copy()
        market.write(cls.dataset)
        # 新股：只有最后 30 个交易日的数据（bin 从下标 120 开始；上市满 60 个交易日之前进不了任何域）
        young = market.data["SH600001"].iloc[-30:].reset_index(drop=True)
        for col in FIELDS:
            v = young[col].to_numpy(dtype=float) if col in young else np.full(len(young), np.nan)
            write_bin(cls.dataset / "features" / cls.YOUNG.lower() / f"{col}.day.bin", 120, v)
        with (cls.dataset / "instruments" / "all.txt").open("a", encoding="utf-8") as f:
            f.write(f"{cls.YOUNG}\t{cls.cal[120]}\t{cls.cal[-1]}\n")

        # 扩展字段：有成交的日子才有值（与 data_ext.build_ext_bins 一致）。并列股的全部字段必须与 SH600002 相同
        for inst in [*STOCKS, cls.TWIN_A, cls.TWIN_B, cls.YOUNG]:
            start = 120 if inst == cls.YOUNG else 0
            series = young["close"].to_numpy() if inst == cls.YOUNG else market.data[inst]["close"].to_numpy()
            traded = ~np.isnan(series)
            ref = "SH600002" if inst in (cls.TWIN_A, cls.TWIN_B) else inst
            k = STOCKS.index(ref) if ref in STOCKS else 9
            for name, val in (("circ_mv", 5e9 * (1 + k)), ("total_mv", 8e9 * (1 + k)), ("turnover_rate", 1.0 + 0.1 * k),
                              ("volume_ratio", 1.2), ("is_st", 0.0)):
                write_bin(cls.dataset / "features" / inst.lower() / f"{name}.day.bin", start, np.where(traded, val, np.nan))
        cls.paths = cls.layout.paths(cls.dataset, repo_root=root)

        # 建池（写 pool / u2 / u3 bin 和 pool.parquet）→ 最近两个交易日的全市场特征快照
        cmd_build({}, cls.paths, log=_quiet)
        frames = load_snapshot_frame(cls.paths, "f158x", [cls.prev, cls.day], workers=1, log=_quiet)
        written = write_snapshots(frames, cls.layout, cls.dataset, cls.cal, "f158x", keep_days=120, log=_quiet)
        if [w["date"] for w in written] != [cls.prev, cls.day]:
            raise AssertionError(f"快照日期不对：{written}")

        # 模型包：cols 就是 f158x 的全部特征（171 个基础特征 + 6 个排名特征）；u1 / u3 的包另备两个
        cls.feature_cols = feature_names("f158x")
        write_bundle(cls.paths.production_dir, "syn-u2", universe="u2", topk=3, cols=cls.feature_cols, n_models=2)
        for version, universe in (("syn-u1", "u1"), ("syn-u3", "u3")):
            write_bundle(cls.paths.production_dir, version, universe=universe, topk=3, cols=cls.feature_cols, n_models=2,
                         current=False)
        cls.bundle = load_bundle(cls.paths.production_dir, "syn-u2")
        cls.store = SnapshotStore(cls.layout.snapshots_dir, cls.layout.state_dir)
        cls.store.refresh(force=True)
        init_qlib(cls.paths, kernels=1)                                       # 命令行路径用的 qlib

    @classmethod
    def tearDownClass(cls):
        cls._cls_tmp.cleanup()

    # ------------------------------------------------------------------ helpers
    def _load(self, day: str) -> tuple[pd.DataFrame, dict]:
        snap, meta = self.store.load(day)
        self.assertEqual(list(snap.index), sorted(snap.index))              # 服务进程拿到的快照按代码升序
        self.assertEqual(meta["date"], day)
        return snap, meta

    def _members(self, flag: str, day: str) -> list[str]:
        """命令行 predict.main 取训练域成员的方式：qlib 表达式读 $u2 / $u3。"""
        from qlib.data import D

        from pool5d.features import universe_instruments

        f = D.features(universe_instruments(self.paths.ext_dir), [f"${flag}"], start_time=day, end_time=day, freq="day")
        return [i for i, v in zip(f.index.get_level_values("instrument"), f[f"${flag}"].to_numpy()) if v == 1]

    def _assert_same_table(self, svc: pd.DataFrame, cli: pd.DataFrame, msg: str = "") -> None:
        """名次、代码、池内分位、建议持仓逐项相等；分数误差 < 1e-12（CSV 往返也在这精度内）。"""
        cols = ["rank", "inst", "ts_code", "pool_pct", "suggest_hold"]
        self.assertEqual(len(svc), len(cli), msg)
        pd.testing.assert_frame_equal(svc[cols].reset_index(drop=True), cli[cols].reset_index(drop=True), check_dtype=False,
                                      check_exact=False, rtol=0, atol=1e-12)
        np.testing.assert_allclose(svc["score"].to_numpy(dtype=float), cli["score"].to_numpy(dtype=float), rtol=0, atol=1e-12,
                                   equal_nan=True, err_msg=msg)

    def _run_predict(self, day: str, pool_file: Path | None) -> tuple[pd.DataFrame, str]:
        """走真实的命令行入口 python -m pool5d predict（配置文件 → 读 CURRENT 指向的模型包 → 写 csv）。"""
        import yaml

        from pool5d import predict as predict_mod

        cfg = {"backtest": {"benchmark": "SH000300"},
               "paths": {"repo_root": str(self.paths.repo_root), "base_dir": str(self.paths.base_dir),
                         "data_root": str(self.paths.data_root), "ext_dir": str(self.paths.ext_dir),
                         "ext_raw_dir": str(self.paths.ext_raw_dir), "feature_dir": str(self.paths.feature_dir),
                         "pool_dir": str(self.paths.pool_dir), "outputs_dir": str(self.paths.outputs_dir)}}
        cfg_file = self.paths.repo_root / f"base_{pool_file is None}.yaml"
        cfg_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        out_dir = self.paths.repo_root / "scores"
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = predict_mod.main(argparse.Namespace(config=str(cfg_file), date=day, pool_file=str(pool_file) if pool_file else None,
                                                      bundle=None, out_dir=str(out_dir), topk=None, n_jobs=1))
        self.assertEqual(rc, 0, buf.getvalue())
        return pd.read_csv(out_dir / f"score_{day.replace('-', '')}.csv"), buf.getvalue()

    # ------------------------------------------------------------------ 服务快照路径 vs 命令行函数
    def test_membership_comes_from_the_same_pool_rules(self):
        from pool5d.pool import PoolParams, pool_on_date

        snap, meta = self._load(self.day)
        u2 = self._members("u2", self.day)
        self.assertEqual(set(u2), {"SH600000", "SH600001", "SH600003", "SH600005"})
        self.assertEqual(set(meta["u2"]), set(u2))
        self.assertEqual(set(meta["pool"]), {"SH600000", "SH600001"})
        self.assertEqual(set(meta["u3"]), {"SH600000", "SH600001", "SH600002", "SH600003", "SH600005", self.TWIN_A, self.TWIN_B})
        self.assertEqual((meta["u2_size"], meta["pool_size"]), (4, 2))
        # 名单里的"股票池" = 命令行自动建池（pool_on_date）的结果
        auto = pool_on_date(self.paths.ext_dir, self.day, PoolParams.from_yaml())
        self.assertEqual(list(auto["inst"]), ["SH600000", "SH600001"])
        # 末日停牌、上市不满 60 个交易日的股票不在任何域里；快照里也没有停牌股
        self.assertNotIn("SH600004", snap.index)
        self.assertIn(self.YOUNG, snap.index)
        for name in ("u2", "u3", "pool"):
            self.assertNotIn(self.YOUNG, meta[name])
            self.assertNotIn("SH600004", meta[name])
        self.assertEqual(len(snap.columns), len(self.feature_cols) - len(CONTEXT_FIELDS) + len(EXTRA_NAMES))

    def test_request_list_matches_live_features(self):
        from pool5d.features import add_context
        from pool5d_service.app.scoring import _with_datetime

        day = self.day
        snap, meta = self._load(day)
        u2 = self._members("u2", day)
        # 清单故意乱序，含停牌股、新股、并列股、不在训练域的股票
        insts = ["SH600003", self.TWIN_B, "SH600004", "SH600000", self.YOUNG, self.TWIN_A, "SH600002", "SH600005"]
        cli_day, cli_x, cli_missing = live_features(insts, "f158x", day, context=u2)
        self.assertIsNone(cli_x)
        self.assertEqual(cli_missing, ["SH600004"])
        cli = build_output(score_day(self.bundle, cli_day, None), None, 3)
        svc = score(self.bundle, snap, meta, insts, 3, day, pool_rows(self.layout.pool_dir, day))
        self.assertEqual(svc.skipped, [{"instrument": "600004.SH", "inst": "SH600004", "reason": "no_quote"}])
        self.assertEqual(svc.n_context, len(set(u2) | set(insts)) - 1)
        # 进入 score_day 的特征矩阵逐元素相同：服务 = 快照子集 → add_context；命令行 = qlib 即时计算 → add_context
        svc_day = add_context(_with_datetime(snap.loc[sorted((set(u2) | set(insts)) - {"SH600004"})], day))
        svc_day = svc_day[svc_day.index.get_level_values("instrument").isin(insts)]
        self.assertEqual(list(svc_day.index.get_level_values("instrument")), list(cli_day.index.get_level_values("instrument")))
        np.testing.assert_array_equal(svc_day[self.feature_cols].to_numpy(dtype=np.float32),
                                      cli_day[self.feature_cols].to_numpy(dtype=np.float32))
        self._assert_same_table(svc.out, cli)
        inst_order = list(svc.out["inst"])
        self.assertLess(inst_order.index(self.TWIN_A), inst_order.index(self.TWIN_B))   # 并列分数按代码先后
        self.assertEqual(inst_order[-1], self.YOUNG)                                   # 新股有特征为空 → 分数为空 → 排最后
        self.assertTrue(np.isnan(svc.out["score"].iloc[-1]))
        self.assertEqual(list(svc.out["suggest_hold"]), [True, True, True, False, False, False, False])

    def test_previous_day_when_the_suspended_stock_traded(self):
        # 前一天：SH600004 有行情，要参与打分；当天 U2 只剩 SH600001
        snap, meta = self._load(self.prev)
        u2 = self._members("u2", self.prev)
        self.assertEqual(u2, ["SH600001"])
        insts = [self.TWIN_A, "SH600004", "SH600003", self.YOUNG, "SH600002", "SH600001"]
        cli_day, _, cli_missing = live_features(insts, "f158x", self.prev, context=u2)
        self.assertEqual(cli_missing, [])
        cli = build_output(score_day(self.bundle, cli_day, None), None, 3)
        svc = score(self.bundle, snap, meta, insts, 3, self.prev, pool_rows(self.layout.pool_dir, self.prev))
        self.assertEqual(svc.skipped, [])
        self.assertEqual(svc.n_context, 6)
        self._assert_same_table(svc.out, cli)

    def test_u1_and_u3_models(self):
        from pool5d.retrain import load_bundle as cli_load_bundle

        insts = ["SH600000", "SH600002", self.TWIN_A, "SH600005"]
        for version in ("syn-u1", "syn-u3"):
            cli_bundle, _ = cli_load_bundle(self.paths, self.paths.production_dir / version)
            svc_bundle = load_bundle(self.paths.production_dir, version)
            universe = cli_bundle["experiment"]["universe"]
            context = None if universe == "u1" else self._members("u3", self.day)
            snap, meta = self._load(self.day)
            cli_day, _, _ = live_features(insts, "f158x", self.day, context=context)
            cli = build_output(score_day(cli_bundle, cli_day, None), None, 3)
            svc = score(svc_bundle, snap, meta, insts, 3, self.day, pd.DataFrame())
            self._assert_same_table(svc.out, cli, msg=version)
            self.assertEqual(svc.n_context, len(insts) if universe == "u1" else len(set(context) | set(insts)))

    def test_snapshot_rows_are_live_features_for_every_stock(self):
        """快照 = live_features 对全体沪深 A 股的当日特征表（去掉当日没行情的行），两个交易日都比。"""
        from pool5d.features import universe_instruments

        stocks = universe_instruments(self.paths.ext_dir)
        self.assertEqual(len(stocks), 9)
        base = [c for c in self.feature_cols if not c.startswith("P_RANK_")]
        for day in (self.prev, self.day):
            snap, _ = self.store.load(day)
            cli_day, _, cli_missing = live_features(stocks, "f158x", day)
            self.assertEqual(cli_missing, ["SH600004"] if day == self.day else [])
            self.assertEqual(set(snap.index), set(stocks) - set(cli_missing))
            for inst in snap.index:
                np.testing.assert_array_equal(snap.loc[inst, base].to_numpy(dtype=np.float32),
                                              cli_day.xs(inst, level="instrument").iloc[0][base].to_numpy(dtype=np.float32),
                                              err_msg=f"{day} {inst}")
            self.assertEqual(list(snap.columns), base + EXTRA_NAMES)
            # 新股上市不满 60 个交易日：回看 60 日的 Ref 类特征是空值（Mean 类只用到已有的天数）。两条路径一致
            self.assertTrue(np.isnan(snap.loc[self.YOUNG, "X_RET60"]))
            self.assertFalse(np.isnan(snap.loc[self.YOUNG, "X_MA60DEV"]))

    # ------------------------------------------------------------------ 真实的命令行入口 vs 服务
    def test_predict_main_with_pool_file(self):
        day = self.day
        snap, meta = self._load(day)
        pool_file = self.paths.repo_root / "pool.csv"                    # 三种代码写法 + 重复 + 停牌 + 新股 + 数据集里没有的代码
        pd.DataFrame({"code": ["600000.SH", "SH600000", "600002", "SH600003", "SH600004", "600006", "000001"]}).to_csv(
            pool_file, index=False)
        cli, output = self._run_predict(day, pool_file)
        self.assertIn("syn-u2", output)
        self.assertIn("2 只当日没有行情", output)
        insts = read_pool_file(pool_file)
        svc = score(self.bundle, snap, meta, insts, 3, day, pool_rows(self.layout.pool_dir, day))
        self.assertEqual(sorted(s["inst"] for s in svc.skipped), ["SH600004", "SZ000001"])
        self.assertEqual(len(svc.out), 4)
        self._assert_same_table(svc.out, cli)
        # 外部清单不带明细：命令行的输出表只有排名列，服务另外补了明细
        self.assertEqual(list(cli.columns), ["rank", "inst", "ts_code", "score", "pool_pct", "suggest_hold"])

    def test_predict_main_auto_pool_equals_default_sheet(self):
        """不带清单的命令行（自动建池）= 服务的"当日默认打分表"（/v1/scores/{date}）：含明细列。"""
        day = self.day
        snap, meta = self._load(day)
        cli, _ = self._run_predict(day, None)
        svc = score(self.bundle, snap, meta, None, 3, day, pool_rows(self.layout.pool_dir, day))
        self.assertEqual(list(cli["inst"]), ["SH600000", "SH600001"])
        self.assertEqual(list(cli.columns), ["rank", "inst", "ts_code", "score", *self.DETAIL_OUT, "pool_pct", "suggest_hold"])
        self._assert_same_table(svc.out, cli)
        pd.testing.assert_frame_equal(svc.out.set_index("inst")[self.DETAIL_OUT], cli.set_index("inst")[self.DETAIL_OUT])

    def test_detail_columns(self):
        from pool5d.pool import PoolParams, pool_on_date

        day = self.day
        snap, meta = self._load(day)
        auto = pool_on_date(self.paths.ext_dir, day, PoolParams.from_yaml()).set_index("inst")
        insts = ["SH600000", "SH600002", self.YOUNG]
        out = score(self.bundle, snap, meta, insts, 3, day, pool_rows(self.layout.pool_dir, day)).out.set_index("inst")
        for c in DETAIL_COLS:
            col = c + ("_yi" if c in ("amt20", "circ_mv") else "")
            # 股票池成员：与命令行自动建池的明细逐值相同（同一趟 eval_instrument 的结果，float64 落盘）
            self.assertEqual(out.loc["SH600000", col], auto.loc["SH600000", c] / (1e8 if c in ("amt20", "circ_mv") else 1))
            # 其余股票：快照里的明细列；ret5 取 X_RET5
            for inst in insts[1:]:
                src = SNAPSHOT_DETAIL[c]
                self.assertEqual(out.loc[inst, col], float(snap.loc[inst, src]) / (1e8 if c in ("amt20", "circ_mv") else 1))
        # 两条路径的明细含义一致：收盘价相同（float32），涨跌幅只差 float32 的计算精度
        self.assertEqual(snap.loc["SH600000", "close"], auto.loc["SH600000", "close"])
        self.assertAlmostEqual(float(snap.loc["SH600000", "pct_chg"]), auto.loc["SH600000", "pct_chg"], places=6)
        self.assertAlmostEqual(float(snap.loc["SH600000", "ret3"]), auto.loc["SH600000", "ret3"], places=6)
        self.assertAlmostEqual(float(snap.loc["SH600000", "amt20"]), auto.loc["SH600000", "amt20"], delta=auto.loc["SH600000", "amt20"] * 1e-6)


if __name__ == "__main__":
    unittest.main()
