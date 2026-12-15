"""训练数据与滚动训练的单元测试：python -m unittest tests.test_pipeline -v

覆盖：
  - 交易日历的下标运算、滚动分段（间隔、早停窗口）；
  - Panel 的标签处理（秩分位 / 原始 / 二分类）、按日抽样、截面过小剔除；
  - 滚动训练不泄漏：预测段的标签规律在训练截止日之后才改变，模型不应学到新规律；
  - IC 计算（完全单调 = ±1、常数分数为 NaN）与 Newey-West t 值；
  - 端到端：合成行情 -> 特征仓库 -> 基准落盘 -> 规则与线性实验 -> 台账 / 分数落盘。
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pool5d.config import Paths  # noqa: E402
from pool5d.data_ext import write_bin  # noqa: E402
from pool5d.dataset import Panel, TradingCalendar, cs_rank_norm, daily_rank_ic, ic_summary, load_panel_frame, newey_west_t  # noqa: E402
from pool5d.features import FLAGS, LABEL_NAME, feature_names  # noqa: E402
from pool5d.models import BaseModel, make_model  # noqa: E402
from pool5d.walkforward import run_walk_forward, walk_forward_segments  # noqa: E402
from tests.synthetic import INDEX, STOCKS, SyntheticMarket  # noqa: E402

DAYS = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2020-01-01", periods=200)]


class TestCalendar(unittest.TestCase):
    def setUp(self):
        self.cal = TradingCalendar(DAYS)

    def test_idx_and_shift(self):
        self.assertEqual(self.cal.idx(DAYS[10]), 10)
        self.assertEqual(self.cal.shift(DAYS[10], 5), DAYS[15])
        self.assertEqual(self.cal.shift(DAYS[10], -5), DAYS[5])
        self.assertEqual(self.cal.shift(DAYS[1], -10), DAYS[0])          # 越界截断
        # 周末：2020-01-04 是周六，取之前最近的交易日（01-03）；周一 01-06 是下一个交易日
        self.assertEqual(self.cal.idx("2020-01-04"), 2)
        self.assertEqual(self.cal.idx("2020-01-05"), 2)
        self.assertEqual(self.cal.idx("2020-01-06"), 3)


class TestSegments(unittest.TestCase):
    def test_boundaries_embargo_and_early_stop_window(self):
        cal = TradingCalendar(DAYS)
        segs = walk_forward_segments(cal, DAYS[120], DAYS[199], step_days=30, embargo_days=10, valid_months=6)
        self.assertEqual([(s.pred_start, s.pred_end) for s in segs],
                         [(DAYS[120], DAYS[149]), (DAYS[150], DAYS[179]), (DAYS[180], DAYS[199])])
        for s in segs[:1]:                                          # 第 1 段：早停窗口的起点早于日历首日
            self.assertEqual(cal.shift(s.pred_start, -10), s.train_end)
            self.assertEqual(s.fit_end, DAYS[0])
            self.assertLess(cal.idx(s.fit_end), cal.idx(s.train_end))        # 早停集非空
        for s in segs[1:]:                                          # 后面的段：早停窗口约为 6 个月
            self.assertEqual(cal.shift(s.pred_start, -10), s.train_end)    # 训练截止 = 预测起点往前 10 个交易日
            anchor = (pd.Timestamp(s.train_end) - pd.DateOffset(months=6)).strftime("%Y-%m-%d")
            self.assertEqual(cal.idx(s.fit_end), cal.idx(anchor))
            self.assertGreater(cal.idx(s.train_end) - cal.idx(s.fit_end), 100)
        self.assertEqual([s.index for s in segs], [0, 1, 2])

    def test_early_stop_window_never_exceeds_training_end(self):
        cal = TradingCalendar(DAYS)
        segs = walk_forward_segments(cal, DAYS[5], DAYS[40], step_days=10, embargo_days=10, valid_months=12)
        self.assertEqual(segs[0].train_end, DAYS[0])                            # 预测起点太早：训练截止被截到日历首日
        self.assertEqual(segs[0].fit_end, DAYS[0])


def make_panel(rng, n_days=120, n_inst=30, switch_day=95, noise=0.2) -> Panel:
    """标签规律：switch_day 之前由 F1 决定，之后由 F2 决定。最后 6 天的标签未知。"""
    days = pd.bdate_range("2020-01-01", periods=n_days)
    recs = []
    for i, day in enumerate(days):
        for k in range(n_inst):
            f1, f2 = rng.normal(size=2)
            driver = f1 if i < switch_day else f2
            y = 0.1 * driver + noise * 0.1 * rng.normal()
            if i >= n_days - 6:
                y = np.nan
            recs.append((day, f"S{k:03d}", f1, f2, y, k % 3 != 0))
    df = pd.DataFrame(recs, columns=["datetime", "instrument", "F1", "F2", LABEL_NAME, "in_pool"])
    df = df.set_index(["datetime", "instrument"]).sort_index()
    df.index.names = ["datetime", "instrument"]
    df = df.astype({LABEL_NAME: np.float32, "in_pool": int})
    df["in_u2"] = ((df["in_pool"] == 1) | (df.index.get_level_values("instrument").str[1].astype(int) % 2 == 0)).astype(int)
    return Panel.from_frame(df, ["F1", "F2"])


class TestPanel(unittest.TestCase):
    def test_rank_target_is_symmetric_within_day(self):
        rng = np.random.default_rng(0)
        p = make_panel(rng)
        m = p.day_mask(DAYS[0], DAYS[100])
        X, y, w = p.xy(m)
        self.assertIsNone(w)
        self.assertEqual(X.shape, (101 * 30, 2))
        self.assertTrue(np.isfinite(y).all())
        # 每个交易日的秩分位精确中心化（均值为 0），均方根约等于 1
        d = p.day[m & ~np.isnan(p.y)]
        s = pd.Series(y).groupby(d)
        np.testing.assert_allclose(s.mean(), 0.0, atol=1e-5)
        np.testing.assert_allclose(np.sqrt(s.apply(lambda v: float(np.mean(v ** 2)))), 1.0, atol=0.05)

    def test_sign_target_and_raw_target(self):
        rng = np.random.default_rng(1)
        p = make_panel(rng)
        m = p.day_mask(DAYS[0], DAYS[50])
        X, y, _ = p.xy(m, target="sign")
        self.assertTrue(set(np.unique(y)) <= {0.0, 1.0})
        d = p.day[m]
        self.assertTrue(np.allclose(pd.Series(y).groupby(d).mean(), 0.5, atol=0.06))
        _, y_raw, _ = p.xy(m, target="raw")
        np.testing.assert_array_equal(y_raw, p.y[m])
        # upN：5 日收益超过 N% 记 1（绝对阈值，不随截面变化）；非法目标名报错
        _, y_up, _ = p.xy(m, target="up3")
        self.assertTrue(np.array_equal(y_up, (p.y[m] > 0.03).astype(np.float32)))
        self.assertTrue(set(np.unique(y_up)) <= {0.0, 1.0})
        # rz：稳健 z 分数（回归目标），每日中位数为 0，截断在 ±3
        _, y_rz, _ = p.xy(m, target="rz")
        self.assertLessEqual(float(np.abs(y_rz).max()), 3.0)
        np.testing.assert_allclose(pd.Series(y_rz).groupby(d).median(), 0.0, atol=1e-5)
        self.assertGreater(float(pd.Series(y_rz).groupby(d).std().mean()), 0.5)
        from pool5d.dataset import check_target, is_binary_target, up_threshold
        from pool5d.models import XGB

        self.assertEqual(check_target("rank"), "rank")
        self.assertEqual(check_target("up2"), "up2")
        self.assertAlmostEqual(up_threshold("up2.5"), 0.025)
        self.assertTrue(is_binary_target("up5") and is_binary_target("sign"))
        self.assertFalse(is_binary_target("rank") or is_binary_target("raw") or is_binary_target("rz"))
        for bad in ("up", "upabc", "up0", "up150", "ups"):
            with self.assertRaises(ValueError):
                check_target(bad)
        with self.assertRaises(ValueError):
            p.xy(m, target="median")
        self.assertEqual(XGB(target="up3").target, "up3")

    def test_day_step_samples_whole_trading_days(self):
        rng = np.random.default_rng(2)
        p = make_panel(rng)
        full = p.day_mask(DAYS[0], DAYS[100])
        days_used = np.unique(p.day[full])                        # 101 个交易日，每天 30 只
        for step in (2, 4):
            Xs, ys, _ = p.xy(full, day_step=step)
            self.assertEqual(Xs.shape, (int(len(days_used[days_used % step == 0]) * 30), 2))

    def test_min_cross_drops_thin_days(self):
        recs = [(DAYS[0], f"S{k}", 1.0, 2.0, 0.01, 1) for k in range(10)] + [(DAYS[1], f"S{k}", 1.0, 2.0, 0.02, 1) for k in range(3)]
        df = pd.DataFrame(recs, columns=["datetime", "instrument", "F1", "F2", LABEL_NAME, "in_pool"])
        df = df.set_index(["datetime", "instrument"]).sort_index()
        df.index.names = ["datetime", "instrument"]
        p = Panel.from_frame(df.astype({LABEL_NAME: np.float32, "in_pool": int}), ["F1", "F2"])
        self.assertEqual(len(p.xy(np.ones(len(p), dtype=bool))[1]), 13)
        self.assertEqual(len(p.xy(np.ones(len(p), dtype=bool), min_cross=5)[1]), 10)   # 第 2 天只有 3 只，被剔除

    def test_sample_weights(self):
        rng = np.random.default_rng(4)
        p = make_panel(rng)
        m = p.day_mask(DAYS[0], DAYS[100])
        d = p.day[m & ~np.isnan(p.y)]
        # top：按当日标签分位加权（1 → 3），每天权重最大的就是标签最高的那只
        _, y, w = p.xy(m, sample_weight="top")
        self.assertTrue(((w >= 1.0) & (w <= 3.0 + 1e-9)).all())
        np.testing.assert_allclose(w[pd.Series(y).groupby(d).idxmax().to_numpy()], 3.0)
        # recent：同一天内权重相同，最早的一天 1、最近的一天 2
        _, _, wr = p.xy(m, sample_weight="recent")
        days = np.unique(d)
        np.testing.assert_allclose(np.unique(wr[d == days[0]]), 1.0)
        np.testing.assert_allclose(np.unique(wr[d == days[-1]]), 2.0)
        self.assertTrue((pd.Series(wr).groupby(d).nunique() == 1).all())
        with self.assertRaises(ValueError):
            p.xy(m, sample_weight="unknown")

    def test_series_and_labels_are_pool_only(self):
        rng = np.random.default_rng(3)
        p = make_panel(rng)
        m = p.day_mask(DAYS[10], DAYS[20])
        lab = p.labels(m)
        self.assertTrue(lab.index.names == ["datetime", "instrument"])
        self.assertEqual(set(lab.index.get_level_values("instrument")),
                         {f"S{k:03d}" for k in range(30) if k % 3 != 0})
        s = p.series(m, np.arange(int(m.sum())), "score")
        self.assertEqual(len(s), int(m.sum()))
        self.assertEqual(s.index.names, ["datetime", "instrument"])


class TestWalkForward(unittest.TestCase):
    def test_no_leakage_across_training_cutoff(self):
        rng = np.random.default_rng(4)
        p = make_panel(rng)
        cal = TradingCalendar(DAYS)
        segs = walk_forward_segments(cal, DAYS[100], DAYS[113], step_days=14, embargo_days=10, valid_months=2)
        self.assertEqual(len(segs), 1)
        seg = segs[0]
        self.assertEqual(cal.idx(seg.train_end), 90)          # 训练截止在第 90 天，标签规律在第 95 天才改变
        res = run_walk_forward(p, segs, {"class": "linear", "alpha": 1e-3}, train_start=DAYS[0], n_jobs=1,
                               keep_model=True)
        self.assertEqual(len(res.scores), int(p.in_pool[p.day_mask(DAYS[100], DAYS[113]) & ~np.isnan(p.y)].sum()))
        # 拟合样本只到 fit_end，且不含标签未实现的行
        self.assertEqual(int(res.segments["n_fit"].iloc[0]), int(((p.day <= cal.idx(seg.fit_end)) & ~np.isnan(p.y)).sum()))
        self.assertEqual(int(res.segments["n_valid"].iloc[0]),
                         int(((p.day > cal.idx(seg.fit_end)) & (p.day <= cal.idx(seg.train_end))).sum()))
        beta = res.model.beta
        self.assertGreater(abs(beta[0]) / (abs(beta[1]) + 1e-12), 20.0)   # 学到的是 F1，而不是 F2
        # 预测段的分数与 F1 高度相关（模型只用训练截止日之前的样本），而与段内真实标签不相关
        m = p.day_mask(DAYS[100], DAYS[113]) & p.in_pool & ~np.isnan(p.y)
        corr = np.corrcoef(res.scores.to_numpy(), p.X[m][:, 0])[0, 1]
        self.assertGreater(abs(corr), 0.95)
        ic = daily_rank_ic(res.scores, res.labels).mean()
        self.assertLess(abs(ic), 0.25)

    def test_train_start_limits_fitting_rows(self):
        rng = np.random.default_rng(5)
        p = make_panel(rng)
        cal = TradingCalendar(DAYS)
        segs = walk_forward_segments(cal, DAYS[100], DAYS[113], step_days=14, embargo_days=10, valid_months=2)
        full = run_walk_forward(p, segs, {"class": "linear"}, train_start=DAYS[0], n_jobs=1)
        later = run_walk_forward(p, segs, {"class": "linear"}, train_start=DAYS[40], n_jobs=1)
        self.assertLess(int(later.segments["n_fit"].iloc[0]), int(full.segments["n_fit"].iloc[0]))
        self.assertEqual(later.segments["train_start"].iloc[0], DAYS[40])
        # 早停集不受 train_start 影响
        self.assertEqual(int(later.segments["n_valid"].iloc[0]), int(full.segments["n_valid"].iloc[0]))


class TestIC(unittest.TestCase):
    def _data(self, rng, n_days=60, n=40):
        days = pd.bdate_range("2023-01-01", periods=n_days)
        idx = pd.MultiIndex.from_product([days, [f"S{k}" for k in range(n)]], names=["datetime", "instrument"])
        label = pd.Series(rng.normal(size=len(idx)), index=idx)
        return idx, label

    def test_perfect_and_reversed_and_constant(self):
        rng = np.random.default_rng(6)
        idx, label = self._data(rng)
        ic = daily_rank_ic(label, label)
        self.assertTrue(np.allclose(ic.to_numpy(), 1.0))
        self.assertTrue(np.allclose(daily_rank_ic(-label, label).to_numpy(), -1.0))
        const = pd.Series(1.0, index=idx)
        self.assertTrue(daily_rank_ic(const, label).isna().all())
        s = ic_summary(daily_rank_ic(label * 0.5 + 0.1, label))
        self.assertAlmostEqual(s["rank_ic"], 1.0)
        self.assertEqual(s["n_days"], 60)

    def test_summary_fields(self):
        rng = np.random.default_rng(7)
        idx, label = self._data(rng)
        score = label + rng.normal(scale=3.0, size=len(label))
        s = ic_summary(daily_rank_ic(score, label), hold_days=5)
        for k in ("rank_ic", "icir", "pos_day_rate", "pos_month_rate", "t_stat", "n_days"):
            self.assertIn(k, s)
        self.assertEqual(s["n_days"], 60)
        self.assertTrue(-1 <= s["rank_ic"] <= 1)
        # 独立同分布白噪声的均值 t 值不应很大
        x = rng.normal(size=2000)
        self.assertLess(abs(newey_west_t(x, 5)), 4.0)
        strong = 0.1 + rng.normal(scale=0.01, size=2000)
        self.assertGreater(newey_west_t(strong, 5), 10.0)

    def test_model_registry(self):
        m = make_model({"class": "linear", "alpha": 2.0, "params": {"clip": 3.0}}, seed=1, n_jobs=1)
        self.assertEqual(m.alpha, 2.0)
        self.assertEqual(m.params["clip"], 3.0)
        self.assertEqual(m.seed, 1)

    def test_boosting_wrappers_early_stopping_and_binary(self):
        """XGBoost / CatBoost：早停后只用 best_iteration 之前的树预测；sign 目标输出 [0, 1] 的概率。"""
        rng = np.random.default_rng(0)
        X = rng.normal(size=(600, 5)).astype(np.float32)
        y = (X[:, 0] + 0.5 * X[:, 1] + 0.1 * rng.normal(size=600)).astype(np.float32)
        y[:40] += np.linspace(0.0, 5.0, 40)          # 尾部放一些大值，让 l2 损失先降后升
        cut = 400
        for name in ("xgb", "catboost"):
            spec = {"class": name, "num_boost_round": 300, "early_stopping_rounds": 5}
            try:
                m = make_model(spec, seed=0, n_jobs=2)
            except ImportError:  # 没装可选依赖
                continue
            m.fit(X[:cut], y[:cut], X[cut:], y[cut:])
            self.assertLess(m.info["best_iter"], 300, name)
            p = m.predict(X[cut:])
            self.assertEqual(p.shape, (200,))
            self.assertTrue(np.isfinite(p).all(), name)
            self.assertGreater(np.corrcoef(p, y[cut:])[0, 1], 0.8, name)
            self.assertEqual(len(m.feature_importance()), 5)
            b = make_model({**spec, "target": "up3"}, seed=0, n_jobs=2)
            b.fit(X[:cut], (y[:cut] > 1.0).astype(np.float32), X[cut:], (y[cut:] > 1.0).astype(np.float32))
            pb = b.predict(X[cut:])
            self.assertTrue(((pb >= 0) & (pb <= 1)).all(), name)
            self.assertGreater(np.corrcoef(pb, y[cut:])[0, 1], 0.5, name)
            path = Path(self.tmp.name) / f"{name}.joblib" if hasattr(self, "tmp") else Path(tempfile.gettempdir()) / f"pool5d_{name}.joblib"
            m.save(path)
            self.assertTrue(np.allclose(BaseModel.load(path).predict(X[cut:]), p), name)

    def test_torch_models_fit_predict_save(self):
        """MLP 吃二维特征，ALSTM / GRU 吃 [样本, 窗口, 特征]；都能拟合、预测、保存后再加载。"""
        from pool5d.models import model_window

        rng = np.random.default_rng(0)
        y = rng.normal(size=300).astype(np.float32)
        X2 = np.stack([y + rng.normal(size=300), rng.normal(size=300)], axis=1).astype(np.float32)
        X3 = np.repeat(X2[:, None, :], 6, axis=1) * np.linspace(0.5, 1.5, 6)[None, :, None]
        X3[0, 0, 0] = np.nan                                   # 缺失值应被填成 0，不能产生 nan
        self.assertEqual(model_window({"class": "gru"}), 20)
        self.assertEqual(model_window({"class": "alstm", "window": 10}), 10)
        self.assertEqual(model_window({"class": "lgbm"}), 0)
        small = {"hidden_size": 8, "num_layers": 1, "max_epochs": 3, "batch_size": 64}
        cases = [({"class": "mlp", "hidden": [16], "max_epochs": 3, "batch_size": 64}, X2),
                 ({"class": "alstm", "window": 6, **small}, X3), ({"class": "gru", "window": 6, **small}, X3)]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            for spec, X in cases:
                m = make_model({**spec, "target": "rank"}, seed=0, n_jobs=1)
                m.fit(X[:200], y[:200], X[200:], y[200:])
                self.assertGreaterEqual(m.info["best_epoch"], 1)
                pred = m.predict(X)
                self.assertEqual(pred.shape, (len(X),))
                self.assertTrue(np.isfinite(pred).all(), spec["class"])
                again = type(m).load(m.save(Path(tmp) / f"{spec['class']}.pkl"))
                self.assertTrue(np.allclose(again.predict(X[:16]), pred[:16]))
        with self.assertRaises(ValueError):                   # MLP 收到三维输入应报错
            make_model({"class": "mlp", "max_epochs": 1}, seed=0, n_jobs=1).fit(X3[:50], y[:50], X3[50:60], y[50:60])


class TestFetchResume(unittest.TestCase):
    """日常同步的断点续传：Tushare 还没发布的交易日不能被记成已完成（否则那一天的股票池会整体为空）。"""

    DATES = ["20240102", "20240103", "20240104", "20240105"]

    class Client:
        def __init__(self, published):
            self.published = set(published)
            self.calls = 0

        def query(self, api_name, fields, **kw):
            self.calls += 1
            if "trade_date" in kw:
                days = [kw["trade_date"]]
            else:
                days = [d for d in TestFetchResume.DATES if kw["start_date"] <= d <= kw["end_date"]]
            days = [d for d in days if d in self.published]
            if not days:
                return pd.DataFrame(columns=fields)
            return pd.DataFrame({"ts_code": ["600000.SH"] * len(days), "trade_date": days, "circ_mv": [1.0] * len(days),
                                 "pre_close": [1.0] * len(days), "up_limit": [1.1] * len(days), "down_limit": [0.9] * len(days),
                                 "name": ["*ST甲"] * len(days), "type": ["ST"] * len(days)})

    @staticmethod
    def _noop(_m):
        pass

    def test_daily_tables_retry_unpublished_days(self):
        from pool5d.data_ext import fetch_by_date, last_fetched_date

        fields, numeric = ["ts_code", "trade_date", "circ_mv"], ["circ_mv"]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            raw = Path(tmp)
            client = self.Client(self.DATES[:2])
            part = raw / "daily_basic"
            t = fetch_by_date(client, "daily_basic", fields, numeric, self.DATES, part, days_per_part=2, log=self._noop)
            self.assertEqual(sorted(t["trade_date"].unique()), self.DATES[:2])
            self.assertEqual(last_fetched_date(raw), "20240103")          # 以最后一个有数据的日子为准
            client.published.add(self.DATES[2])
            t = fetch_by_date(client, "daily_basic", fields, numeric, self.DATES, part, days_per_part=2, log=self._noop)
            self.assertEqual(sorted(t["trade_date"].unique()), self.DATES[:3])
            self.assertEqual(len(t), 3)                                    # 已完成的日子不重复拉
            # 一天的数据都没有：不写空分片，也不报错
            t = fetch_by_date(self.Client([]), "stk_limit", fields, numeric, self.DATES, raw / "stk_limit", log=self._noop)
            self.assertTrue(t.empty)
            self.assertEqual(list((raw / "stk_limit").glob("part_*.parquet")), [])

    def test_stock_st_stops_at_unpublished_day(self):
        from pool5d.data_ext import fetch_stock_st

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            part = Path(tmp) / "stock_st"
            t = fetch_stock_st(self.Client(self.DATES[:2]), self.DATES, part, window=4, log=self._noop)
            self.assertEqual(sorted(t["trade_date"].unique()), self.DATES[:2])
            self.assertEqual([p.stem for p in part.glob("st_*.parquet")], ["st_20240102_20240103"])
            t = fetch_stock_st(self.Client(self.DATES), self.DATES, part, window=4, log=self._noop)
            self.assertEqual(sorted(t["trade_date"].unique()), self.DATES)  # 之后发布的交易日会被补上
            # 整个窗口都没发布：不写分片
            part2 = Path(tmp) / "stock_st2"
            t = fetch_stock_st(self.Client([]), self.DATES, part2, window=4, log=self._noop)
            self.assertTrue(t.empty)
            self.assertEqual(list(part2.glob("st_*.parquet")), [])


class TestEndToEnd(unittest.TestCase):
    """合成行情上的完整链路：特征仓库 -> 基准 -> 规则/线性实验 -> 台账。"""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        root = Path(cls.tmp.name)
        n_days = 150
        cls.market = SyntheticMarket(n_days=n_days, seed=11)
        ext = root / "qlib_ext"
        cls.market.write(ext)
        cls.cal = cls.market.cal
        # 扩展字段与三个训练域：有成交的日子都在域内
        for inst in STOCKS:
            d = ext / "features" / inst.lower()
            close = cls.market.data[inst]["close"].to_numpy()
            traded = ~np.isnan(close)
            ones = np.where(traded, 1.0, np.nan)
            write_bin(d / "circ_mv.day.bin", 0, np.where(traded, 5e9, np.nan))
            write_bin(d / "turnover_rate.day.bin", 0, np.where(traded, 1.5, np.nan))
            write_bin(d / "is_st.day.bin", 0, np.where(traded, 0.0, np.nan))
            for name in FLAGS:                                   # in_pool / in_u2 / in_u3 -> $pool/$u2/$u3
                write_bin(d / f"{name[3:]}.day.bin", 0, ones)
        cls.paths = Paths(
            repo_root=root, base_dir=ext, data_root=root / "data", ext_dir=ext, ext_raw_dir=root / "raw",
            feature_dir=root / "features", pool_dir=root / "pool", outputs_dir=root / "outputs",
        )
        cls.cfg = {
            "project": {"hold_days": 5},
            "splits": {"train_start": cls.cal[0], "valid1_start": cls.cal[80], "valid2_start": cls.cal[110],
                       "test_start": cls.cal[130], "test_end": cls.cal[-1]},
            "backtest": {"account": 1e6, "topk": 2, "invest_ratio": 0.95, "deal_price_field": "open",
                         "open_cost": 0.0005, "close_cost": 0.001, "min_cost": 5.0, "trade_unit": 100,
                         "benchmark": INDEX,
                         "limit_threshold": {"buy": "($up_limit > 0) & (($open / $factor) >= $up_limit * 0.999)",
                                             "sell": "($down_limit > 0) & (($open / $factor) <= $down_limit * 1.001)"}},
        }
        from pool5d.features import build_store

        build_store(cls.paths, feature_set="f158x", start=cls.cal[0], end=cls.cal[-1], instruments=STOCKS,
                    kernels=1, keep_flag="in_u3")
        # 股票池：所有交易日的 6 只股票（回测只需要 trade_date / inst 两列）
        cls.paths.pool_dir.mkdir(parents=True, exist_ok=True)
        rows = [(day, inst) for day in cls.cal for inst in STOCKS]
        pd.DataFrame(rows, columns=["trade_date", "inst"]).to_parquet(cls.paths.pool_dir / "pool.parquet", index=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_full_pipeline(self):
        from pool5d.baselines import build_baselines, load_baselines
        from pool5d.runner import Experiment, EvalContext, run_batch

        ctx = EvalContext(self.paths, self.cfg, kernels=1)
        base = build_baselines(ctx, "V1", n_seeds=3, n_jobs=1, log=lambda _m: None)
        self.assertEqual(base["n_seeds"], 3)
        self.assertGreater(len(base["ew_report"]), 0)
        self.assertIsNotNone(load_baselines(self.paths, "V1"))
        exps = [
            Experiment(name="t_rule", round="T", score_expr="-X_RET5", topk=2),
            Experiment(name="t_linear", round="T", model={"class": "linear", "alpha": 1.0}, topk=2, valid_months=1),
        ]
        df = run_batch(exps, ctx, periods=("V1", "V2"), workers=1, n_jobs=1, log=lambda _m: None)
        self.assertEqual(len(df), 4)
        self.assertEqual(sorted(df["name"]), ["t_linear", "t_linear", "t_rule", "t_rule"])
        self.assertTrue(df["rank_ic"].abs().le(1.0).all())
        self.assertTrue(np.isfinite(df["annual_return"]).all())
        # 只给 V1 建了基准：V1 的"跑赢等权的半年度占比"在 0~1 之间，V2 没有基准时应为空值
        v1, v2 = df[df["period"] == "V1"], df[df["period"] == "V2"]
        self.assertTrue(v1["beat_ew_halfyears"].between(0, 1).all())
        self.assertTrue(v2["beat_ew_halfyears"].isna().all())
        self.assertTrue(v1["beat_ew_halfyears"].notna().all())
        ledger = pd.read_csv(self.paths.ledger_dir / "experiments.csv")
        self.assertEqual(len(ledger[ledger["name"].isin(["t_linear", "t_rule"])]), 4)
        pred = pd.read_parquet(self.paths.outputs_dir / "preds" / "t_linear__V1__seed0.parquet")
        dt = pred.index.get_level_values("datetime")
        self.assertGreaterEqual(dt.min(), pd.Timestamp(self.cal[80]))
        self.assertLessEqual(dt.max(), pd.Timestamp(self.cal[109]))
        self.assertEqual(pred.index.names, ["datetime", "instrument"])
        meta = json.loads((self.paths.outputs_dir / "baselines" / "baseline_V1.json").read_text(encoding="utf-8"))
        self.assertIn("annual_return_mean", meta)

    def test_seed_parallel_matches_serial(self):
        """并行数大于实验数时各个种子同时训练；每个种子与种子集成的结果必须与串行一致。"""
        import dataclasses

        from pool5d.runner import Experiment, EvalContext, run_batch

        ctx = EvalContext(self.paths, self.cfg, kernels=1)
        exp = Experiment(name="t_seed_serial", round="T", seeds=(0, 1, 2), topk=2, valid_months=1,
                         model={"class": "lgbm", "num_boost_round": 20, "early_stopping_rounds": 5,
                                "params": {"learning_rate": 0.1, "num_leaves": 4, "verbosity": -1}})
        serial = run_batch([exp], ctx, periods=("V2",), workers=1, n_jobs=1, log=lambda _m: None)
        par = run_batch([dataclasses.replace(exp, name="t_seed_parallel")], ctx, periods=("V2",), workers=3, n_jobs=1,
                        log=lambda _m: None)
        self.assertEqual(len(serial), 4)
        self.assertEqual(sorted(serial["seed"]), [-1, 0, 1, 2])
        merged = serial[["seed", "rank_ic", "annual_return"]].merge(
            par[["seed", "rank_ic", "annual_return"]], on="seed", suffixes=("_s", "_p"))
        self.assertEqual(len(merged), 4)
        self.assertTrue(np.allclose(merged["rank_ic_s"], merged["rank_ic_p"], atol=1e-9))
        self.assertTrue(np.allclose(merged["annual_return_s"], merged["annual_return_p"], atol=1e-9))
        # 落盘的样本外分数也要一致
        a = pd.read_parquet(self.paths.outputs_dir / "preds" / "t_seed_serial__V2__seed0.parquet")
        b = pd.read_parquet(self.paths.outputs_dir / "preds" / "t_seed_parallel__V2__seed0.parquet")
        self.assertTrue(a.index.equals(b.index))
        self.assertTrue(np.allclose(a["score"].to_numpy(), b["score"].to_numpy(), atol=1e-9))

    def test_f158_reads_columns_from_f158x_store(self):
        from pool5d.features import FLAGS, LABEL_NAME, feature_fields, read_store

        full = read_store(self.paths, self.cal[0], self.cal[-1], "f158x")
        sub = read_store(self.paths, self.cal[0], self.cal[-1], "f158")
        self.assertEqual(list(sub.columns), feature_fields("f158")[0] + [LABEL_NAME, *FLAGS])
        self.assertEqual(list(full.columns), feature_fields("f158x")[0] + [LABEL_NAME, *FLAGS])
        self.assertTrue(sub.index.equals(full.index))
        pd.testing.assert_frame_equal(sub, full[sub.columns])
        self.assertEqual(sub.index.names, ["instrument", "datetime"])

    def test_random_baseline_process_pool_matches_serial(self):
        """进程池跑随机基准：子进程各自初始化 qlib，结果必须与串行逐个种子一致。"""
        from pool5d.baselines import random_baseline
        from pool5d.runner import EvalContext

        ctx = EvalContext(self.paths, self.cfg, kernels=1)
        spec, _ex = ctx.exchange("V1")
        serial = random_baseline(ctx.pool, spec, n_seeds=3, n_jobs=1)
        par = random_baseline(ctx.pool, spec, n_seeds=3, n_jobs=2, provider_uri=str(self.paths.ext_dir))
        self.assertEqual(list(par["seed"]), [0, 1, 2])
        self.assertEqual(len(par), len(serial))
        self.assertTrue(np.allclose(par["annual_return"], serial["annual_return"]))
        self.assertTrue(np.allclose(par["max_drawdown"], serial["max_drawdown"]))
        with self.assertRaises(ValueError):
            random_baseline(ctx.pool, spec, n_seeds=3, n_jobs=2)

    def test_report_from_saved_preds(self):
        """报告模块：只用已落盘的分数与基准生成网格 / 约束 / 分年表；留出测试期必须显式允许。"""
        from pool5d.baselines import build_baselines
        from pool5d.report import check_periods, export_ledger_md, model_report
        from pool5d.runner import Experiment, EvalContext, run_batch

        ctx = EvalContext(self.paths, self.cfg, kernels=1, log=lambda _m: None)
        build_baselines(ctx, "V1", n_seeds=3, n_jobs=1, log=lambda _m: None)
        run_batch([Experiment(name="t_report", round="T", score_expr="-X_RET5", topk=2)], ctx, periods=("V1", "V2"),
                  workers=1, n_jobs=1, log=lambda _m: None)
        out = model_report(["t_report"], ["V1", "V2"], topk=2, topk_grid=(1, 2), cost_mults=(1.0, 2.0), paths=self.paths,
                           cfg=self.cfg, log=lambda _m: None)
        self.assertEqual([p.name for p in out], ["V1.md", "V2.md"])
        folder = self.paths.outputs_dir / "report" / "t_report"
        text = (folder / "V1.md").read_text(encoding="utf-8")
        for section in ("淘汰约束", "持仓数 × 成本", "对照基准", "按分数名次", "分年", "分半年度", "逐笔回合"):
            self.assertIn(section, text)
        grid = pd.read_csv(folder / "V1_grid.csv")
        self.assertEqual(len(grid), 4)
        self.assertEqual(sorted(grid["topk"].unique()), [1, 2])
        self.assertTrue((folder / "V1_equity.png").exists())
        payoff = pd.read_csv(folder / "V1_payoff.csv")
        self.assertEqual(payoff["分组"].tolist()[:6], ["池内全部", "前 1 名", "前 3 名", "前 5 名", "前 10 名", "前 20 名"])
        self.assertTrue(payoff["相对池内均值"].iloc[0] == 0.0)
        # V2 没有基准：约束里依赖基准的各条留空，不报错
        self.assertIn("该区间没有落盘基准", (folder / "V2.md").read_text(encoding="utf-8"))
        self.assertTrue((self.paths.outputs_dir / "report" / "report.md").exists())
        self.assertIn("t_report", export_ledger_md(self.paths).read_text(encoding="utf-8"))
        with self.assertRaises(SystemExit):
            check_periods(["V1", "TEST"])
        check_periods(["TEST"], include_test=True)

    def test_baseline_by_topk(self):
        """随机基准按持仓数分开存：与回测配置相同的持仓数写默认文件，其他持仓数带 _kK 后缀；
        报告的持仓数与落盘的随机基准对不上时，依赖随机分布的两条约束留空并提示。"""
        from pool5d.baselines import build_baselines, load_baselines
        from pool5d.report import baseline_table, constraint_checks
        from pool5d.runner import EvalContext

        ctx = EvalContext(self.paths, self.cfg, kernels=1, log=lambda _m: None)
        d = self.paths.outputs_dir / "baselines"
        build_baselines(ctx, "V1", n_seeds=3, n_jobs=1, log=lambda _m: None, topk=2)      # 回测配置的 topk 就是 2
        self.assertTrue((d / "baseline_V1.json").exists())
        self.assertFalse((d / "baseline_V1_k2.json").exists())
        self.assertIsNone(load_baselines(self.paths, "V1", topk=1))                        # 这一档还没算
        base = build_baselines(ctx, "V1", n_seeds=3, n_jobs=1, log=lambda _m: None, topk=1)
        self.assertEqual(base["topk"], 1)
        for name in ("baseline_V1_k1.json", "random_V1_k1.parquet", "equal_weight_V1_k1.parquet",
                     "ew_halfyear_V1_k1.parquet"):
            self.assertTrue((d / name).exists(), name)
        self.assertEqual(load_baselines(self.paths, "V1", topk=1)["topk"], 1)
        self.assertEqual(load_baselines(self.paths, "V1")["topk"], 2)
        self.assertEqual(load_baselines(self.paths, "V1", topk=2)["topk"], 2)             # 与默认相同 → 读默认文件
        # 等权股票池与持仓数无关，两份文件里的逐日净值一致
        pd.testing.assert_series_equal(load_baselines(self.paths, "V1")["ew_report"]["net"],
                                       load_baselines(self.paths, "V1", topk=1)["ew_report"]["net"])

        ic = {"rank_ic": 0.1, "pos_month_rate": 0.8}
        names = ["Rank IC 为正，且过半月份为正", "年化收益超出随机组合均值 1 个标准差", "多数半年度子区间跑赢等权股票池",
                 "成本翻倍后仍跑赢等权股票池", "最大回撤不超过随机组合中位数的 1.2 倍"]
        wrong = constraint_checks(ic, -0.01, -0.02, -0.2, 0.9, {**base, "topk": 10}, topk=1).set_index("约束")
        self.assertEqual(wrong.loc[names[0], "满足"], "是")
        self.assertEqual(wrong.loc[names[1], "满足"], "")                                   # 随机分布是 10 只的，不能比
        self.assertIn("baseline --topk 1", wrong.loc[names[1], "数值"])
        self.assertEqual(wrong.loc[names[2], "满足"], "是")
        self.assertEqual(wrong.loc[names[4], "满足"], "")
        right = constraint_checks(ic, -0.01, -0.02, -0.2, 0.9, base, topk=1).set_index("约束")
        self.assertTrue(right.loc[names[1], "满足"] in ("是", "否"))
        self.assertTrue(right.loc[names[4], "满足"] in ("是", "否"))
        table = baseline_table({**base, "topk": 10}, {"annual_return": -0.01, "max_drawdown": -0.2, "sharpe": 0.0}, topk=1)
        self.assertIn("与本报告的持仓数不同", table.set_index("组合").loc["池内随机选股", "说明"])
        for p in d.glob("*_k1.*"):
            p.unlink()                                                                      # 不影响其他用例

    def test_ledger_concurrent_processes(self):
        """台账是"读全表 → 改 → 写全表"：多个进程同时写时靠锁文件互斥，一行都不能丢，结束后不留锁文件。"""
        import dataclasses
        import subprocess

        from pool5d.runner import append_ledger

        ledger = self.paths.ledger_dir / "experiments.csv"
        before = ledger.read_bytes() if ledger.exists() else None
        n_before = len(pd.read_csv(ledger)) if ledger.exists() else 0
        append_ledger(self.paths, [{"name": "keep_me", "period": "V1", "seed": 0, "ts": "2026-01-01 00:00:00"}])
        code = (
            "import json, sys\n"
            "from pool5d.config import Paths\n"
            "from pool5d.runner import append_ledger\n"
            "from pathlib import Path\n"
            "paths = Paths(**{k: Path(v) for k, v in json.loads(sys.argv[1]).items()})\n"
            "for i in range(12):\n"
            "    append_ledger(paths, [{'name': f'proc{sys.argv[2]}_{i}', 'period': 'V1', 'seed': 0,\n"
            "                           'ts': '2026-01-01 00:00:00'}])\n"
        )
        payload = json.dumps({k: str(v) for k, v in dataclasses.asdict(self.paths).items()})
        env = {**__import__('os').environ, "PYTHONPATH": str(PROJECT_ROOT)}
        procs = [subprocess.Popen([sys.executable, "-c", code, payload, str(k)], env=env,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for k in range(4)]
        try:
            self.assertEqual([p.wait(timeout=120) for p in procs], [0, 0, 0, 0])
            df = pd.read_csv(ledger)
            self.assertEqual(len(df), n_before + 49)                        # 48 行新记录 + 1 行 keep_me
            self.assertIn("keep_me", df["name"].tolist())
            self.assertFalse((self.paths.ledger_dir / "experiments.lock").exists())
        finally:
            if before is None:
                ledger.unlink(missing_ok=True)
            else:
                ledger.write_bytes(before)

    def test_day_status_and_readiness(self):
        """当日数据就绪检查：合成数据集没有写总市值这一个闸口字段，其余五个都在，应只报 total_mv 未就绪。"""
        from pool5d.data_ext import day_status, readiness_message

        status = day_status(self.paths.ext_dir, self.cal[-1], sample=3)
        self.assertEqual(list(status), ["circ_mv", "total_mv", "turnover_rate", "is_st", "up_limit", "down_limit"])
        self.assertEqual(status["total_mv"], 0.0)
        self.assertEqual(status["up_limit"], 1.0)
        note = readiness_message(status, self.cal[-1])
        self.assertIn("total_mv", note)
        self.assertNotIn("up_limit", note)
        self.assertIsNone(readiness_message({**status, "total_mv": 1.0, "up_limit": 0.99, "down_limit": 0.99}, self.cal[-1]))
        with self.assertRaises(ValueError):
            day_status(self.paths.ext_dir, "1999-01-01")

    def test_seq_windows_match_store(self):
        """序列窗口：每个样本往前 window 天的特征，与特征仓库里同一股票的前几行逐格一致（含面板起点之前的回看）。"""
        from pool5d.features import SEQ_FEATURES, read_store

        start, w = self.cal[40], 10
        panel = Panel.load(self.paths, start, self.cal[-1], "u1", "f158x", with_seq=True)
        self.assertEqual(panel.seq_cols, list(SEQ_FEATURES))
        self.assertEqual(panel.seq_offset, 40)                 # 面板第 0 天之前还读了 40 天，开头的样本也凑得齐窗口
        X = panel.seq_matrix(np.ones(len(panel), dtype=bool), w)
        self.assertEqual(X.shape, (len(panel), w, len(SEQ_FEATURES)))
        store = read_store(self.paths, self.cal[0], self.cal[-1], "f158x", columns=list(SEQ_FEATURES))
        store = store[store["in_u3"] == 1][list(SEQ_FEATURES)]
        index = pd.MultiIndex.from_arrays([panel.inst, pd.to_datetime(panel.days[panel.day])],
                                          names=["instrument", "datetime"])
        last = pd.DataFrame(X[:, -1, :], index=index, columns=list(SEQ_FEATURES))
        pd.testing.assert_frame_equal(last.sort_index(), store.loc[index.sort_values()], check_names=False)
        # 窗口倒数第 k 格 = 同一股票在仓库里的前 k-1 行（合成行情没有停牌，窗口按交易日连续）
        prev = store.groupby(level="instrument", sort=False).shift(4)
        fifth = pd.DataFrame(X[:, -5, :], index=index, columns=list(SEQ_FEATURES))
        pd.testing.assert_frame_equal(fifth.sort_index(), prev.loc[index.sort_values()], check_names=False)
        # xy 的 seq 参数返回同样的窗口（标签未知的行会被 xy 剔除，比较时同样剔除）
        keep = ~np.isnan(panel.y)
        Xs, ys, _ = panel.xy(np.ones(len(panel), dtype=bool), "raw", seq=w)
        self.assertEqual(Xs.shape[1:], (w, len(SEQ_FEATURES)))
        self.assertEqual(len(Xs), int(keep.sum()))
        self.assertTrue(np.array_equal(Xs[-1], X[keep][-1], equal_nan=True))

    def test_seq_model_end_to_end(self):
        """GRU 走完整链路：面板带序列特征 -> 滚动训练 -> 池内分数 -> 台账。"""
        from pool5d.runner import Experiment, EvalContext, run_batch

        ctx = EvalContext(self.paths, self.cfg, kernels=1, log=lambda _m: None)
        exp = Experiment(name="t_gru", round="T", model={"class": "gru", "hidden_size": 8, "num_layers": 1,
                                                          "max_epochs": 2, "window": 10, "batch_size": 64},
                         topk=2, valid_months=1)
        df = run_batch([exp], ctx, periods=("V1",), workers=1, n_jobs=1, log=lambda _m: None)
        self.assertEqual(len(df), 1)
        self.assertTrue(np.isfinite(df["rank_ic"].iloc[0]))
        pred = pd.read_parquet(self.paths.outputs_dir / "preds" / "t_gru__V1__seed0.parquet")
        self.assertGreater(len(pred), 0)

    def test_seq_missing_days_forward_filled(self):
        """窗口里整行缺失的日子（停牌、域外）用该股最近一个有值交易日顶上；个别列为空与开头的空不动。"""
        from pool5d.dataset import fill_missing_days

        seq = np.arange(4 * 2 * 3, dtype=np.float32).reshape(4, 2, 3) + 100.0
        seq[0, 1, :] = np.nan              # 该股开头的空：没有更早的值可沿用
        seq[2, 0, :] = np.nan              # 整行缺失 -> 用第 1 天
        seq[1, 1, 1] = np.nan              # 个别列为空 -> 不动
        seq[3, 1, :] = np.nan              # 整行缺失 -> 用第 2 天（含它自己那格空值）
        out = fill_missing_days(seq.copy())
        np.testing.assert_array_equal(out[2, 0], seq[1, 0])
        np.testing.assert_array_equal(out[3, 1], seq[2, 1])
        self.assertTrue(np.isnan(out[0, 1]).all())
        self.assertTrue(np.isnan(out[1, 1, 1]))
        np.testing.assert_array_equal(out[[0, 1], 0], seq[[0, 1], 0])
        # 连着两天空 -> 都用同一个更早的交易日
        seq2 = np.ones((4, 1, 2), dtype=np.float32) * np.array([1.0, 2.0])
        seq2[1:3, 0, :] = np.nan
        np.testing.assert_array_equal(fill_missing_days(seq2)[1:3, 0], np.array([[1.0, 2.0], [1.0, 2.0]], dtype=np.float32))

    def test_seq_panel_has_no_whole_day_gaps(self):
        """真实流程里合成行情没有停牌，前向填充不应改动任何一格。"""
        panel = Panel.load(self.paths, self.cal[40], self.cal[-1], "u1", "f158x", with_seq=True)
        row_nan = np.isnan(panel.seq).all(axis=2)             # [天数, 股票数]
        first = row_nan.argmin(axis=0)                        # 每只股票第一个有值的日子
        for i in range(row_nan.shape[1]):
            self.assertFalse(row_nan[first[i]:, i].any())

    def test_retrain_and_predict(self):
        """生产链路：最终配置 -> retrain 模型包（CURRENT）-> 即时算特征打分；即时特征与特征仓库逐格一致。"""
        from pool5d.predict import build_output, live_features, read_pool_file, score_day, to_inst
        from pool5d.retrain import load_bundle, retrain
        from pool5d.runner import Experiment

        exp = Experiment(name="prod", round="P", model={"class": "lgbm", "num_boost_round": 20, "early_stopping_rounds": 5,
                                                       "params": {"learning_rate": 0.1, "num_leaves": 4}},
                         universe="u1", feature_set="f158x", seeds=(0, 1), valid_months=1, topk=2)
        as_of = self.cal[-8]
        out = retrain(self.paths, self.cfg, exp, as_of=as_of, n_jobs=1, log=lambda _m: None)
        self.assertEqual(sorted(p.name for p in out.glob("model_seed*.joblib")), ["model_seed0.joblib", "model_seed1.joblib"])
        self.assertEqual((self.paths.production_dir / "CURRENT").read_text(encoding="utf-8"), as_of)
        bundle, bdir = load_bundle(self.paths)
        self.assertEqual(Path(bdir), out)
        self.assertEqual(len(bundle["_models"]), 2)
        self.assertEqual(bundle["cols"], feature_names("f158x"))
        self.assertEqual(bundle["train_end"], self.cal[-8 - exp.embargo_days])      # 与滚动训练同一切法：信号日往前 10 个交易日
        day, Xwin, missing = live_features(STOCKS, "f158x", as_of, window=bundle["window"])
        self.assertIsNone(Xwin)
        self.assertEqual(missing, [])
        res = build_output(score_day(bundle, day, None), None, topk=bundle["topk"])
        self.assertEqual(list(res["rank"]), [1, 2, 3, 4, 5, 6])
        self.assertEqual(list(res["suggest_hold"]), [True, True, False, False, False, False])
        self.assertTrue((res["score"].diff().dropna() <= 0).all())
        self.assertEqual(res["ts_code"].iloc[0], res["inst"].iloc[0][2:] + "." + res["inst"].iloc[0][:2])
        # 即时算出的特征 == 特征仓库里同一 (股票, 日) 的特征（含池内排名特征）
        frame = load_panel_frame(self.paths, as_of, as_of, "u1", "f158x")
        cols = bundle["cols"]
        self.assertEqual(list(day.index.get_level_values("instrument")), list(frame.index.get_level_values("instrument")))
        self.assertTrue(np.allclose(day[cols].to_numpy(dtype=np.float32), frame[cols].to_numpy(dtype=np.float32), equal_nan=True))
        # 序列窗口：最后一格就是当日特征
        _, Xw, _ = live_features(STOCKS, "f158x", as_of, window=10)
        from pool5d.features import SEQ_FEATURES

        self.assertEqual(Xw.shape, (len(STOCKS), 10, len(SEQ_FEATURES)))
        self.assertTrue(np.array_equal(Xw[:, -1, :], day[list(SEQ_FEATURES)].to_numpy(dtype=np.float32), equal_nan=True))

    def test_retrain_predict_cli(self):
        """命令行入口（retrain.main / predict.main）端到端：配置文件 -> 模型包 -> 用外部清单打分并写出 csv。
        入口函数里漏掉的 import 只有从 main 走一遍才能发现（底层函数另有用例）。"""
        import argparse
        import contextlib
        import io

        import yaml

        from pool5d import predict as predict_mod
        from pool5d import retrain as retrain_mod
        from pool5d.retrain import load_bundle

        root = Path(self.tmp.name)
        cfg = {**self.cfg, "paths": {"repo_root": str(root), "base_dir": str(self.paths.base_dir),
                                    "data_root": str(self.paths.data_root), "ext_dir": str(self.paths.ext_dir),
                                    "ext_raw_dir": str(self.paths.ext_raw_dir), "feature_dir": str(self.paths.feature_dir),
                                    "pool_dir": str(self.paths.pool_dir), "outputs_dir": str(self.paths.outputs_dir)}}
        cfg_file, spec_file, pool_file = root / "base_cli.yaml", root / "production_cli.yaml", root / "pool_cli.csv"
        cfg_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        spec_file.write_text(yaml.safe_dump({"experiment": {
            "name": "prod_cli", "model": {"class": "lgbm", "num_boost_round": 20, "early_stopping_rounds": 5,
                                          "params": {"learning_rate": 0.1, "num_leaves": 4}},
            "universe": "u1", "feature_set": "f158x", "seeds": [0], "valid_months": 1, "topk": 2}}), encoding="utf-8")
        as_of = self.cal[-8]
        retrain_mod.main(argparse.Namespace(config=str(cfg_file), spec=str(spec_file), as_of=as_of, n_jobs=1))
        self.assertEqual(load_bundle(self.paths)[0]["name"], "prod_cli")
        code = STOCKS[0][2:] + "." + STOCKS[0][:2]                        # ts_code 写法，入口要能识别
        pd.DataFrame({"code": [code, *STOCKS[1:]]}).to_csv(pool_file, index=False)
        out_dir = root / "scores_cli"
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            predict_mod.main(argparse.Namespace(config=str(cfg_file), date=as_of, pool_file=str(pool_file), bundle=None,
                                                out_dir=str(out_dir), topk=None, n_jobs=1))
        res = pd.read_csv(out_dir / f"score_{as_of.replace('-', '')}.csv")
        self.assertEqual(list(res["rank"]), [1, 2, 3, 4, 5, 6])
        self.assertEqual(int(res["suggest_hold"].sum()), 2)              # topk 取模型包里的 2
        self.assertIn("prod_cli", buf.getvalue())

    def test_pool_file_codes_and_output_detail(self):
        """外部股票池清单的代码列三种写法都能识别；输出表带入池条件明细（亿元）。"""
        import tempfile

        from pool5d.predict import build_output, read_pool_file, to_inst

        self.assertEqual(to_inst("600519.SH"), "SH600519")
        self.assertEqual(to_inst("sz000001"), "SZ000001")
        self.assertEqual(to_inst("000001"), "SZ000001")
        self.assertEqual(to_inst("300750.SZ"), "SZ300750")
        self.assertEqual(to_inst("430047"), "BJ430047")
        self.assertEqual(to_inst("830799"), "BJ830799")
        with self.assertRaises(ValueError):
            to_inst("平安银行")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pool.csv"
            pd.DataFrame({"股票代码": ["600000.SH", "SH600001", "600002", "600001"], "备注": ["a", "b", "c", "d"]}).to_csv(
                path, index=False, encoding="utf-8-sig")
            self.assertEqual(read_pool_file(path), ["SH600000", "SH600001", "SH600002"])
        idx = pd.MultiIndex.from_arrays([[pd.Timestamp("2024-01-05")] * 2, ["SH600000", "SH600001"]],
                                        names=["datetime", "instrument"])
        score = pd.Series([0.7, 0.9], index=idx)
        detail = pd.DataFrame({"inst": ["SH600000", "SH600001"], "close": [10.0, 20.0], "pct_chg": [0.05, 0.04],
                               "ret5": [0.06, 0.05], "ret3": [0.04, 0.03], "amt20": [3e8, 5e8], "circ_mv": [5e10, 8e10]})
        res = build_output(score, detail, topk=1)
        self.assertEqual(list(res["ts_code"]), ["600001.SH", "600000.SH"])
        self.assertEqual(list(res["suggest_hold"]), [True, False])
        self.assertAlmostEqual(res["pool_pct"].iloc[0], 1.0)
        self.assertAlmostEqual(res["circ_mv_yi"].iloc[0], 800.0)
        self.assertAlmostEqual(res["amt20_yi"].iloc[1], 3.0)
        self.assertNotIn("circ_mv", res)
        res2 = build_output(score, None, topk=1)
        self.assertEqual(list(res2.columns), ["rank", "inst", "ts_code", "score", "pool_pct", "suggest_hold"])


if __name__ == "__main__":
    unittest.main()
