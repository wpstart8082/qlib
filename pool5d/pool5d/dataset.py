"""训练数据：交易日历、特征仓库取样（Panel）、训练窗口切分、标签处理、IC 评估。

训练域（与 pool.py 写出的三个字段一一对应）：
  u1 仅股票池      in_pool == 1
  u2 放宽池        in_u2 == 1
  u3 全市场        in_u3 == 1（非 ST、流通市值 > 30 亿、上市满 N 日）
无论用哪个训练域，IC 与回测都只在 in_pool == 1 的样本上评估。

Panel 把某个训练域的特征整块读进内存（float32 矩阵），滚动训练的每个窗口只做行切片，
这样一轮实验（十几次重训）只读一次特征仓库。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .config import Paths
from .features import FLAGS, LABEL_NAME, add_context, context_names, feature_names, read_store

UNIVERSES = {"u1": "in_pool", "u2": "in_u2", "u3": "in_u3"}
TARGETS = ("rank", "rz", "raw", "sign")
UP_PREFIX = "up"      # 二分类目标 upN：5 日收益超过 N% 记 1（面向"涨得多的"，sign 面向"不跌的"）
RANK_SCALE = 3.4641016151377544  # 2 * sqrt(3)：均匀分布的秩映射成均值为 0、标准差为 1


def up_threshold(target: str) -> float:
    """'up3' -> 0.03。"""
    return float(str(target)[len(UP_PREFIX):]) / 100.0


def check_target(target: str) -> str:
    """校验目标名：rank / rz / raw / sign / upN（N 是百分数，0 < N < 100）。"""
    if target in TARGETS:
        return target
    if isinstance(target, str) and target.startswith(UP_PREFIX) and len(target) > len(UP_PREFIX):
        try:
            ok = 0.0 < up_threshold(target) < 1.0
        except ValueError:
            ok = False
        if ok:
            return target
    raise ValueError(f"target 必须是 {TARGETS} 之一或 upN（如 up3），收到 {target!r}")


def is_binary_target(target: str) -> bool:
    """sign 与 upN 是二分类目标，模型按它选损失函数。"""
    return target == "sign" or str(target).startswith(UP_PREFIX)



# ---------------------------------------------------------------- 交易日历


class TradingCalendar:
    """按交易日做下标运算：idx(d) 是 <= d 的最后一个交易日，shift(d, n) 是 d 之后第 n 个交易日。"""

    def __init__(self, days: Sequence[str]):
        self.days = [str(d) for d in days]
        self._ts = pd.to_datetime(self.days)
        self._idx = {d: i for i, d in enumerate(self.days)}

    @classmethod
    def load(cls, ext_dir) -> "TradingCalendar":
        from .data_ext import read_calendar

        return cls(read_calendar(ext_dir))

    def __len__(self) -> int:
        return len(self.days)

    def idx(self, date: str) -> int:
        """日期所在的交易日下标；非交易日取之前最近的一个交易日，早于日历起点返回 -1。"""
        date = str(date)
        if date in self._idx:
            return self._idx[date]
        return int(np.searchsorted(self._ts, pd.Timestamp(date), side="right")) - 1

    def date(self, i: int) -> str:
        return self.days[int(i)]

    def shift(self, date: str, n: int) -> str:
        """date（非交易日先取之前最近的交易日）之后第 n 个交易日，n 可为负；越界时截断到日历两端。"""
        i = min(max(self.idx(date) + n, 0), len(self.days) - 1)
        return self.days[i]

    def last(self) -> str:
        return self.days[-1]


# ---------------------------------------------------------------- 取样


def load_panel_frame(paths: Paths, start: str, end: str, universe: str = "u3", feature_set: str = "f158x",
                     with_context: bool = True, columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """读取 [start, end] 内属于训练域的样本，index = (datetime, instrument)，并按日期排序。

    池内排名特征按"当日训练域样本"计算（u1 即股票池内排名，与每日推理一致）。
    columns 给定时只读这些特征列（此时算不了排名特征，with_context 必须为 False）。
    """
    if universe not in UNIVERSES:
        raise ValueError(f"universe 必须是 {tuple(UNIVERSES)} 之一，收到 {universe!r}")
    if columns is not None and with_context:
        raise ValueError("只读部分列时无法计算池内排名特征，请传 with_context=False")
    df = read_store(paths, start, end, feature_set, columns=columns)
    df = df[df[UNIVERSES[universe]] == 1]
    df = df.swaplevel().sort_index()   # (datetime, instrument)
    df.index.names = ["datetime", "instrument"]
    if with_context and context_names(feature_set):
        df = add_context(df)
    return df


def fill_missing_days(seq: np.ndarray) -> np.ndarray:
    """[天数, 股票数, 特征数]：整行缺失的日子用该股最近一个有值交易日的整行顶上（原地修改并返回）。

    股票池按"有成交的交易日"判定，刚复牌的股票能入池，所以窗口里会有停牌日；仓库只留 u3 域的行，
    域外的日子也是空的。零填会让停牌日看起来像 20 个特征都恰好等于截面均值，沿用最近一个交易日的值更合理。
    个别列为空的日子（复牌后 60 日内 ROC60 之类的表达式取不到值）不动，交给模型自己的缺失值处理。
    """
    has = ~np.isnan(seq).all(axis=2)                     # [天数, 股票数] 当日是否有值
    src = pd.DataFrame(np.where(has, np.arange(seq.shape[0])[:, None], np.nan)).ffill().to_numpy()
    fill = ~has & ~np.isnan(src)
    if fill.any():
        d_i, i_i = np.nonzero(fill)
        seq[d_i, i_i] = seq[src[d_i, i_i].astype(np.int64), i_i]
    return seq


@dataclass
class Panel:
    """某个训练域的特征矩阵：行按 (日期, 股票) 升序。

    seq / seq_cols / inst_idx 给序列模型（ALSTM、GRU）用：seq 是 [天数, 股票数, 序列特征数] 的稠密矩阵，
    覆盖 u3 域（股票池、放宽池都是它的子集）有样本的日子；整行缺失的日子（停牌、不在 u3 域）已用该股最近一个有值
    交易日顶上，更早的仍是 NaN；seq_matrix 按行取出每个样本往前 window 天的窗口。
    """

    cols: list[str]
    X: np.ndarray            # [n, f] float32
    y: np.ndarray            # [n] float32，原始 5 日收益标签（NaN = 尚未实现）
    day: np.ndarray          # [n] 交易日序号，对应 days
    days: np.ndarray         # 升序交易日 'YYYY-MM-DD'
    inst: np.ndarray         # [n] 股票代码
    in_pool: np.ndarray      # [n] 是否在当日股票池内
    inst_idx: Optional[np.ndarray] = None      # [n] 该行股票在 seq 第 2 维里的下标
    seq: Optional[np.ndarray] = None           # [天数, 股票数, len(seq_cols)]
    seq_cols: list = field(default_factory=list)
    seq_offset: int = 0                         # 面板第 0 天在 seq 里的下标

    @classmethod
    def from_frame(cls, df: pd.DataFrame, cols: Sequence[str]) -> "Panel":
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise KeyError(f"特征仓库缺少列：{missing[:5]}")
        dt = df.index.get_level_values("datetime")
        days, day = np.unique(dt.to_numpy().astype("datetime64[D]"), return_inverse=True)
        day = day.astype(np.int32)
        if not np.all(np.diff(day) >= 0):
            raise ValueError("样本必须按日期升序排列")
        return cls(
            cols=list(cols),
            X=df[list(cols)].to_numpy(dtype=np.float32),
            y=df[LABEL_NAME].to_numpy(dtype=np.float32),
            day=day,
            days=days.astype(str),
            inst=df.index.get_level_values("instrument").to_numpy(),
            in_pool=(df["in_pool"] == 1).to_numpy(),
        )

    @classmethod
    def load(cls, paths: Paths, start: str, end: str, universe: str = "u3", feature_set: str = "f158x",
             with_seq: bool = False) -> "Panel":
        df = load_panel_frame(paths, start, end, universe, feature_set)
        panel = cls.from_frame(df, feature_names(feature_set))
        if with_seq:
            panel.attach_seq(paths, start, end)
        return panel

    def __len__(self) -> int:
        return len(self.day)

    def attach_seq(self, paths: Paths, start: str, end: str, lookback_days: int = 400) -> None:
        """给面板加上序列模型用的窗口特征。多读 lookback_days 天之前的数据，面板开头的样本才凑得齐一个窗口。"""
        from .features import SEQ_FEATURES

        seq_start = (pd.Timestamp(start) - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
        df = read_store(paths, seq_start, end, "f158x", columns=list(SEQ_FEATURES))
        df = df[(df["in_u3"] == 1).to_numpy()]
        inst_list = np.unique(self.inst)
        dt = df.index.get_level_values("datetime").to_numpy().astype("datetime64[D]")
        codes = df.index.get_level_values("instrument").to_numpy()
        dates = np.unique(dt)
        day_i = np.searchsorted(dates, dt)
        inst_i = np.minimum(np.searchsorted(inst_list, codes), len(inst_list) - 1)
        keep = inst_list[inst_i] == codes               # 不在本面板股票表里的行（不会有样本）丢掉
        seq = np.full((len(dates), len(inst_list), len(SEQ_FEATURES)), np.nan, dtype=np.float32)
        seq[day_i[keep], inst_i[keep]] = df[list(SEQ_FEATURES)].to_numpy(dtype=np.float32)[keep]
        panel_dates = self.days.astype("datetime64[D]")
        pos = np.searchsorted(dates, panel_dates)
        if not (np.all(pos < len(dates)) and np.all(dates[np.minimum(pos, len(dates) - 1)] == panel_dates)):
            raise ValueError("序列特征的交易日与特征面板对不上，请检查特征仓库是否完整")
        self.seq, self.seq_cols = fill_missing_days(seq), list(SEQ_FEATURES)
        self.seq_offset = int(pos[0])                   # 面板第 0 天在 seq 第 1 维里的下标
        self.inst_idx = np.searchsorted(inst_list, self.inst)

    def seq_matrix(self, mask: np.ndarray, window: int) -> np.ndarray:
        """[m, window, len(seq_cols)]：掩码选中的每个样本，取该股票当日及之前 window-1 个交易日的窗口特征。"""
        if self.seq is None:
            raise RuntimeError("面板没有序列特征，请用 Panel.load(..., with_seq=True) 加载")
        m = int(mask.sum())
        s = self.day[mask].astype(np.int64) + self.seq_offset      # 当日在 seq 里的下标
        lo = s - (window - 1)                                       # 窗口第一天在 seq 里的下标
        ii = self.inst_idx[mask]
        out = np.full((m, window, len(self.seq_cols)), np.nan, dtype=np.float32)
        ok = lo >= 0
        if ok.any():
            view = np.lib.stride_tricks.sliding_window_view(self.seq, window, axis=0)   # [天数-w+1, 股票数, 特征数, w]
            out[ok] = view[lo[ok], ii[ok]].transpose(0, 2, 1)
        for k in np.flatnonzero(~ok):          # seq 开头不足一个窗口：已有的几天放在最后，前面补空
            if s[k] >= 0:
                out[k, window - int(s[k]) - 1:] = self.seq[0 : s[k] + 1, ii[k]]
        return out

    def day_mask(self, start: Optional[str] = None, end: Optional[str] = None, start_exclusive: bool = False) -> np.ndarray:
        """[start, end] 内各交易日的行掩码（start_exclusive=True 时不含起点）。"""
        lo = 0 if start is None else np.searchsorted(self.days, str(start)[:10], side="right" if start_exclusive else "left")
        hi = len(self.days) if end is None else np.searchsorted(self.days, str(end)[:10], side="right")
        return (self.day >= lo) & (self.day < hi)

    # ---- 取训练数组
    def xy(self, mask: np.ndarray, target: str = "rank", day_step: int = 1, min_cross: int = 1,
           sample_weight: Optional[str] = None, seq: Optional[int] = None) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """把掩码选中的样本整理成 (X, y, w)。只用标签已实现的行。

        target:         rank  秩分位标签（回归，默认）
                        rz    稳健 z 分数标签：(收益 - 当日中位数) / (1.4826 × 当日 MAD)，截断到 ±3（回归）。
                              与秩分位的区别是两端样本之间的标签差距更大，平方损失更在意头部 / 尾部的排序
                        raw   原始 5 日收益（回归）
                        sign  标签是否大于当日截面中位数（二分类 0/1）
                        upN   5 日收益是否超过 N%，如 up3（二分类 0/1）
        day_step:       每隔几个交易日取一天（搜索阶段给大训练域提速）
        min_cross:      剔除当日样本数不足的交易日
        sample_weight:  "recent" 时越近的样本权重越大（最旧 1，最新 2）
                        "top"    时标签在当日截面越靠前权重越大（按分位 1 → 3），让平方损失更在意头部的排序
        seq:            >0 时 X 是 [样本数, seq, 序列特征数] 的窗口（序列模型），否则是二维特征矩阵
        """
        target = check_target(target)
        m = mask & ~np.isnan(self.y)
        if day_step > 1:
            m &= (self.day % day_step) == 0
        if min_cross > 1:
            m &= _day_count(self.day, len(self.days))[self.day] >= min_cross
        d, y = self.day[m], self.y[m]
        if target == "rank":
            yy = cs_rank_norm(y, d)
        elif target == "rz":
            yy = cs_robust_z(y, d)
        elif target == "raw":
            yy = y
        elif target == "sign":
            yy = (y > _day_median(y, d)).astype(np.float32)
        else:
            yy = (y > np.float32(up_threshold(target))).astype(np.float32)
        w = None
        if sample_weight == "recent":
            # 最旧的样本权重 1，最新的样本权重 2，中间线性
            t = self.days[d].astype("datetime64[D]").astype(np.float64)
            lo, span = t.min(), float(t.max() - t.min())
            w = (1.0 + (t - lo) / span) if span > 0 else np.ones(len(t))
        elif sample_weight == "top":
            # 只看训练标签，不涉及未来信息；早停集不加权，早停口径与评估口径一致
            w = 1.0 + 2.0 * _day_pct(y, d) ** 2
        elif sample_weight is not None:
            raise ValueError(f"未知的样本加权方式 {sample_weight!r}，可选 recent / top")
        X = self.seq_matrix(m, seq) if seq else self.X[m]
        return X, yy, w

    # ---- 取分数/标签（Series 形式，供 IC 评估与回测）
    def series(self, mask: np.ndarray, values: np.ndarray, name: str) -> pd.Series:
        idx = pd.MultiIndex.from_arrays([pd.to_datetime(self.days[self.day[mask]]), self.inst[mask]],
                                        names=["datetime", "instrument"])
        return pd.Series(np.asarray(values, dtype=float), index=idx, name=name)

    def labels(self, mask: Optional[np.ndarray] = None) -> pd.Series:
        m = self.in_pool if mask is None else (mask & self.in_pool)
        return self.series(m, self.y[m], LABEL_NAME)


def _day_count(day: np.ndarray, n_days: int) -> np.ndarray:
    return np.bincount(day, minlength=n_days).astype(np.int64)


def _day_median(y: np.ndarray, day: np.ndarray) -> np.ndarray:
    """每个交易日截面的中位数（按行广播回去）。"""
    df = pd.DataFrame({"y": y, "d": day})
    return df.groupby("d")["y"].transform("median").to_numpy(dtype=np.float32)


def _day_pct(y: np.ndarray, day: np.ndarray) -> np.ndarray:
    """标签在各自交易日截面内的分位（0~1，按行广播回去）。"""
    df = pd.DataFrame({"y": y, "d": day})
    return df.groupby("d")["y"].rank(pct=True).to_numpy(dtype=np.float64)


def cs_rank_norm(y: np.ndarray, day: np.ndarray) -> np.ndarray:
    """按交易日截面把标签换成中心化的秩分位：(秩分位 - 当日均值) * 2√3。

    与 qlib 的 CSRankNorm 基本一致，但多做一步精确中心化：pandas 的 rank(pct=True) 均值是 (n+1)/2n，
    股票池人数每天不同时，不中心化会让标签的日均值随池规模漂移。
    """
    s = pd.Series(y)
    r = s.groupby(day, sort=False).rank(pct=True)
    return ((r - r.groupby(day, sort=False).transform("mean")) * RANK_SCALE).to_numpy(dtype=np.float32)


def cs_robust_z(y: np.ndarray, day: np.ndarray, clip: float = 3.0) -> np.ndarray:
    """按交易日截面做稳健标准化：(y - 当日中位数) / (1.4826 × 当日平均绝对偏差)，截断到 ±clip。

    与 qlib 的 RobustZScoreNorm 一致（1.4826 × MAD 是正态分布下的标准差估计）。当日 MAD 为 0（收益几乎相同）时分母取 1。
    """
    s = pd.Series(y)
    g = s.groupby(day, sort=False)
    med = g.transform("median")
    mad = (s - med).abs().groupby(day, sort=False).transform("median") * 1.4826
    z = (s - med) / mad.where(mad > 1e-8, 1.0)
    return z.clip(-clip, clip).to_numpy(dtype=np.float32)


# ---------------------------------------------------------------- IC 评估


def daily_rank_ic(scores: pd.Series, labels: pd.Series) -> pd.Series:
    """逐日 Spearman 秩相关。scores/labels 都以 (datetime, instrument) 为 index。"""
    df = pd.concat([scores.rename("score"), labels.rename("label")], axis=1, join="inner").dropna()
    if df.empty:
        return pd.Series(dtype=float)
    dt = df.index.get_level_values("datetime")

    def _corr(g):
        return g["score"].corr(g["label"], method="spearman") if len(g) >= 3 and g["score"].nunique() > 1 else np.nan

    return df.groupby(dt, sort=True).apply(_corr, include_groups=False).astype(float)


def newey_west_t(x: np.ndarray, lags: int) -> float:
    """均值的 t 值（Newey-West，lags 取标签重叠天数，修正 5 日标签带来的自相关）。"""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 3:
        return float("nan")
    z = x - x.mean()
    var = float(z @ z / n)
    for k in range(1, min(lags, n - 1) + 1):
        var += 2.0 * (1.0 - k / (lags + 1.0)) * float(z[k:] @ z[:-k] / n)
    se = float(np.sqrt(max(var, 0.0) / n))
    return float(x.mean() / se) if se > 0 else float("nan")


def ic_summary(ic: pd.Series, hold_days: int = 5) -> dict:
    """IC 汇总：均值、ICIR、为正的交易日/月份占比、Newey-West t 值（滞后取标签重叠天数）。"""
    if ic.empty:
        return {"rank_ic": float("nan"), "icir": float("nan"), "pos_day_rate": float("nan"),
                "pos_month_rate": float("nan"), "t_stat": float("nan"), "n_days": 0}
    x = ic.dropna()
    std = float(x.std(ddof=1))
    monthly = x.groupby(x.index.to_period("M")).mean()
    return {
        "rank_ic": float(x.mean()),
        "icir": float(x.mean() / std) if std > 0 else float("nan"),
        "pos_day_rate": float((x > 0).mean()),
        "pos_month_rate": float((monthly > 0).mean()),
        "t_stat": newey_west_t(x.to_numpy(), hold_days),
        "n_days": int(len(x)),
    }
