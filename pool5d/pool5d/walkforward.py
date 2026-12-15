"""滚动训练（walk-forward）：每 step_days 个交易日重训一次，产出样本外分数。

协议（已与需求方确认）：
  - 每段 [pred_start, pred_end] 用一个模型打分；训练样本的日期 <= train_end；
  - train_end = pred_start 往前数 embargo_days 个交易日（> 标签的 6 日前瞻，训练标签在预测段开始前已全部实现）；
  - 训练窗口从 train_start 起扩张（rolling_years 给定时改为滚动窗口）；
  - 最后 valid_months 个月作为早停集（不参与拟合），更早的样本用于拟合。
IC 与回测一律只用股票池内的样本。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd

from .dataset import Panel, TradingCalendar
from .models import BaseModel, make_model, model_window

Log = Callable[[str], None]


@dataclass(frozen=True)
class Segment:
    index: int
    pred_start: str
    pred_end: str
    train_end: str      # 训练样本的最后一个日期（含）
    fit_end: str        # 拟合段最后一个日期（含）；(fit_end, train_end] 是早停集


def walk_forward_segments(cal: TradingCalendar, start: str, end: str, step_days: int = 63, embargo_days: int = 10,
                          valid_months: int = 12) -> list[Segment]:
    """把 [start, end] 切成逐段的预测区间。"""
    i0, i1 = cal.idx(start), cal.idx(end)
    if i0 < 0 or i1 < i0:
        raise ValueError(f"区间 [{start}, {end}] 不在交易日历内")
    out = []
    a, k = i0, 0
    while a <= i1:
        b = min(a + step_days - 1, i1)
        train_end_i = max(a - embargo_days, 0)
        train_end = cal.date(train_end_i)
        anchor = (pd.Timestamp(train_end) - pd.DateOffset(months=valid_months)).strftime("%Y-%m-%d")
        fit_end_i = min(cal.idx(anchor), train_end_i - 1)
        out.append(Segment(k, cal.date(a), cal.date(b), train_end, cal.date(max(fit_end_i, 0))))
        a, k = b + 1, k + 1
    return out


def final_segment(cal: TradingCalendar, as_of: str, embargo_days: int = 10, valid_months: int = 12) -> Segment:
    """生产重训用的那一段：as_of 是信号日（收盘后重训），当天就可以用它给 as_of 打分，下一个交易日开盘成交。

    切法与 walk_forward_segments 的每一段完全一致：train_end = 信号日往前数 embargo_days 个交易日。
    """
    i = cal.idx(as_of)
    if i < 0:
        raise ValueError(f"{as_of} 早于交易日历起点 {cal.days[0]}")
    train_end_i = max(i - embargo_days, 0)
    train_end = cal.date(train_end_i)
    anchor = (pd.Timestamp(train_end) - pd.DateOffset(months=valid_months)).strftime("%Y-%m-%d")
    fit_end_i = min(cal.idx(anchor), train_end_i - 1)
    return Segment(0, cal.date(i), cal.date(i), train_end, cal.date(max(fit_end_i, 0)))


@dataclass
class WalkForwardResult:
    scores: pd.Series                 # (datetime, instrument) -> 分数，仅股票池样本
    labels: pd.Series                 # 对应的 5 日收益标签
    segments: pd.DataFrame            # 每段的日期范围、样本数、最佳迭代数、耗时
    feature_importance: Optional[pd.Series] = None   # 最后一段模型的特征重要性（keep_model=True 时有）
    model: Optional[BaseModel] = None
    fit_seconds: float = 0.0


def run_walk_forward(panel: Panel, segments: list[Segment], model_spec: dict, *, train_start: str = "2012-01-01",
                     target: str = "rank", day_step: int = 1, min_cross: int = 1, sample_weight: Optional[str] = None,
                     rolling_years: Optional[int] = None, seed: int = 0, n_jobs: int = 4, pool_only: bool = True,
                     keep_model: bool = False, log: Optional[Log] = None) -> WalkForwardResult:
    """对一个配置跑完所有段，返回拼接后的样本外分数。"""
    rows, scores, labels = [], [], []
    total = 0.0
    model = None
    window = model_window(model_spec)      # 序列模型取 [样本, 窗口, 特征] 的输入，其余模型取二维特征矩阵
    for seg in segments:
        t0 = time.time()
        start = train_start
        if rolling_years:
            start = max(start, (pd.Timestamp(seg.train_end) - pd.DateOffset(years=rolling_years)).strftime("%Y-%m-%d"))
        fit_mask = panel.day_mask(start, seg.fit_end)
        valid_mask = panel.day_mask(seg.fit_end, seg.train_end, start_exclusive=True)
        pred_mask = panel.day_mask(seg.pred_start, seg.pred_end)
        if pool_only:
            pred_mask = pred_mask & panel.in_pool
        X, y, w = panel.xy(fit_mask, target, day_step, min_cross, sample_weight, seq=window)
        Xv, yv, _ = panel.xy(valid_mask, target, day_step, min_cross, seq=window)
        if len(y) == 0 or len(yv) == 0:
            raise RuntimeError(f"段 {seg.index} 的拟合集 {len(y)} 行 / 早停集 {len(yv)} 行为空，"
                               f"请确认特征仓库覆盖 {start} ~ {seg.train_end}")
        # 标签的变换方式（rank / raw / sign）由实验配置决定，模型按它选损失函数
        model = make_model({**model_spec, "target": target}, seed=seed, n_jobs=n_jobs)
        model.fit(X, y, Xv, yv, w)
        fit_s = time.time() - t0
        total += fit_s
        t1 = time.time()
        pred = model.predict(panel.seq_matrix(pred_mask, window) if window else panel.X[pred_mask])
        scores.append(panel.series(pred_mask, pred, "score"))
        labels.append(panel.labels(pred_mask))
        rows.append({
            "segment": seg.index, "pred_start": seg.pred_start, "pred_end": seg.pred_end,
            "train_start": start, "fit_end": seg.fit_end, "train_end": seg.train_end,
            "n_fit": int(len(y)), "n_valid": int(len(yv)), "n_pred": int(pred_mask.sum()),
            "best_iter": model.info.get("best_iter"), "valid_loss": model.info.get("valid_loss"),
            "fit_seconds": round(fit_s, 1), "pred_seconds": round(time.time() - t1, 1),
        })
        if log:
            log(f"    段 {seg.index}: 预测 {seg.pred_start}~{seg.pred_end}，拟合 {len(y):,} 行（{start}~{seg.fit_end}），"
                f"早停 {len(yv):,} 行，迭代 {model.info.get('best_iter')}，{fit_s:.0f}s")
    s = pd.concat(scores) if scores else pd.Series(dtype=float)
    lab = pd.concat(labels) if labels else pd.Series(dtype=float)
    s, lab = s.sort_index(), lab.sort_index()
    imp = None
    if keep_model and model is not None and model.feature_importance() is not None:
        imp = pd.Series(model.feature_importance(), index=panel.cols, name="importance").sort_values(ascending=False)
    return WalkForwardResult(scores=s, labels=lab, segments=pd.DataFrame(rows), feature_importance=imp,
                             model=model if keep_model else None, fit_seconds=total)


def scores_frame(result: WalkForwardResult) -> pd.DataFrame:
    """分数与标签合并成一张表（落盘用）。"""
    return pd.concat([result.scores.rename("score"), result.labels.rename("label")], axis=1)
