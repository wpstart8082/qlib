"""评分引擎：快照里取子集 → 截面排名特征 → 模型打分 → 排名表。

与命令行 predict 走的是同一组函数（features.add_context、predict.score_day、predict.build_output），
区别只在特征从哪来：命令行每次用 qlib 即时算，服务读流水线预算好的全市场快照。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from time import perf_counter
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from pool5d.data_ext import inst_to_ts
from pool5d.predict import DETAIL_COLS, build_output, score_day, to_inst

DOMAINS = ("u1", "u2", "u3")
# 快照里给明细列用的来源：输出列名 -> 快照列名
SNAPSHOT_DETAIL = {"close": "close", "pct_chg": "pct_chg", "ret5": "X_RET5", "ret3": "ret3", "amt20": "amt20",
                   "circ_mv": "circ_mv"}


class ScoreError(RuntimeError):
    """评分过程中可预期的失败，带一个稳定的错误码。"""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class ScoreResult:
    out: pd.DataFrame                       # build_output 的排名表
    day: str
    skipped: list[dict] = field(default_factory=list)
    domain_pct: dict[str, float] = field(default_factory=dict)
    u2_size: int = 0
    pool_size: int = 0
    n_context: int = 0                      # 参与截面排名的股票数（训练域 ∪ 清单 里当日有行情的）
    score_ms: float = 0.0


def resolve_instruments(codes: Optional[Sequence[str]], max_n: int) -> list[str]:
    """清单去重并统一成 inst（接受 600519.SH / SH600519 / 600519）。None 表示"当日股票池"，原样返回 None。"""
    if codes is None:
        return None
    if len(codes) > max_n:
        raise ScoreError("too_many_instruments", f"一次最多评分 {max_n} 只股票，收到 {len(codes)} 只")
    if not codes:
        # 显式的空清单不等于"省略"（省略才是股票池全体）；不拦的话会落到 no_scorable，提示"当日都没有行情"
        raise ScoreError("invalid_request", "instruments 不能是空列表；要给当日股票池全体打分请省略这个字段")
    out: list[str] = []
    try:
        for c in codes:
            inst = to_inst(c)
            if inst not in out:
                out.append(inst)
    except ValueError as e:
        raise ScoreError("bad_instrument", str(e)) from e
    return out


def _with_datetime(df: pd.DataFrame, day: str) -> pd.DataFrame:
    """给单日特征表加上 datetime 这一层索引，add_context 按 datetime 分组排名。"""
    idx = pd.MultiIndex.from_arrays(
        [np.full(len(df), pd.Timestamp(day), dtype="datetime64[ns]"), df.index.to_numpy()],
        names=["datetime", "instrument"])
    out = df.copy()
    out.index = idx
    return out


def _detail(snap: pd.DataFrame, insts: Sequence[str], pool_rows: pd.DataFrame) -> pd.DataFrame:
    """明细列。股票池成员优先用建池时落盘的数值（与命令行自动建池完全一致：窗口按"有成交的交易日"数，
    停牌日跳过），其余取快照里的列（按日历算，含义相同但停牌后会不同）。"""
    present = [i for i in insts if i in snap.index]
    d = pd.DataFrame({"inst": present})
    if len(pool_rows):
        pr = pool_rows.copy()
        pr["inst"] = pr["inst"].astype(str)
        pr = pr[pr["inst"].isin(set(present))]
        d = d.merge(pr[["inst", *[c for c in DETAIL_COLS if c in pr.columns]]].drop_duplicates("inst"), on="inst", how="left")
    sub = snap.loc[present] if present else snap
    for name, src in SNAPSHOT_DETAIL.items():
        values = sub[src].to_numpy(dtype=np.float64) if len(sub) and src in sub.columns else np.full(len(d), np.nan)
        d[name] = pd.Series(values, index=d.index).where(d[name].isna(), d[name]) if name in d.columns else values
    return d[["inst", *DETAIL_COLS]]


def pool_rows(pool_dir: Path, day: str) -> pd.DataFrame:
    """建池时落盘的某日股票池明细（pipeline/poolbuild 写的 pool.parquet）。"""
    f = pool_dir / "pool.parquet"
    if not f.exists():
        return pd.DataFrame()
    try:
        return pd.read_parquet(f, filters=[("trade_date", "==", day)])
    except Exception:  # noqa: BLE001 - 文件正在被流水线改写等情况，退回快照里的明细列
        return pd.DataFrame()


def score(bundle: dict, snap: pd.DataFrame, meta: dict, insts: Optional[list[str]], topk: int, day: str,
          pool_detail: pd.DataFrame, domain_pct: bool = True) -> ScoreResult:
    """给 insts 打分。insts 为 None 时打当日股票池全体。

    排名特征的候选集与命令行一致：模型训练域是 u2 / u3 时在"当日训练域 ∪ 清单"内排名，否则就在清单内。
    """
    universe = bundle["experiment"].get("universe", "u1")
    if universe not in DOMAINS:
        raise ScoreError("unsupported_universe", f"模型包的训练域 {universe!r} 不受支持（只能是 u1 / u2 / u3）")
    pool = list(meta.get("pool") or [])
    if insts is None:
        insts = pool
    insts = list(dict.fromkeys(insts))
    context = [i for i in meta.get(universe, []) if i in snap.index] if universe != "u1" else None
    compute = sorted((set(context) if context is not None else set()) | set(insts))

    base_cols = [c for c in bundle["cols"] if not c.startswith("P_RANK_")]
    lacking = [c for c in base_cols if c not in snap.columns]
    if lacking:
        raise ScoreError("feature_mismatch", f"快照缺少模型需要的特征：{lacking[:5]}")

    t0 = perf_counter()
    from pool5d.features import add_context       # 模块级不导入 qlib，这里拿到的是纯 pandas 实现

    day_df = _with_datetime(snap.loc[snap.index.isin(compute)], day)
    day_df = add_context(day_df)
    have = set(day_df.index.get_level_values("instrument"))
    skipped = [{"instrument": inst_to_ts(i), "inst": i, "reason": "no_quote"} for i in insts if i not in have]

    pct: dict[str, float] = {}
    if domain_pct and len(day_df):
        full = score_day(bundle, day_df, None)
        pct = {i: float(v) for i, v in zip(full.index.get_level_values("instrument"), full.to_numpy(dtype=float))}

    if context is None:
        sub = day_df
    else:
        sub = day_df[day_df.index.get_level_values("instrument").isin(insts)]
    if sub.empty:
        raise ScoreError("no_scorable", "清单里的股票当日都没有行情，无法打分")
    detail = _detail(snap, [i for i in insts if i in have], pool_detail)
    out = build_output(score_day(bundle, sub, None), detail if len(detail) else None, topk)
    in_pool, in_u2 = set(pool), set(meta.get("u2") or [])
    out["in_pool"] = out["inst"].isin(in_pool)
    out["in_u2"] = out["inst"].isin(in_u2)
    return ScoreResult(out=out, day=day, skipped=skipped, domain_pct=pct, u2_size=len(meta.get("u2") or []),
                       pool_size=len(pool), n_context=int(len(day_df)), score_ms=(perf_counter() - t0) * 1000)


def expected_date(trading_days: Sequence[str], now: datetime, expected_time: str) -> str | None:
    """期望就绪日：今天是交易日且已过 data_expected_time 就是今天，否则是上一个交易日。

    没有交易日历时退回"工作日"的近似判断（数据卷还没初始化时用）。
    """
    hh, mm = (int(x) for x in expected_time.split(":"))
    reached = (now.hour, now.minute) >= (hh, mm)
    today = now.date().isoformat()
    days = sorted(set(trading_days))
    if not days:
        d = now.date()
        if not reached:
            d -= timedelta(days=1)
        while d.weekday() >= 5:
            d -= timedelta(days=1)
        return d.isoformat()
    if today in days and reached:
        return today
    prev = [d for d in days if d < today]
    return prev[-1] if prev else days[0]
