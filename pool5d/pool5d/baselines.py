"""基准：等权股票池（解析计算）与池内随机选股（多个随机种子，走与模型完全相同的回测路径）。

等权股票池代表"池子本身的表现"（没有任何选股能力时，等额买入全部入池股票的收益）；
随机选股代表"同样只挑 topk 只、但随机挑"的收益分布 —— 10 只持仓的回测噪声很大，
模型的年化收益必须显著高于这个分布才有意义（淘汰约束之一）。
沪深300 作为市场参照，其指标取自引擎回测报表的 bench 列。

基准按评估区间各算一次并落盘（outputs/baselines/），后续实验直接读取。
随机选股的收益分布与持仓数有关（持仓越少越集中），所以持仓数不是默认值时要另算一份，
文件名带 `_k<持仓数>` 后缀（见 baseline_stem）；等权股票池与持仓数无关，随同一份文件重复落盘。
"""

from __future__ import annotations

import dataclasses
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Optional, Sequence

import pandas as pd

from .backtest import (
    BacktestSpec,
    build_exchange,
    halfyear_stats,
    perf_stats,
    pool_codes,
    pool_map,
    random_scores,
    run_scores,
)
from .config import Paths
from .strategy import PoolMap

Log = Callable[[str], None]
_W: dict = {}


def equal_weight_report(pool: pd.DataFrame, spec: BacktestSpec, calendar: Sequence) -> pd.DataFrame:
    """等权股票池的日频报表（解析计算）。calendar 传完整交易日序列。"""
    from .backtest import equal_weight_analytic, load_prices

    prices = load_prices(pool_codes(pool, spec.start, spec.end), spec.start, spec.end)
    return equal_weight_analytic(prices, pool_map(pool), spec, calendar=calendar)


def random_baseline(pool: pd.DataFrame, spec: BacktestSpec, n_seeds: int = 100, n_jobs: int = 1, seed0: int = 0,
                    provider_uri: Optional[str] = None) -> pd.DataFrame:
    """池内随机选股基准：n_seeds 个种子各跑一次完整回测，返回每个种子的绩效指标。

    n_jobs > 1 时用进程池（回测是纯 Python，线程并行没有收益）：子进程里没有初始化过的 qlib，
    必须显式传 provider_uri（数据目录）。n_jobs <= 1 时直接用调用方已初始化的 qlib，不做二次初始化——
    重新 init 会把数据源重置成配置里的默认目录。
    """
    seeds = list(range(seed0, seed0 + n_seeds))
    scores = [random_scores(pool, spec.start, spec.end, s) for s in seeds]
    pools = pool_map(pool)
    codes = pool_codes(pool, spec.start, spec.end)
    if n_jobs <= 1:
        ex = build_exchange(spec, codes=codes)
        stats = [run_scores(s, pools, spec, exchange=ex, tag=f"random_{seed}").stats for seed, s in zip(seeds, scores)]
    else:
        if not provider_uri:
            raise ValueError("进程池跑随机基准时必须传 provider_uri（qlib 数据目录）")
        args = [(seed, s) for seed, s in zip(seeds, scores)]
        with ProcessPoolExecutor(max_workers=n_jobs, initializer=_worker_init,
                                 initargs=(provider_uri, spec, pools, codes)) as pool_exec:
            stats = list(pool_exec.map(_worker_run, args))
    df = pd.DataFrame(stats)
    df.insert(0, "tag", [f"random_{s}" for s in seeds])
    df.insert(0, "seed", seeds)
    return df


def _worker_init(provider_uri: str, spec: BacktestSpec, pools: PoolMap, codes: list[str]) -> None:
    from .bootstrap import init_qlib

    init_qlib(provider_uri=provider_uri, kernels=1)
    _W.update(spec=spec, pools=pools, ex=build_exchange(spec, codes=codes))


def _worker_run(item):
    seed, scores = item
    res = run_scores(scores, _W["pools"], _W["spec"], exchange=_W["ex"], tag=f"random_{seed}")
    return res.stats


def random_summary(rand: pd.DataFrame) -> dict:
    """随机分布的汇总：年化收益均值/标准差/分位数、最大回撤中位数。"""
    ar = rand["annual_return"]
    return {
        "n_seeds": int(len(rand)),
        "annual_return_mean": float(ar.mean()),
        "annual_return_std": float(ar.std(ddof=1)) if len(rand) > 1 else float("nan"),
        "annual_return_p05": float(ar.quantile(0.05)),
        "annual_return_p50": float(ar.quantile(0.50)),
        "annual_return_p95": float(ar.quantile(0.95)),
        "max_drawdown_median": float(rand["max_drawdown"].median()),
        "max_drawdown_p05": float(rand["max_drawdown"].quantile(0.05)),
        "sharpe_mean": float(rand["sharpe"].mean()),
    }


# ---------------------------------------------------------------- 落盘与复用


def baseline_dir(paths: Paths) -> Path:
    return paths.outputs_dir / "baselines"


def baseline_stem(period: str, topk: Optional[int] = None) -> str:
    """基准文件的主干名：默认持仓数（回测配置里的 topk）不带后缀，其他持仓数带 `_kK`。"""
    return period if topk is None else f"{period}_k{int(topk)}"


def _same_as_default(paths: Paths, period: str, topk: Optional[int]) -> Optional[int]:
    """持仓数与默认基准的持仓数相同时归一为 None（直接读默认文件，默认文件不重复存一份 `_kK` 副本）。"""
    if topk is None:
        return None
    meta = baseline_dir(paths) / f"baseline_{period}.json"
    try:
        if meta.exists() and int(json.loads(meta.read_text(encoding="utf-8"))["topk"]) == int(topk):
            return None
    except (KeyError, ValueError, OSError):
        pass
    return int(topk)


def load_baselines(paths: Paths, period: str, topk: Optional[int] = None) -> Optional[dict]:
    """读取已落盘的基准；文件不全时返回 None。

    topk 是随机选股基准的持仓数：None 读默认文件；给了且与默认基准的持仓数不同时读 `_kK` 文件，没有则返回 None。
    """
    topk = _same_as_default(paths, period, topk)
    d = baseline_dir(paths)
    stem = baseline_stem(period, topk)
    meta = d / f"baseline_{stem}.json"
    if not meta.exists():
        return None
    out = json.loads(meta.read_text(encoding="utf-8"))
    files = {"random": d / f"random_{stem}.parquet", "ew_report": d / f"equal_weight_{stem}.parquet",
             "ew_halfyears": d / f"ew_halfyear_{stem}.parquet"}
    if not all(p.exists() for p in files.values()):
        return None
    for k, p in files.items():
        out[k] = pd.read_parquet(p)
    ew = out["ew_report"]
    if "datetime" in ew.columns:   # 某些 parquet 引擎会把具名索引还原成列
        ew = ew.set_index("datetime")
    out["ew_report"] = ew
    return out


def build_baselines(ctx, period: str, n_seeds: int = 100, n_jobs: int = 8, log: Log = print, force: bool = False,
                    topk: Optional[int] = None) -> dict:
    """计算并落盘某个评估区间的基准：等权股票池（解析）+ 池内随机选股（n_seeds 个种子）。

    topk：随机选股的持仓数。不给时用回测配置里的 topk；与默认值不同时写到 `_kK` 文件，与默认值相同则写默认文件。
    """
    spec, _ex = ctx.exchange(period)
    want = int(spec.topk) if topk is None else int(topk)   # 随机选股的持仓数
    topk = None if want == int(spec.topk) else want        # 与回测配置相同 → 默认文件
    if not force:
        cached = load_baselines(ctx.paths, period, topk)
        if (cached is not None and cached["n_seeds"] >= n_seeds and int(cached["topk"]) == want):
            log(f"  [{period}] 基准已存在（{cached['n_seeds']} 个随机种子，持仓 {cached['topk']} 只），直接复用")
            return cached
    if topk is not None:
        spec = dataclasses.replace(spec, topk=want)
    cal = list(ctx.cal.days)
    log(f"  [{period}] 等权股票池（解析计算）…")
    ew = equal_weight_report(ctx.pool, spec, cal)
    ew.index.name = "datetime"
    ew_stats = perf_stats(ew)
    ew_half = halfyear_stats(ew)
    log(f"  [{period}] 等权股票池：年化 {ew_stats['annual_return']:.2%}，最大回撤 {ew_stats['max_drawdown']:.2%}")
    log(f"  [{period}] 池内随机选股 {n_seeds} 个种子（{n_jobs} 进程）…")
    rand = random_baseline(ctx.pool, spec, n_seeds=n_seeds, n_jobs=n_jobs, provider_uri=str(ctx.paths.ext_dir))
    summary = random_summary(rand)
    log(f"  [{period}] 随机选股：年化均值 {summary['annual_return_mean']:.2%} ± {summary['annual_return_std']:.2%}，"
        f"回撤中位数 {summary['max_drawdown_median']:.2%}")
    d = baseline_dir(ctx.paths)
    d.mkdir(parents=True, exist_ok=True)
    stem = baseline_stem(period, topk)
    rand.to_parquet(d / f"random_{stem}.parquet", index=False)
    ew.to_parquet(d / f"equal_weight_{stem}.parquet")
    ew_half.to_parquet(d / f"ew_halfyear_{stem}.parquet", index=False)
    meta = {
        "period": period, "start": spec.start, "end": spec.end, "topk": int(spec.topk), "account": spec.account,
        "open_cost": spec.open_cost, "close_cost": spec.close_cost, "n_seeds": int(len(rand)),
        "ew_annual_return": float(ew_stats["annual_return"]), "ew_max_drawdown": float(ew_stats["max_drawdown"]),
        "ew_sharpe": float(ew_stats.get("sharpe", float("nan"))),
        "bench_annual_return": float(rand["bench_annual_return"].iloc[0]) if "bench_annual_return" in rand else None,
        "bench_max_drawdown": float(rand["bench_max_drawdown"].iloc[0]) if "bench_max_drawdown" in rand else None,
        **summary,
    }
    (d / f"baseline_{stem}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return {**meta, "random": rand, "ew_report": ew, "ew_halfyears": ew_half}
