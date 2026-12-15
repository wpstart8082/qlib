"""实验运行：一个实验配置 -> 滚动训练的样本外分数 -> IC 与回测指标 -> 台账 / mlruns / 分数落盘。

评估区间来自 configs/base.yaml 的 splits：
  V1 = [valid1_start, valid2_start)   超参搜索只用这一段
  V2 = [valid2_start, test_start)     只用于复核候选
  TEST = [test_start, test_end]       留出测试，最终配置只评估一次（必须显式 --include-test 才会跑）
默认一次滚动训练覆盖 V1+V2，再按区间拆开评估；无论训练域是什么，IC 与回测都只用股票池样本。

对照基准（等权股票池、池内随机选股、沪深300）在 Baselines 里按区间各算一次并落盘复用。
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

from .backtest import (
    BacktestSpec,
    pool_codes,
    pool_map,
    run_scores,
    scale_costs,
)
from .config import Paths, load_config, load_paths
from .dataset import Panel, TradingCalendar, daily_rank_ic, ic_summary
from .walkforward import WalkForwardResult, run_walk_forward, scores_frame, walk_forward_segments

Log = Callable[[str], None]

PERIODS = {"V1": ("valid1_start", "valid2_start"), "V2": ("valid2_start", "test_start"), "TEST": ("test_start", "test_end")}


def period_bounds(cfg: dict, period: str) -> tuple[str, str]:
    a, b = PERIODS[period]
    end = str((pd.Timestamp(cfg["splits"][b]) - pd.Timedelta(days=1)).date()) if b != "test_end" else cfg["splits"][b]
    return cfg["splits"][a], end


# ---------------------------------------------------------------- 实验配置


@dataclass
class Experiment:
    name: str
    round: str = ""
    model: Optional[dict] = None       # None 时是规则基线，用 score_expr 从池明细/特征列算分数
    score_expr: Optional[str] = None
    universe: str = "u1"
    feature_set: str = "f158x"
    target: str = "rank"
    train_start: Optional[str] = None  # None 取 base.yaml 的 splits.train_start
    rolling_years: Optional[int] = None
    step_days: int = 63
    embargo_days: int = 10
    valid_months: int = 12
    day_step: int = 1
    min_cross: int = 1
    sample_weight: Optional[str] = None
    seeds: tuple = (0,)
    topk: int = 10
    cost_mult: float = 1.0
    gap_min: Optional[float] = None   # 次日开盘过滤：开盘价 / 前收盘 - 1 不低于它才买（None 表示不过滤）
    gap_max: Optional[float] = None   # 同上，不高于它才买
    note: str = ""

    @classmethod
    def from_dict(cls, d: dict) -> "Experiment":
        d = dict(d)
        unknown = set(d) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"实验 {d.get('name')!r} 有未知字段：{sorted(unknown)}")
        if "seeds" in d:
            d["seeds"] = tuple(int(s) for s in np.atleast_1d(d["seeds"]))
        return cls(**d)

    def public(self) -> dict:
        return dataclasses.asdict(self)


def load_experiments(path: Path | str) -> tuple[dict, list[Experiment]]:
    """实验配置 yaml：defaults 段是公共字段，experiments 段是实验列表。"""
    from .config import load_yaml

    raw = load_yaml(path)
    defaults = raw.get("defaults", {}) or {}
    exps = []
    for d in raw.get("experiments", []) or []:
        exp = Experiment.from_dict({**defaults, **d})
        if exp.model is None and exp.score_expr is None:
            raise ValueError(f"实验 {exp.name!r} 必须给出 model 或 score_expr")
        exps.append(exp)
    return raw, exps


# ---------------------------------------------------------------- 评估环境（一次建好，多个实验共用）


class EvalContext:
    """交易日历、股票池、各评估区间的交易所与基准、按需加载的特征面板。"""

    def __init__(self, paths: Optional[Paths] = None, cfg: Optional[dict] = None, kernels: Optional[int] = None,
                 log: Log = print):
        from .bootstrap import init_qlib

        self.cfg = cfg or load_config()
        self.paths = paths or load_paths()
        self.log = log
        init_qlib(self.paths, kernels=kernels)
        self.cal = TradingCalendar.load(self.paths.ext_dir)
        from .pool import load_pool

        self.pool = load_pool(self.paths)
        self._exchanges: dict[str, tuple[BacktestSpec, object]] = {}
        self._panels: dict[tuple, Panel] = {}
        self._pool_frames: dict[str, pd.DataFrame] = {}
        self._gaps: dict[str, pd.Series] = {}
        self._lock = threading.RLock()   # 多个实验线程共用这些懒加载缓存

    # ---- 区间与交易所
    def bounds(self, period: str) -> tuple[str, str]:
        return period_bounds(self.cfg, period)

    def exchange(self, period: str) -> tuple[BacktestSpec, object]:
        with self._lock:
            if period not in self._exchanges:
                from .backtest import build_exchange

                start, end = self.bounds(period)
                spec = BacktestSpec.from_config(self.cfg, start=start, end=end)
                t0 = time.time()
                codes = pool_codes(self.pool, start, end)
                ex = build_exchange(spec, codes=codes)
                self.log(f"  [{period}] 交易所就绪：{len(codes)} 只标的，{start} ~ {end}，{time.time() - t0:.0f}s")
                self._exchanges[period] = (spec, ex)
            return self._exchanges[period]

    # ---- 特征面板
    def panel(self, universe: str, feature_set: str, train_start: Optional[str] = None, end: Optional[str] = None,
              with_seq: bool = False) -> Panel:
        """训练域特征面板。end 默认到 V2 期末；留出测试期的样本只有在评估 TEST 时才会被读进来。

        with_seq=True 时额外加载序列模型用的窗口特征（ALSTM / GRU）。
        """
        start = train_start or self.cfg["splits"]["train_start"]
        end = end or max(self.bounds(p)[1] for p in ("V1", "V2"))
        key = (universe, feature_set, start, str(end)[:10], with_seq)
        with self._lock:
            if key not in self._panels:
                t0 = time.time()
                self.log(f"  加载特征面板：universe={universe} feature_set={feature_set} {start} ~ {end}"
                         + ("（含序列特征）" if with_seq else ""))
                self._panels[key] = Panel.load(self.paths, start, end, universe, feature_set, with_seq=with_seq)
                p = self._panels[key]
                self.log(f"    {len(p):,} 行 × {len(p.cols)} 特征，{p.days[0]} ~ {p.days[-1]}，"
                         f"{p.X.nbytes / 1e9:.2f} GB，{time.time() - t0:.0f}s")
            return self._panels[key]

    def pool_frame(self, start: str, end: str, feature_set: str = "f158x") -> pd.DataFrame:
        """区间内股票池样本的特征与标签（规则基线打分、IC 用）。"""
        key = f"{start}_{end}_{feature_set}"
        with self._lock:
            if key not in self._pool_frames:
                from .dataset import load_panel_frame

                self._pool_frames[key] = load_panel_frame(self.paths, start, end, "u1", feature_set)
            return self._pool_frames[key]

    def gap(self, start: str, end: str) -> pd.Series:
        """区间内股票池标的的次日开盘跳空（开盘价 / 前收盘 - 1），index = (instrument, datetime)，日期是交易日 T。"""
        key = f"{start}_{end}"
        with self._lock:
            if key not in self._gaps:
                from qlib.data import D

                codes = pool_codes(self.pool, start, end)
                t0 = time.time()
                self.log(f"  计算次日开盘跳空：{len(codes)} 只标的，{start} ~ {end}")
                df = D.features(codes, ["$open/Ref($close,1)-1"], start_time=start, end_time=end, freq="day")
                s = df.iloc[:, 0].rename("gap")
                s.index = s.index.set_names(["instrument", "datetime"])
                self._gaps[key] = s
                self.log(f"    {len(s):,} 行，{time.time() - t0:.0f}s")
            return self._gaps[key]


# ---------------------------------------------------------------- 单区间评估


def buyable_map(ctx: EvalContext, period: str, gap_min: Optional[float], gap_max: Optional[float]) -> Optional[dict]:
    """次日开盘过滤 -> {交易日 T: 当日允许买入的股票}。

    入池次日（T）的开盘跳空 = 开盘价 / 前收盘 - 1，落在 [gap_min, gap_max] 内才买，否则跳过（空位顺延给下一名，
    没有合格的就留现金）。开盘价在 9:25 集合竞价结束后可知，与"开盘涨停买不进"用的是同一时点的信息。
    两个门槛都是 None 时返回 None（不过滤）。
    """
    if gap_min is None and gap_max is None:
        return None
    start, end = ctx.bounds(period)
    g = ctx.gap(start, end)
    ok = g.notna()
    if gap_min is not None:
        ok &= g >= gap_min
    if gap_max is not None:
        ok &= g <= gap_max
    g = g[ok.to_numpy()]
    if g.empty:
        return {}
    frame = pd.DataFrame({"inst": g.index.get_level_values("instrument"),
                          "date": pd.DatetimeIndex(g.index.get_level_values("datetime")).normalize()})
    return {d: frozenset(gi["inst"]) for d, gi in frame.groupby("date", sort=False)}


def backtest_scores(ctx: EvalContext, period: str, scores: pd.Series, topk: int = 10, cost_mult: float = 1.0,
                    sizing: str = "topk", min_score: Optional[float] = None,
                    gap_min: Optional[float] = None, gap_max: Optional[float] = None) -> dict:
    """用分数在某个区间跑回测，返回绩效指标。分数日期 T 的信号在 T+1 开盘成交。

    beat_ew_halfyears：半年度子区间里跑赢等权股票池的比例（基准已落盘时才计算）。
    min_score：分数门槛，低于它的不买（空位留现金），只适用于概率 / 预期收益这类可跨日比较的分数。
    gap_min / gap_max：次日开盘过滤，见 buyable_map。
    """
    from .backtest import halfyear_stats
    from .baselines import load_baselines

    spec, ex = ctx.exchange(period)
    spec = dataclasses.replace(spec, topk=topk, min_score=min_score)
    if cost_mult != 1.0:
        ex = scale_costs(ex, cost_mult)
    res = run_scores(scores, pool_map(ctx.pool), spec, exchange=ex, sizing=sizing, tag=period,
                     buyable=buyable_map(ctx, period, gap_min, gap_max))
    out = dict(res.stats)
    if cost_mult == 1.0:
        # 等权股票池与持仓数无关：默认基准不在时，带 _kK 后缀的那份也能提供半年度对照
        base = load_baselines(ctx.paths, period) or load_baselines(ctx.paths, period, topk=topk)
        if base is not None:
            hy = halfyear_stats(res.report)
            ew = base["ew_halfyears"].set_index("period")["return"]
            both = hy.set_index("period").join(ew.rename("ew_return"), how="inner")
            out["beat_ew_halfyears"] = float((both["return"] > both["ew_return"]).mean()) if len(both) else float("nan")
    return out


def evaluate_scores(ctx: EvalContext, period: str, scores: pd.Series, labels: pd.Series, topk: int = 10,
                    cost_mult: float = 1.0, hold_days: int = 5, with_backtest: bool = True,
                    min_score: Optional[float] = None, gap_min: Optional[float] = None,
                    gap_max: Optional[float] = None) -> dict:
    """IC（仅池内样本）+ 回测指标。"""
    start, end = ctx.bounds(period)
    s = scores.loc[(scores.index.get_level_values("datetime") >= pd.Timestamp(start))
                   & (scores.index.get_level_values("datetime") <= pd.Timestamp(end))]
    lab = labels.loc[(labels.index.get_level_values("datetime") >= pd.Timestamp(start))
                     & (labels.index.get_level_values("datetime") <= pd.Timestamp(end))]
    out = ic_summary(daily_rank_ic(s, lab), hold_days)
    out["n_scores"] = int(len(s))
    if with_backtest:
        out.update(backtest_scores(ctx, period, s, topk=topk, cost_mult=cost_mult, min_score=min_score,
                                   gap_min=gap_min, gap_max=gap_max))
    return out


def within_period(ctx: EvalContext, frame: pd.DataFrame, period: str) -> pd.DataFrame:
    """截取某个评估区间内的（分数, 标签）。滚动训练是跨区间连续做的，落盘时按区间拆开。"""
    start, end = ctx.bounds(period)
    dt = frame.index.get_level_values("datetime")
    return frame[(dt >= pd.Timestamp(start)) & (dt <= pd.Timestamp(end))]


def rule_scores(ctx: EvalContext, period: str, expr: str, feature_set: str = "f158x") -> tuple[pd.Series, pd.Series]:
    """规则基线：对池内样本的特征/明细列做 pandas 表达式求值。"""
    start, end = ctx.bounds(period)
    frame = ctx.pool_frame(start, end, feature_set)
    from .features import LABEL_NAME

    score = frame.eval(expr).astype(float)
    score.index = score.index.set_names(["datetime", "instrument"])
    return score.rename("score"), frame[LABEL_NAME].rename("label")


def rank_average(scores: Sequence[pd.Series]) -> pd.Series:
    """多组分数的集成：先把每组分数按日换成秩分位，再取平均（不同模型的分数尺度不同，只能比名次）。"""
    if len(scores) == 1:
        return scores[0]
    frames = []
    for s in scores:
        dt = s.index.get_level_values("datetime")
        frames.append(s.groupby(dt, sort=False).rank(pct=True))
    return pd.concat(frames).groupby(level=[0, 1]).mean().sort_index().rename("score")


def ensemble_scores(results: list[WalkForwardResult]) -> pd.Series:
    """多种子的分数集成。"""
    return rank_average([r.scores for r in results])


# ---------------------------------------------------------------- 一个实验


@dataclass
class ExperimentOutcome:
    experiment: Experiment
    rows: list[dict] = field(default_factory=list)
    frames: dict = field(default_factory=dict)      # {(period, tag): 分数+标签 DataFrame}


def run_experiment(exp: Experiment, ctx: EvalContext, periods: Sequence[str] = ("V1", "V2"), n_jobs: int = 4,
                   log: Optional[Log] = None, seed_workers: int = 1) -> ExperimentOutcome:
    """跑一个实验：滚动训练 -> 按区间评估每个种子与种子集成。

    seed_workers > 1 时各个种子同时训练（种子之间互不依赖），n_jobs 仍是每次训练用的线程数。
    """
    log = log or (lambda _m: None)
    out = ExperimentOutcome(experiment=exp)
    base = {"name": exp.name, "round": exp.round, "universe": exp.universe, "feature_set": exp.feature_set,
            "target": exp.target, "topk": exp.topk, "cost_mult": exp.cost_mult, "gap_min": exp.gap_min,
            "gap_max": exp.gap_max, "note": exp.note}
    if exp.model is None:
        for period in periods:
            scores, labels = rule_scores(ctx, period, exp.score_expr or "", exp.feature_set)
            row = {**base, "period": period, "seed": -1, "model": "rule", "params": exp.score_expr}
            row.update(evaluate_scores(ctx, period, scores, labels, topk=exp.topk, cost_mult=exp.cost_mult,
                                       gap_min=exp.gap_min, gap_max=exp.gap_max))
            out.rows.append(row)
            out.frames[(period, "rule")] = pd.concat([scores.rename("score"), labels.rename("label")], axis=1)
            log(f"  {exp.name} [{period}] IC={row['rank_ic']:.4f} 年化={row.get('annual_return', float('nan')):.2%}")
        return out

    train_start = exp.train_start or ctx.cfg["splits"]["train_start"]
    lo = min(ctx.bounds(p)[0] for p in periods)
    hi = max(ctx.bounds(p)[1] for p in periods)
    from .models import model_window

    panel = ctx.panel(exp.universe, exp.feature_set, train_start, end=hi, with_seq=model_window(exp.model) > 0)
    segments = walk_forward_segments(ctx.cal, lo, hi, exp.step_days, exp.embargo_days, exp.valid_months)

    def _one_seed(seed: int) -> WalkForwardResult:
        log(f"  {exp.name} seed={seed}：{len(segments)} 段滚动训练")
        return run_walk_forward(panel, segments, exp.model, train_start=train_start, target=exp.target,
                                day_step=exp.day_step, min_cross=exp.min_cross, sample_weight=exp.sample_weight,
                                rolling_years=exp.rolling_years, seed=seed, n_jobs=n_jobs, log=log)

    if seed_workers > 1 and len(exp.seeds) > 1:
        with ThreadPoolExecutor(max_workers=min(seed_workers, len(exp.seeds))) as pool:
            results = [f.result() for f in [pool.submit(_one_seed, seed) for seed in exp.seeds]]
    else:
        results = [_one_seed(seed) for seed in exp.seeds]
    for seed, r in zip(exp.seeds, results):
        for period in periods:
            row = {**base, "period": period, "seed": seed, "model": exp.model.get("class"),
                   "params": json.dumps({k: v for k, v in exp.model.items() if k != "class"}, ensure_ascii=False, sort_keys=True),
                   "fit_seconds": round(r.fit_seconds, 1),
                   "best_iter_mean": float(r.segments["best_iter"].dropna().mean()) if len(r.segments) else float("nan")}
            row.update(evaluate_scores(ctx, period, r.scores, r.labels, topk=exp.topk, cost_mult=exp.cost_mult,
                                       gap_min=exp.gap_min, gap_max=exp.gap_max))
            out.rows.append(row)
            out.frames[(period, f"seed{seed}")] = within_period(ctx, scores_frame(r), period)
            log(f"  {exp.name} seed={seed} [{period}] IC={row['rank_ic']:.4f} ICIR={row['icir']:.3f} "
                f"年化={row.get('annual_return', float('nan')):.2%} 回撤={row.get('max_drawdown', float('nan')):.2%} "
                f"训练 {r.fit_seconds:.0f}s")
    if len(results) > 1:
        ens = ensemble_scores(results)
        lab = results[0].labels
        for period in periods:
            row = {**base, "period": period, "seed": -1, "model": exp.model.get("class") + "+ens",
                   "params": f"seeds={list(exp.seeds)}", "fit_seconds": round(sum(r.fit_seconds for r in results), 1)}
            row.update(evaluate_scores(ctx, period, ens, lab, topk=exp.topk, cost_mult=exp.cost_mult,
                                       gap_min=exp.gap_min, gap_max=exp.gap_max))
            out.rows.append(row)
            out.frames[(period, "ens")] = within_period(ctx, pd.concat([ens.rename("score"), lab.rename("label")], axis=1), period)
            log(f"  {exp.name} 集成 [{period}] IC={row['rank_ic']:.4f} 年化={row.get('annual_return', float('nan')):.2%}")
    return out


# ---------------------------------------------------------------- 批量运行与落盘


LEDGER_COLUMNS = [
    "name", "round", "period", "seed", "universe", "feature_set", "target", "topk", "cost_mult", "gap_min", "gap_max",
    "model", "params",
    "rank_ic", "icir", "pos_day_rate", "pos_month_rate", "t_stat", "n_days", "n_scores",
    "annual_return", "total_return", "max_drawdown", "sharpe", "calmar", "annual_vol", "turnover_annual", "cost_annual",
    "avg_stock_ratio", "bench_annual_return", "bench_max_drawdown", "excess_annual", "beat_ew_halfyears",
    "fit_seconds", "best_iter_mean", "note", "ts",
]


@contextlib.contextmanager
def _ledger_lock(paths: Paths, timeout: float = 120.0):
    """台账的跨进程互斥。台账是"读全表 → 改 → 写全表"，两个进程同时写会互相覆盖（例如搜索与序列模型并行时）。
    用锁文件的原子创建实现；锁存在超过 timeout 视为持有进程已崩溃留下的残留，删除后重试。"""
    path = paths.ledger_dir / "experiments.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            try:
                stale = time.time() - os.path.getmtime(path) > timeout
            except OSError:
                stale = False
            if stale:
                try:
                    path.unlink()
                except OSError:
                    pass
            elif time.time() - t0 > timeout:
                raise TimeoutError(f"等待实验台账锁超时：{path}")
            time.sleep(0.05)
    try:
        yield
    finally:
        os.close(fd)
        with contextlib.suppress(OSError):
            path.unlink()


def append_ledger(paths: Paths, rows: list[dict]) -> Path:
    """追加到实验台账；同名实验（含种子）重跑时覆盖旧记录。"""
    path = paths.ledger_dir / "experiments.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows)
    for c in LEDGER_COLUMNS:
        if c not in new:
            new[c] = np.nan
    new = new[LEDGER_COLUMNS]
    with _ledger_lock(paths):
        if path.exists():
            old = pd.read_csv(path)
            old = old[~old["name"].isin(new["name"].unique())]
            new = pd.concat([old, new], ignore_index=True)
        new["ts"] = pd.to_datetime(new["ts"]).dt.strftime("%Y-%m-%d %H:%M:%S")
        new.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _warm_mlruns() -> None:
    """mlflow 首次导入会带起几十个依赖模块，必须在开工作线程之前做完。

    实测：并行实验中途（某个实验刚完成、其余仍在训练时）在主线程里首次 import mlflow，进程出过两次段错误
    （退出码 139，Python 层无异常）；同样的实验在导入已完成的情况下并行跑则正常。
    """
    try:
        import mlflow  # noqa: F401
    except Exception:  # noqa: BLE001 - mlruns 只是辅助记录，失败由 log_mlruns 告警
        pass


def log_mlruns(paths: Paths, exp: Experiment, rows: list[dict]) -> Optional[str]:
    """把配置与指标记到 mlruns（实验台账是主记录，这里失败只告警）。"""
    try:
        import mlflow

        mlflow.set_tracking_uri(f"file:{paths.mlruns_dir.as_posix()}")
        mlflow.set_experiment("pool5d")
        with mlflow.start_run(run_name=exp.name) as run:
            mlflow.set_tag("round", exp.round)
            mlflow.log_param("config", json.dumps(exp.public(), ensure_ascii=False, default=str))
            for r in rows:
                tag = f"{r['period']}.seed{r['seed']}."
                for k in ("rank_ic", "icir", "pos_month_rate", "annual_return", "max_drawdown", "sharpe",
                          "excess_annual", "turnover_annual"):
                    v = r.get(k)
                    if v is not None and np.isfinite(v):
                        mlflow.log_metric(tag + k, float(v))
        return run.info.run_id
    except Exception as e:  # noqa: BLE001 - mlruns 只是辅助记录
        print(f"  [警告] mlruns 记录失败：{e}")
        return None


def run_batch(exps: list[Experiment], ctx: EvalContext, periods: Sequence[str] = ("V1", "V2"), workers: int = 1,
              n_jobs: int = 4, log: Log = print) -> pd.DataFrame:
    """并行跑一批实验（线程并行：特征面板在内存里共享，树模型的训练会释放 GIL）。

    并行数大于实验数时，空出来的名额分给各个种子（同一个实验的种子同时训练）。
    每个实验一完成就写台账与分数（台账按实验名覆盖旧行），进程中途崩溃时已完成的实验不丢。
    """
    all_rows: list[dict] = []
    frames: dict = {}
    for e in exps:
        if e.model is not None and e.name.strip() == "":
            raise ValueError("实验必须有 name")
    t0 = time.time()
    seed_workers = max(1, workers // max(1, len(exps)))

    def _one(exp: Experiment) -> Optional[ExperimentOutcome]:
        try:
            return run_experiment(exp, ctx, periods=periods, n_jobs=n_jobs, log=log, seed_workers=seed_workers)
        except Exception:
            log(f"  [失败] {exp.name}\n{traceback.format_exc()}")
            return None

    def _collect(res: Optional[ExperimentOutcome]):
        if res is None:
            return
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        for row in res.rows:
            row["ts"] = now
        all_rows.extend(res.rows)
        frames.update(res.frames)
        path = append_ledger(ctx.paths, res.rows)
        pred_dir = ctx.paths.outputs_dir / "preds"
        pred_dir.mkdir(parents=True, exist_ok=True)
        for (period, tag), frame in res.frames.items():
            frame.to_parquet(pred_dir / f"{res.experiment.name}__{period}__{tag}.parquet")
        log_mlruns(ctx.paths, res.experiment, res.rows)
        log(f"  已落盘 {res.experiment.name}：{path.name} 与 preds（累计 {time.time() - t0:.0f}s）")

    if workers > 1 and (len(exps) > 1 or seed_workers > 1):
        from .models import warm_imports

        warm_imports([e.model["class"] for e in exps if e.model])
        _warm_mlruns()
    if workers <= 1 or len(exps) <= 1:
        for exp in exps:
            log(f"== {exp.name}")
            _collect(_one(exp))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_one, exp) for exp in exps]
            for fut in as_completed(futures):
                _collect(fut.result())
    log(f"  完成：{sum(1 for e in exps if any(r['name'] == e.name for r in all_rows))} / {len(exps)} 个实验，{time.time() - t0:.0f}s")
    df = pd.DataFrame(all_rows)
    return df[[c for c in LEDGER_COLUMNS if c in df]] if len(df) else df
