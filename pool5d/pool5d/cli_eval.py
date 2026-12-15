"""命令行：baseline（基准落盘）与 run（按实验配置跑实验）。"""

from __future__ import annotations

import os
import time

import pandas as pd

from .config import load_config, load_paths


def _periods(args) -> list[str]:
    periods = [p.strip().upper() for p in args.periods.split(",") if p.strip()]
    for p in periods:
        if p not in ("V1", "V2", "TEST"):
            raise SystemExit(f"未知评估区间 {p!r}（可选 V1 / V2 / TEST）")
        if p == "TEST" and not getattr(args, "include_test", False):
            raise SystemExit("留出测试期 TEST 只在最终评估时使用：确认后加 --include-test")
    return periods


def main(args) -> int:
    from .runner import EvalContext, period_bounds

    cfg = load_config(getattr(args, "config", None))
    paths = load_paths(cfg)
    periods = _periods(args)
    print(f"评估区间：{periods}")
    for p in periods:
        a, b = period_bounds(cfg, p)
        print(f"  {p}: {a} ~ {b}")
    t0 = time.time()
    ctx = EvalContext(paths, cfg)

    if args.command == "baseline":
        from .baselines import build_baselines

        topk = getattr(args, "topk", None)
        for p in periods:
            build_baselines(ctx, p, n_seeds=args.seeds, n_jobs=args.jobs, force=args.force, topk=topk)
        print(f"完成，{time.time() - t0:.0f}s")
        return 0

    from .runner import load_experiments, run_batch

    exps = []
    for path in args.experiments:
        _raw, items = load_experiments(path)
        print(f"实验配置 {path}：{len(items)} 个实验")
        exps.extend(items)
    if args.only:
        exps = [e for e in exps if args.only in e.name]
    names = [e.name for e in exps]
    if len(set(names)) != len(names):
        raise SystemExit("实验名称重复，请检查配置")
    if not exps:
        print("没有匹配的实验")
        return 0
    if args.n_jobs is None:
        n_jobs = max(1, max(1, (os.cpu_count() or 2) - 2) // max(1, args.workers))
    else:
        n_jobs = args.n_jobs
    print(f"运行 {len(exps)} 个实验：并行 {args.workers} 个，每个 {n_jobs} 线程")
    if args.workers > len(exps):
        print(f"（并行数大于实验数：每个实验最多 {args.workers // len(exps)} 个种子同时训练）")
    df = run_batch(exps, ctx, periods=periods, workers=args.workers, n_jobs=n_jobs)
    if len(df):
        cols = ["name", "period", "seed", "rank_ic", "icir", "pos_month_rate", "annual_return", "max_drawdown",
                "excess_annual", "beat_ew_halfyears", "fit_seconds"]
        with pd.option_context("display.width", 220, "display.max_columns", 30, "display.max_rows", 200):
            print(df[[c for c in cols if c in df]].to_string(index=False))
    print(f"完成，{time.time() - t0:.0f}s")
    return 0
