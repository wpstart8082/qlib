"""R3 超参搜索：Optuna（TPE 采样），只用 V1 区间。

两段式（回测 10 只持仓的噪声很大，不拿回测年化直接做搜索目标）：
  第一阶段  每个模型族 trials 次，目标函数是 V1 的样本外 Rank IC（或 ICIR），同时记录 V1 回测指标；
  第二阶段  export_top 把前 N 名写成复核实验配置：3 个种子，在 V1 + V2 上评估（V2 不参与搜索）。

用法：
  python -m pool5d search --family lgbm --trials 40 --parallel 4
  python -m pool5d search --family lgbm --export-top 10 --out configs/experiments/r3_confirm_lgbm.yaml

结果：outputs/search/trials_<family>_<objective>.csv（每次试验的参数、目标值、V1 回测指标），实验台账里同步有一份。
"""

from __future__ import annotations

import json
import os
import threading
import time
import traceback
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

from .config import Paths, load_config, load_paths
from .dataset import check_target

Log = Callable[[str], None]
FAMILIES = ("lgbm", "xgb", "catboost", "linear")
OBJECTIVES = ("rank_ic", "icir")
METRICS = ("rank_ic", "icir", "pos_month_rate", "t_stat", "annual_return", "max_drawdown", "sharpe",
           "excess_annual", "beat_ew_halfyears", "fit_seconds", "best_iter_mean")
TRIAL_COLS = ["number", "value", "state", "params", "universe", "feature_set", "target", "day_step", *METRICS]


# ---------------------------------------------------------------- 搜索空间


def search_space(family: str, trial) -> dict:
    """每个模型族的搜索空间 -> 模型配置（与实验配置里的 model 段同构）。"""
    if family == "lgbm":
        params = {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                  "num_leaves": trial.suggest_int("num_leaves", 8, 63, log=True),
                  "max_depth": trial.suggest_int("max_depth", 3, 8),
                  "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 300, log=True),
                  "feature_fraction": trial.suggest_float("feature_fraction", 0.4, 0.9),
                  "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
                  "bagging_freq": 1,
                  "lambda_l1": trial.suggest_float("lambda_l1", 0.01, 10.0, log=True),
                  "lambda_l2": trial.suggest_float("lambda_l2", 0.1, 50.0, log=True)}
        return {"class": "lgbm", "num_boost_round": 3000, "early_stopping_rounds": 100, "params": params}
    if family == "xgb":
        params = {"eta": trial.suggest_float("eta", 0.01, 0.1, log=True),
                  "max_depth": trial.suggest_int("max_depth", 3, 8),
                  "min_child_weight": trial.suggest_float("min_child_weight", 5.0, 200.0, log=True),
                  "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                  "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 0.9),
                  "lambda": trial.suggest_float("lambda", 0.1, 50.0, log=True),
                  "alpha": trial.suggest_float("alpha", 0.01, 10.0, log=True)}
        return {"class": "xgb", "num_boost_round": 3000, "early_stopping_rounds": 100, "params": params}
    if family == "catboost":
        params = {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                  "depth": trial.suggest_int("depth", 3, 8),
                  "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
                  "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0)}
        return {"class": "catboost", "num_boost_round": 3000, "early_stopping_rounds": 100, "params": params}
    if family == "linear":
        return {"class": "linear", "params": {"alpha": trial.suggest_float("alpha", 1e-3, 1e3, log=True)}}
    raise ValueError(f"未知的模型族 {family!r}，可选 {FAMILIES}")


def spec_from_params(family: str, params: dict) -> dict:
    """由试验参数重建模型配置（复核实验与最终模型都用它）。"""
    if family == "lgbm":
        return {"class": "lgbm", "num_boost_round": 3000, "early_stopping_rounds": 100,
                "params": {**params, "bagging_freq": 1}}
    if family in ("xgb", "catboost"):
        return {"class": family, "num_boost_round": 3000, "early_stopping_rounds": 100, "params": dict(params)}
    if family == "linear":
        return {"class": "linear", "params": dict(params)}
    raise ValueError(f"未知的模型族 {family!r}，可选 {FAMILIES}")


# ---------------------------------------------------------------- 第一阶段：搜索


def trials_path(paths: Paths, family: str, objective: str, universe: str = "u1", day_step: int = 1) -> Path:
    """搜索结果文件：模型族 + 目标 + 训练域（抽稀时再加后缀），不同设定互不覆盖。"""
    tag = f"trials_{family}_{objective}_{universe}"
    if day_step > 1:
        tag += f"_step{day_step}"
    return paths.outputs_dir / "search" / f"{tag}.csv"


def trials_frame(study) -> pd.DataFrame:
    """把 study 的全部试验整理成一张表（参数是 JSON 串）。"""
    rows = []
    for t in study.get_trials(deepcopy=False):
        rec = {"number": t.number, "value": t.value, "state": str(t.state).split(".")[-1],
               "params": json.dumps(t.params, sort_keys=True)}
        rec.update(json.loads(t.user_attrs.get("metrics", "{}")))
        rows.append(rec)
    df = pd.DataFrame(rows)
    return df[[c for c in TRIAL_COLS if c in df.columns]].sort_values("number").reset_index(drop=True)


def run_search(family: str, trials: int, ctx, objective: str = "rank_ic", universe: str = "u1", feature_set: str = "f158x",
               target: str = "rank", n_jobs: int = 4, parallel: int = 1, seed: int = 20261211, n_seeds: int = 1,
               day_step: int = 1, log: Log = print) -> pd.DataFrame:
    """跑一轮搜索。并行是线程级的（Optuna 的 n_jobs），每个试验是一次完整的 V1 滚动训练。

    day_step > 1 时训练集按日抽稀（每 day_step 个交易日取 1 个），用于样本量大的训练域提速；
    抽稀只作用于搜索阶段，复核配置一律用全量数据。"""
    import optuna

    from .models import warm_imports
    from .runner import Experiment, append_ledger, run_experiment

    if family not in FAMILIES:
        raise ValueError(f"未知的模型族 {family!r}，可选 {FAMILIES}")
    if objective not in OBJECTIVES:
        raise ValueError(f"objective 必须是 {OBJECTIVES} 之一")
    check_target(target)
    warm_imports([family])
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    lock = threading.Lock()

    def _objective(trial):
        exp = Experiment(name=f"r3_{family}_t{trial.number:03d}", round="R3", model=search_space(family, trial),
                         universe=universe, feature_set=feature_set, target=target, seeds=tuple(range(n_seeds)),
                         day_step=day_step, note=f"V1 搜索 {objective}，试验 {trial.number}")
        t0 = time.time()
        try:
            out = run_experiment(exp, ctx, periods=("V1",), n_jobs=n_jobs, log=lambda _m: None)
        except Exception:  # noqa: BLE001 - 单个试验失败不应该让整轮搜索中断
            log(f"  试验 {trial.number} 失败：\n{traceback.format_exc()}")
            raise optuna.TrialPruned()
        rows = out.rows
        ic = [r["rank_ic"] for r in rows if np.isfinite(r.get("rank_ic", np.nan))]
        if not ic:
            raise optuna.TrialPruned()
        agg = {k: float(np.nanmean([r.get(k, np.nan) for r in rows])) for k in METRICS}
        value = float(np.mean(ic)) if objective == "rank_ic" else agg["icir"]
        trial.set_user_attr("metrics", json.dumps({**agg, "universe": universe, "feature_set": feature_set,
                                                    "target": target, "day_step": day_step}))
        with lock:
            append_ledger(ctx.paths, [{**r, "ts": time.strftime("%Y-%m-%d %H:%M:%S")} for r in rows])
        log(f"  试验 {trial.number:3d}：{objective}={value:.4f}  IC={agg['rank_ic']:.4f} ICIR={agg['icir']:.3f} "
            f"年化={agg['annual_return']:.2%} 回撤={agg['max_drawdown']:.2%} 迭代={agg['best_iter_mean']:.0f} "
            f"({time.time() - t0:.0f}s)")
        return value

    t0 = time.time()
    log(f"== 搜索 {family}：{trials} 次试验，目标 {objective}，并行 {parallel}，训练域 {universe}，特征 {feature_set}，"
        f"目标标签 {target}，日抽稀 {day_step}")
    study.optimize(_objective, n_trials=trials, n_jobs=parallel, gc_after_trial=True)
    df = trials_frame(study)
    path = trials_path(ctx.paths, family, objective, universe, day_step)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    done = df[df["state"] == "COMPLETE"]
    log(f"  搜索完成，{time.time() - t0:.0f}s；完成 {len(done)} 个试验，最优 {objective}={done['value'].max():.4f}；"
        f"结果写入 {path}")
    return df


# ---------------------------------------------------------------- 第二阶段：复核配置


def load_trials(path, family: str = "") -> pd.DataFrame:
    """读搜索结果，按目标值从高到低；只保留完成的试验。"""
    df = pd.read_csv(path)
    df = df[(df["state"] == "COMPLETE") & df["value"].notna()]
    return df.sort_values("value", ascending=False).reset_index(drop=True)


def export_top(family: str, top: int, out: Path | str, path: Optional[Path | str] = None, seeds: Sequence[int] = (0, 1, 2),
               universe: str = "u1", feature_set: str = "f158x", target: str = "rank", topk: int = 10,
               day_step: int = 1) -> pd.DataFrame:
    """把搜索结果的前 top 名写成复核实验配置（多种子，全量数据）。"""
    paths = load_paths(load_config())
    src = Path(path) if path else trials_path(paths, family, "rank_ic", universe, day_step)
    picked = load_trials(src).head(top)
    lines = [
        f"# R3 复核：{family} 按 V1 搜索目标排名前 {top} 的配置，各 {len(seeds)} 个种子，全量数据（不抽稀）。",
        "# 用法：python -m pool5d run <本文件> --periods V2        只在 V2 上复核（V2 不参与搜索）",
        "#       python -m pool5d run <本文件> --periods V1,V2     两段都评估", "",
        "defaults:", "  round: R3", f"  universe: {universe}", f"  feature_set: {feature_set}", f"  target: {target}",
        f"  seeds: [{', '.join(str(s) for s in seeds)}]", f"  topk: {topk}", "", "experiments:",
    ]
    for rank, r in enumerate(picked.itertuples(), start=1):
        spec = spec_from_params(family, json.loads(r.params))
        note = (f"V1 搜索第 {rank} 名（试验 {int(r.number)}）：rank_ic={r.rank_ic:.4f} icir={r.icir:.3f} "
                f"年化={r.annual_return:.2%} 回撤={r.max_drawdown:.2%}")
        lines += [f"  - name: r3c_{family}_t{int(r.number):03d}", "    model:"]
        lines += [f"      {k}: {json.dumps(v)}" for k, v in spec.items() if k != "params"]
        lines += ["      params:"]
        lines += [f"        {k}: {v:.6g}" if isinstance(v, float) else f"        {k}: {v}" for k, v in spec["params"].items()]
        lines += [f'    note: "{note}"', ""]
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return picked


def main(args) -> int:
    cfg = load_config(getattr(args, "config", None))
    paths = load_paths(cfg)
    if args.export_top:
        picked = export_top(args.family, args.export_top, args.out, seeds=[int(s) for s in args.seeds.split(",")],
                            universe=args.universe, feature_set=args.feature_set, target=args.target,
                            day_step=args.day_step)
        print(f"前 {len(picked)} 名已写入 {args.out}")
        return 0
    from .runner import EvalContext

    parallel = max(1, args.parallel)
    n_jobs = args.n_jobs or max(1, ((os.cpu_count() or 2) - 2) // parallel)
    ctx = EvalContext(paths, cfg)
    df = run_search(args.family, args.trials, ctx, objective=args.objective, universe=args.universe,
                    feature_set=args.feature_set, target=args.target, n_jobs=n_jobs, parallel=parallel, seed=args.seed,
                    day_step=args.day_step)
    cols = ["number", "value", "rank_ic", "icir", "pos_month_rate", "annual_return", "max_drawdown", "fit_seconds"]
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(df[df["state"] == "COMPLETE"][[c for c in cols if c in df]].sort_values("value", ascending=False).to_string(index=False))
    return 0
