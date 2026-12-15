"""生产模型重训：用最终配置在全部可用历史上训练若干个种子的模型，落盘到 outputs/production/。

训练协议与实验里的滚动训练一致（见 walkforward.final_segment）：
  as_of 是信号日（默认取特征仓库的最后一个交易日），收盘后重训，当天即可用它给 as_of 打分，下一个交易日开盘成交；
  train_end = 信号日往前数 embargo_days 个交易日（训练标签在信号日之前已全部实现）；
  [train_start, fit_end] 用于拟合，(fit_end, train_end] 是早停集（最后 valid_months 个月）。
每个种子一个模型文件；每日推理时把各模型的池内秩分位取平均，与实验里的种子集成同一口径。

用法：
  python -m pool5d retrain [--spec configs/production.yaml] [--as-of YYYY-MM-DD] [--n-jobs 10]
重训前先把特征仓库补到最新（python -m pool5d features build --start <当年 1 月 1 日>）。

产物：outputs/production/<as_of>/（model_seed<k>.joblib、bundle.json、feature_importance.csv）；
      outputs/production/CURRENT 记录线上使用的版本目录名，出问题可以把里面的日期改回上一版来回滚。
"""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from .config import CONFIG_DIR, Paths, load_config, load_paths, load_yaml
from .runner import Experiment

Log = Callable[[str], None]
CURRENT_FILE = "CURRENT"
DEFAULT_SPEC = CONFIG_DIR / "production.yaml"


def load_production_spec(path: Optional[Path | str] = None) -> tuple[dict, Experiment]:
    """读生产配置：experiment 段就是一个实验配置（与实验 yaml 里的写法相同），topk 是建议持仓数。"""
    path = Path(path or DEFAULT_SPEC)
    raw = load_yaml(path)
    if not raw.get("experiment"):
        raise ValueError(f"{path} 缺少 experiment 段")
    exp = Experiment.from_dict(raw["experiment"])
    if exp.model is None:
        raise ValueError(f"{path} 的 experiment 必须给出 model")
    return raw, exp


def store_last_date(paths: Paths, feature_set: str = "f158x") -> str:
    """特征仓库的最后一个交易日。"""
    from .features import LABEL_NAME, store_dir

    parts = sorted(store_dir(paths, feature_set).glob("year=*/part.parquet"))
    if not parts:
        raise FileNotFoundError(f"特征仓库为空：{store_dir(paths, feature_set)}，请先执行 python -m pool5d features build")
    df = pd.read_parquet(parts[-1], columns=[LABEL_NAME])
    return str(df.index.get_level_values("datetime").max().date())


def load_bundle(paths: Paths, bundle_dir: Optional[Path | str] = None) -> tuple[dict, Path]:
    """读线上模型包：默认取 CURRENT 指向的版本。"""
    from .models import BaseModel

    base = paths.production_dir
    if bundle_dir is None:
        cur = base / CURRENT_FILE
        if not cur.exists():
            raise FileNotFoundError(f"{base} 下还没有生产模型（缺少 {CURRENT_FILE}），请先执行 python -m pool5d retrain")
        bundle_dir = base / cur.read_text(encoding="utf-8").strip()
    bundle_dir = Path(bundle_dir)
    bundle = json.loads((bundle_dir / "bundle.json").read_text(encoding="utf-8"))
    bundle["_dir"] = str(bundle_dir)
    bundle["_models"] = [BaseModel.load(bundle_dir / name) for name in bundle["model_files"]]
    return bundle, bundle_dir


def retrain(paths: Paths, cfg: dict, exp: Experiment, as_of: Optional[str] = None, n_jobs: int = 4,
            log: Log = print) -> Path:
    """按实验配置训练 exp.seeds 里的每个种子，写出模型包，并把 CURRENT 指向它。返回模型包目录。"""
    from .bootstrap import init_qlib
    from .dataset import Panel, TradingCalendar
    from .models import make_model, model_window
    from .walkforward import final_segment

    init_qlib(paths, kernels=n_jobs)
    cal = TradingCalendar.load(paths.ext_dir)
    last = store_last_date(paths, exp.feature_set)
    as_of = str(pd.Timestamp(as_of or last).date())
    if last < as_of:
        raise RuntimeError(f"特征仓库只到 {last}，请先把特征补到 {as_of}")
    seg = final_segment(cal, as_of, exp.embargo_days, exp.valid_months)
    train_start = exp.train_start or cfg["splits"]["train_start"]
    window = model_window(exp.model)
    log(f"重训 {exp.name}：信号日 {as_of}（收盘后重训，当日起可用于打分，下一个交易日开盘成交）；"
        f"拟合 {train_start} ~ {seg.fit_end}，早停 {seg.fit_end} ~ {seg.train_end}；"
        f"训练域 {exp.universe}，特征 {exp.feature_set}，种子 {list(exp.seeds)}")
    t0 = time.time()
    panel = Panel.load(paths, train_start, seg.train_end, exp.universe, exp.feature_set, with_seq=window > 0)
    start = train_start
    if exp.rolling_years:
        start = max(start, (pd.Timestamp(seg.train_end) - pd.DateOffset(years=exp.rolling_years)).strftime("%Y-%m-%d"))
    X, y, w = panel.xy(panel.day_mask(start, seg.fit_end), exp.target, exp.day_step, exp.min_cross, exp.sample_weight, seq=window)
    Xv, yv, _ = panel.xy(panel.day_mask(seg.fit_end, seg.train_end, start_exclusive=True), exp.target, exp.day_step,
                         exp.min_cross, exp.sample_weight, seq=window)
    if len(y) == 0 or len(yv) == 0:
        raise RuntimeError(f"拟合集 {len(y)} 行 / 早停集 {len(yv)} 行为空，请确认特征仓库覆盖 {start} ~ {seg.train_end}")
    log(f"  面板 {len(panel):,} 行 × {len(panel.cols)} 特征（{time.time() - t0:.0f}s）；拟合 {len(y):,} 行，早停 {len(yv):,} 行")
    out = paths.production_dir / as_of
    out.mkdir(parents=True, exist_ok=True)
    files, infos, imports = [], {}, []
    for seed in exp.seeds:
        t1 = time.time()
        model = make_model({**exp.model, "target": exp.target}, seed=seed, n_jobs=n_jobs)
        model.fit(X, y, Xv, yv, w)
        name = f"model_seed{seed}.joblib"
        model.save(out / name)
        files.append(name)
        infos[str(seed)] = {**{k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in model.info.items()},
                            "fit_seconds": round(time.time() - t1, 1)}
        if model.feature_importance() is not None:
            imports.append(pd.Series(model.feature_importance(), index=panel.cols, name=f"seed{seed}"))
        log(f"  seed={seed}：{', '.join(f'{k}={v}' for k, v in infos[str(seed)].items() if k != 'n_train')}，"
            f"模型写入 {out / name}")
    bundle = {
        "name": exp.name, "created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "as_of": as_of, "pred_from": seg.pred_start,
        "train_start": start, "fit_end": seg.fit_end, "train_end": seg.train_end,
        "n_fit": int(len(y)), "n_valid": int(len(yv)),
        "experiment": exp.public(), "topk": int(exp.topk),
        "cols": list(panel.cols), "window": int(window), "seq_cols": list(panel.seq_cols),
        "model_files": files, "seeds": infos,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
    }
    for mod in ("lightgbm", "xgboost", "catboost", "torch", "sklearn"):
        try:
            bundle["versions"][mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001 - 没装的包不记
            pass
    (out / "bundle.json").write_text(json.dumps(bundle, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    if imports:
        pd.concat(imports, axis=1).sort_values(imports[0].name, ascending=False).to_csv(out / "feature_importance.csv",
                                                                                       encoding="utf-8-sig")
    cur = paths.production_dir / CURRENT_FILE
    tmp = cur.with_suffix(".tmp")
    tmp.write_text(as_of, encoding="utf-8")
    os.replace(tmp, cur)
    log(f"模型包：{out}；CURRENT -> {as_of}（共 {time.time() - t0:.0f}s）")
    return out


def main(args) -> int:
    cfg = load_config(getattr(args, "config", None))
    paths = load_paths(cfg)
    _raw, exp = load_production_spec(getattr(args, "spec", None))
    n_jobs = getattr(args, "n_jobs", None) or max(1, (os.cpu_count() or 2) - 2)
    retrain(paths, cfg, exp, as_of=getattr(args, "as_of", None), n_jobs=n_jobs)
    return 0
