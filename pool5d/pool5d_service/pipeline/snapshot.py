"""特征快照：用 qlib 表达式引擎给全市场预算当日的基础特征，按交易日落盘。

快照就是命令行 predict 的 live_features 对"全体沪深 A 股"算出来的那张表（171 个基础特征 + 几列
明细），去掉了当日没有行情的行。基础特征全是单只股票自己的时序表达式，与参与计算的股票集合无关，
所以请求时从快照里取 U2 ∪ 清单 的子集，再走同一套 add_context / score_day / build_output，
结果与命令行即时计算相同。截面排名特征（P_RANK_*）依赖候选集，不进快照。

每个交易日两个文件：
  snapshots/<日期>.parquet   index = instrument，列 = 特征 + 明细
  snapshots/<日期>.json      当日 U2 与股票池名单、行数、构建时间
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from pool5d.config import Paths
from pool5d.data_ext import classify, read_bin, read_instruments

from .tushare_raw import write_parquet_atomic

Log = Callable[[str], None]

# 明细列：(qlib 表达式, 列名)。close / pct_chg / ret5 / ret3 / amt20 / circ_mv 对应 build_output 的 DETAIL_COLS
EXTRA: list[tuple[str, str]] = [
    ("$close", "close"),
    ("$open", "open"),
    ("$amount", "amount"),
    ("$circ_mv", "circ_mv"),
    ("$close/Ref($close,1)-1", "pct_chg"),
    ("$close/Ref($close,3)-1", "ret3"),
    ("Mean($amount,20)", "amt20"),
]
# 与 predict.live_features 相同：表达式最长回看 60 个交易日，多算 150 个自然日足够
LOOKBACK_DAYS = 150
CHUNK = 1200          # 每次计算的股票数，限制内存峰值


def complete_from(calendar: list[str], window_start: str) -> str:
    """第一个"回看完整"的交易日：距窗口起点满 LOOKBACK_DAYS 个自然日。此前的日期特征不全，不出快照。"""
    limit = (pd.Timestamp(window_start) + pd.Timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%d")
    return next((d for d in calendar if d >= limit), calendar[-1])


def days_to_build(calendar: list[str], window_start: str, recompute_days: int, keep_days: int,
                  snapshots_dir: Path) -> list[str]:
    """要生成快照的交易日：回看完整的日期里，最近 recompute_days 个 + 还没有快照文件的。"""
    if not calendar:
        return []
    first = max(complete_from(calendar, window_start), calendar[-min(keep_days, len(calendar))])
    return [d for i, d in enumerate(calendar) if d >= first
            and (i >= len(calendar) - recompute_days or not (snapshots_dir / f"{d}.parquet").exists())]


def load_snapshot_frame(paths: Paths, feature_set: str, days: list[str], workers: int, log: Log = print) -> dict[str, pd.DataFrame]:
    """初始化 qlib 并计算 days 里各交易日的全市场特征。paths 是 pool5d.config.Paths（ext_dir = 数据集目录）。"""
    from pool5d.bootstrap import init_qlib
    from pool5d.features import compute_fields, universe_instruments

    init_qlib(paths, kernels=workers)
    insts = universe_instruments(paths.ext_dir)
    start = (pd.Timestamp(days[0]) - pd.Timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%d")
    end = days[-1]
    wanted = [pd.Timestamp(d) for d in days]
    by_day: dict[str, list[pd.DataFrame]] = {d.strftime("%Y-%m-%d"): [] for d in wanted}
    exprs = [e for e, _ in EXTRA]
    log(f"  计算特征快照：{len(insts)} 只股票，{start} ~ {end}，{len(days)} 个交易日，{workers} 进程")
    t0 = time.time()
    for i in range(0, len(insts), CHUNK):
        chunk = insts[i:i + CHUNK]
        df = compute_fields(chunk, feature_set, start, end, with_label=False, extra_exprs=exprs)
        df = df.rename(columns=dict(zip(exprs, [n for _, n in EXTRA])))
        df = df[~np.isnan(df["close"].to_numpy(dtype=np.float64))]        # 当日没有行情的行用不到
        dt = df.index.get_level_values("datetime")
        for d in wanted:
            part = df[dt == d]
            if len(part):
                by_day[d.strftime("%Y-%m-%d")].append(part)
        log(f"  特征计算 {min(i + CHUNK, len(insts))}/{len(insts)}，{time.time() - t0:.0f}s")
    out = {}
    for d, parts in by_day.items():
        out[d] = pd.concat(parts).sort_index() if parts else pd.DataFrame()
    return out


def flags_on_day(dataset_dir: Path, calendar: list[str], day: str, name: str) -> list[str]:
    """某个交易日某个域（u2 / u3 / pool）里的股票，直接读 bin。"""
    k = calendar.index(day)
    out = []
    for inst, _s, _e in read_instruments(dataset_dir):
        if classify(inst) != "stock":
            continue
        p = dataset_dir / "features" / inst.lower() / f"{name}.day.bin"
        if not p.exists():
            continue
        start, arr = read_bin(p)
        if start <= k < start + len(arr) and arr[k - start] == 1:
            out.append(inst)
    return out


def write_snapshots(frames: dict[str, pd.DataFrame], layout, dataset_dir: Path, calendar: list[str], feature_set: str,
                    keep_days: int, log: Log = print) -> list[dict]:
    """落盘快照与名单，顺带裁掉过期的。"""
    layout.snapshots_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for day, df in frames.items():
        if df.empty:
            log(f"  [警告] {day} 没有任何有行情的股票，跳过快照")
            continue
        out = df.copy()
        out.index = pd.Index(out.index.get_level_values("instrument"), name="instrument")
        out = out.sort_index()
        write_parquet_atomic(out.reset_index(), layout.snapshots_dir / f"{day}.parquet")
        u2 = flags_on_day(dataset_dir, calendar, day, "u2")
        u3 = flags_on_day(dataset_dir, calendar, day, "u3")
        pool = flags_on_day(dataset_dir, calendar, day, "pool")
        meta = {
            "date": day, "u2_size": len(u2), "pool_size": len(pool), "n_rows": int(len(out)),
            "u2": u2, "u3": u3, "pool": pool, "feature_set": feature_set, "dataset": dataset_dir.name,
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        write_json_atomic(meta, layout.snapshots_dir / f"{day}.json")
        written.append({"date": day, "n_rows": len(out), "u2_size": len(u2), "pool_size": len(pool)})
        log(f"  快照 {day}：{len(out)} 行，U2 {len(u2)} 只，股票池 {len(pool)} 只")
    prune_snapshots(layout.snapshots_dir, keep_days)
    return written


def prune_snapshots(snapshots_dir: Path, keep_days: int) -> int:
    """只保留最近 keep_days 个交易日的快照文件。"""
    files = sorted(snapshots_dir.glob("*.parquet"))
    removed = 0
    for p in files[:max(len(files) - keep_days, 0)]:
        p.unlink(missing_ok=True)
        p.with_suffix(".json").unlink(missing_ok=True)
        removed += 1
    return removed


def write_json_atomic(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
