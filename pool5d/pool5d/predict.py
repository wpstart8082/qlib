"""每日推理：对给定股票池打分，输出未来 5 日收益的池内排名。

T 日收盘后运行；分数用于 T+1 开盘买入、持有 5 个交易日（与标签 LABEL0 的口径一致）。

用法：
  python -m pool5d predict                        # 交易日历的最后一个交易日；股票池由本工具按同一口径计算
  python -m pool5d predict --date 2026-12-10
  python -m pool5d predict --pool-file pool.csv   # 外部股票池；代码列接受 600519.SH / SH600519 / 600519

前提：行情与扩展字段已更新到该交易日（流通市值、ST、涨跌停价、股票池标记），且已执行过 python -m pool5d retrain。
特征是即时计算的（与特征仓库同一组表达式），不依赖特征仓库。

输出：outputs/scores/score_YYYYMMDD.csv —— 排名、代码、分数、池内分位、入池条件明细、是否建议持有。
模型训练域不是股票池（u2 / u3）时，池内排名特征按训练域当日样本计算，与评估时的口径一致。
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

from .config import Paths, load_config, load_paths
from .data_ext import inst_to_ts, read_calendar, ts_to_inst

Log = Callable[[str], None]
DETAIL_COLS = ("close", "pct_chg", "ret5", "ret3", "amt20", "circ_mv")
CODE_COLUMNS = ("code", "ts_code", "inst", "instrument", "symbol", "代码", "股票代码")


def to_inst(code) -> str:
    """'600519.SH' / 'SH600519' / '600519' -> 'SH600519'。"""
    c = str(code).strip().upper()
    if c.startswith(("SH", "SZ", "BJ")):
        return c
    if "." in c:
        return ts_to_inst(c)
    if len(c) != 6 or not c.isdigit():
        raise ValueError(f"无法识别的股票代码 {code!r}")
    if c.startswith("6"):
        return f"SH{c}"
    if c.startswith(("4", "8")) or c.startswith("92"):
        return f"BJ{c}"
    return f"SZ{c}"


def read_pool_file(path: Path | str) -> list[str]:
    """读外部股票池清单（csv / xlsx / 文本）：取名为 code / ts_code / inst / 代码 的列，没有就取第一列。"""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".csv", ".txt"):
        df = pd.read_csv(path, dtype=str, sep=None, engine="python")
    elif suffix in (".xlsx", ".xls"):
        df = pd.read_excel(path, dtype=str)
    else:
        raise ValueError(f"不支持的股票池文件类型 {suffix!r}（支持 csv / xlsx）")
    col = next((c for c in df.columns if str(c).strip().lower() in CODE_COLUMNS), df.columns[0])
    codes = [to_inst(c) for c in df[col].dropna() if str(c).strip()]
    return list(dict.fromkeys(codes))


def live_features(insts: Sequence[str], feature_set: str, date: str, window: int = 0, lookback_days: int = 150,
                  context: Optional[Sequence[str]] = None):
    """即时计算 date 当天的特征，返回 (当日特征表, 序列窗口或 None, 当日没有行情的代码)。

    当日特征表的 index = (datetime, instrument)，只含 insts 里当日有行情的股票，已含截面排名特征和一列 close。
    context 是排名特征的候选集（None 表示就是 insts 自己）：训练域为 u2 / u3 的模型，排名要在训练域内算。
    多算 lookback_days 个自然日：表达式最长回看 60 个交易日，序列模型再往前取 window 天。
    """
    from .features import SEQ_FEATURES, add_context, compute_fields

    insts = list(dict.fromkeys(insts))
    compute = insts if context is None else sorted(set(context) | set(insts))
    start = (pd.Timestamp(date) - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    df = compute_fields(compute, feature_set, start, date, with_label=False, extra_exprs=["$close"])
    df = df.rename(columns={"$close": "close"}).swaplevel().sort_index()      # (datetime, instrument)
    day = df.xs(pd.Timestamp(date), level="datetime", drop_level=False)
    traded = ~np.isnan(day["close"].to_numpy(dtype=float))
    missing = sorted(set(insts) - set(day.index[traded].get_level_values("instrument")))
    day = add_context(day[traded])
    if context is not None:
        day = day[day.index.get_level_values("instrument").isin(insts)]
    X = None
    if window > 0:
        from .dataset import fill_missing_days

        full = df[list(SEQ_FEATURES)].unstack("instrument")                # [datetime, (特征, 股票)]
        n_inst = full.shape[1] // len(SEQ_FEATURES)
        if list(full.columns.get_level_values(0)[::n_inst]) != list(SEQ_FEATURES):
            raise RuntimeError("序列特征的列顺序与预期不符")
        seq = full.to_numpy(dtype=np.float32).reshape(len(full.index), len(SEQ_FEATURES), n_inst).transpose(0, 2, 1)
        seq = fill_missing_days(seq)                                        # [天数, 股票, 特征]
        pos = {c: i for i, c in enumerate(full.columns.get_level_values(1)[:n_inst])}
        order = list(day.index.get_level_values("instrument"))
        last = min(window, len(full.index))
        X = np.full((len(order), window, len(SEQ_FEATURES)), np.nan, dtype=np.float32)
        X[:, window - last:] = seq[len(seq) - last:][:, [pos[c] for c in order]].transpose(1, 0, 2)
    return day, X, missing


def score_day(bundle: dict, day: pd.DataFrame, Xwin: Optional[np.ndarray]) -> pd.Series:
    """各模型打分：单模型用原始分数，多模型（种子集成）先换成池内秩分位再平均（与实验里的集成同一口径）。"""
    per = []
    for model in bundle["_models"]:
        if Xwin is not None:
            X = Xwin
        else:
            lacking = [c for c in bundle["cols"] if c not in day.columns]
            if lacking:
                raise KeyError(f"模型需要的特征缺失：{lacking[:5]}，请确认特征集 {bundle['experiment'].get('feature_set')!r} 的字段都能计算")
            X = day[bundle["cols"]].to_numpy(dtype=np.float32)
        per.append(pd.Series(model.predict(X), index=day.index))
    if len(per) == 1:
        return per[0].rename("score")
    return pd.concat([s.rank(pct=True) for s in per], axis=1).mean(axis=1).rename("score")


def build_output(score: pd.Series, detail: Optional[pd.DataFrame] = None, topk: int = 10) -> pd.DataFrame:
    """排名表：按分数从高到低，pool_pct 是池内分位（1 = 最高），suggest_hold 是建议持仓。"""
    insts = list(score.index.get_level_values("instrument"))
    out = pd.DataFrame({"inst": insts, "ts_code": [inst_to_ts(i) for i in insts], "score": score.to_numpy(dtype=float)})
    if detail is not None and len(detail):
        d = detail.copy()
        d["inst"] = d["inst"].map(to_inst) if "inst" in d else np.nan
        d = d.set_index("inst")[[c for c in DETAIL_COLS if c in d and c not in out.columns]]
        out = out.join(d, on="inst")
        for raw, yi in (("amt20", "amt20_yi"), ("circ_mv", "circ_mv_yi")):      # 元 -> 亿元
            if raw in out:
                out[yi] = out.pop(raw) / 1e8
    out = out.sort_values("score", ascending=False, kind="mergesort").reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    out["pool_pct"] = 1.0 - (out["rank"] - 1) / max(len(out) - 1, 1)
    out["suggest_hold"] = out["rank"] <= topk
    return out


def main(args) -> int:
    cfg = load_config(getattr(args, "config", None))
    paths = load_paths(cfg)
    from qlib.data import D

    from .bootstrap import init_qlib

    init_qlib(paths, kernels=getattr(args, "n_jobs", None) or 4)
    cal = read_calendar(paths.ext_dir)
    date = str(pd.Timestamp(args.date or cal[-1]).date())
    if date not in set(cal):
        raise SystemExit(f"{date} 不是交易日（日历最后一天是 {cal[-1]}）")
    today = pd.Timestamp.today().normalize()
    if pd.Timestamp(date) < today - pd.Timedelta(days=7):
        print(f"[提示] 打分日 {date} 距今天（{today.date()}）已超过一周：基础数据集可能还没有更新到最新交易日")
    bench = cfg["backtest"].get("benchmark", "SH000300")
    quote = D.features([bench], ["$close"], start_time=date, end_time=date, freq="day")
    if quote.empty or bool(np.isnan(quote.iloc[0, 0])):
        raise SystemExit(f"{date} 的行情还没有入库，请先更新基础数据集并执行 python -m pool5d data-ext sync")
    from .retrain import load_bundle

    bundle, bundle_dir = load_bundle(paths, getattr(args, "bundle", None))
    topk = getattr(args, "topk", None) or int(bundle["topk"])
    universe = bundle["experiment"].get("universe", "u1")
    from .data_ext import day_status, readiness_message

    note = readiness_message(day_status(paths.ext_dir, date), date)
    if note:
        # 外部股票池 + 不依赖扩展字段的模型还能打分，所以只提示；自动建池时股票池会整体为空，直接退出
        if not getattr(args, "pool_file", None):
            raise SystemExit(f"[数据未就绪] {note}")
        print(f"[警告] {note}")

    detail = None
    if getattr(args, "pool_file", None):
        insts = read_pool_file(args.pool_file)
    else:
        from .pool import PoolParams, pool_on_date

        detail = pool_on_date(paths.ext_dir, date, PoolParams.from_yaml())
        insts = detail["inst"].tolist()
    print(f"打分日 {date}；模型包 {bundle_dir}（{bundle['name']}，训练到 {bundle['train_end']}，"
          f"{len(bundle['model_files'])} 个模型）；股票池 {len(insts)} 只；建议持仓 {topk} 只")
    if not insts:
        print("当日没有入池股票，不生成打分文件。")
        return 0
    context = None
    if universe != "u1":
        from .features import universe_instruments

        flag = {"u2": "$u2", "u3": "$u3"}[universe]
        f = D.features(universe_instruments(paths.ext_dir), [flag], start_time=date, end_time=date, freq="day")
        context = [i for i, v in zip(f.index.get_level_values("instrument"), f[flag].to_numpy()) if v == 1]
        print(f"模型训练域是 {universe}：排名特征在当日 {len(context)} 只训练域股票内计算")
    day, Xwin, missing = live_features(insts, bundle["experiment"]["feature_set"], date, window=int(bundle["window"]),
                                       context=context)
    if missing:
        print(f"[提示] {len(missing)} 只当日没有行情（停牌或代码不在数据集里），已跳过：{[inst_to_ts(i) for i in missing[:20]]}")
    if day.empty:
        raise SystemExit("股票池里没有可打分的股票")
    out = build_output(score_day(bundle, day, Xwin), detail, topk)
    out_dir = Path(args.out_dir) if getattr(args, "out_dir", None) else paths.scores_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"score_{date.replace('-', '')}.csv"
    out.to_csv(path, index=False, encoding="utf-8-sig")
    show = ["rank", "ts_code", "score", "pool_pct"] + [c for c in out.columns if c not in ("rank", "inst", "ts_code", "score", "pool_pct")]
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.max_rows", 60):
        print(out[show].head(max(topk, 20)).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"打分结果：{path}")
    return 0
