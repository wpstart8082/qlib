"""特征与标签：Alpha158（qlib 自带）、池内上下文特征、标签，以及特征仓库的构建与读取。

特征集：
  f158   qlib Alpha158（158 个价格/量能形态特征，全部是比率，与前复权锚点无关）。
         数据集没有 $vwap，VWAP0 一项改用"未复权成交均价 / 未复权收盘价"。
  f158x  f158 + 每只股票自身的上下文特征（市值、换手、量比、距 MA60、动量、波动）
         + 池内截面排名特征（当日候选集内的排名，训练域与每日推理的股票池用同一套算法）。
标签：LABEL0 = Ref($open,-6)/Ref($open,-1)-1（T+1 开盘买入、持有 5 个交易日、T+6 开盘卖出的收益）。

特征仓库：按年分区的 parquet（data/pool5d/features/store/year=YYYY/part.parquet），
只保留 u3 域（非 ST、流通市值 > 30 亿、上市满 N 日）的行，并带上 in_pool / in_u2 标记。
训练时整块读进内存（dataset.Panel）；每日推理对当日股票池即时计算，两者用同一组表达式。
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

from .config import Paths, load_config, load_paths
from .data_ext import classify, read_instruments

Log = Callable[[str], None]
FEATURE_SETS = ("f158", "f158x")
LABEL_NAME = "LABEL0"
LABEL_EXPR = "Ref($open,-6)/Ref($open,-1)-1"
FLAGS = ("in_pool", "in_u2", "in_u3")

# 每只股票自身的上下文特征（不依赖股票池），全部是比率或与前复权无关的量
EXTRA_FIELDS: list[tuple[str, str]] = [
    ("X_LNMV", "Log($circ_mv)"),
    ("X_TURN", "$turnover_rate"),
    ("X_TURN5", "$turnover_rate/Ref(Mean($turnover_rate, 5), 1)"),
    ("X_TURN20", "$turnover_rate/Ref(Mean($turnover_rate, 20), 1)"),
    ("X_TURN60", "$turnover_rate/Ref(Mean($turnover_rate, 60), 1)"),
    ("X_VR", "$volume_ratio"),
    ("X_MA60DEV", "$close/Mean($close, 60)-1"),
    ("X_RET20", "$close/Ref($close, 20)-1"),
    ("X_RET60", "$close/Ref($close, 60)-1"),
    ("X_VOL20", "Std($close/Ref($close, 1)-1, 20)"),
    ("X_LNAMT", "Log($amount)"),
    ("X_AMT20", "$amount/Mean($amount, 20)"),
]
# 池内截面排名特征：(列名, 依赖的已有列)，按当日候选集内的分位排名（0~1）
CONTEXT_FIELDS: list[tuple[str, str]] = [
    ("P_RANK_RET5", "X_RET5"),
    ("P_RANK_RET20", "X_RET20"),
    ("P_RANK_TURN", "X_TURN"),
    ("P_RANK_VR", "X_VR"),
    ("P_RANK_LNMV", "X_LNMV"),
    ("P_RANK_LNAMT", "X_LNAMT"),
]
# 排名特征依赖的基础列（X_RET5 不在 EXTRA_FIELDS 里，单独补一列）
CONTEXT_BASE_FIELDS: list[tuple[str, str]] = [("X_RET5", "$close/Ref($close, 5)-1")]

# 序列模型（ALSTM / GRU）用的 20 个特征：qlib examples/benchmarks 的 ALSTM / GRU Alpha158 配置里的 FilterCol 列表
SEQ_FEATURES: tuple = ("RESI5", "WVMA5", "RSQR5", "KLEN", "RSQR10", "CORR5", "CORD5", "CORR10", "ROC60", "RESI10",
                       "VSTD5", "RSQR60", "CORR60", "WVMA60", "STD5", "RSQR20", "CORD60", "CORD10", "CORR20", "KLOW")


def alpha158_fields() -> tuple[list[str], list[str]]:
    """(列名, qlib 表达式)。数据集没有 $vwap 字段，VWAP0 改用"未复权成交均价 / 未复权收盘价"。

    本数据集 $amount（元）/ $volume（股）就是未复权成交均价，$close/$factor 是未复权收盘价，
    两者的比值与前复权锚点无关（实测 amount/volume 落在当日最低价与最高价之间）。
    """
    from qlib.contrib.data.loader import Alpha158DL

    exprs, names = Alpha158DL.get_feature_config()
    exprs, names = list(exprs), list(names)
    k = names.index("VWAP0")
    exprs[k] = f"($amount/($volume+1e-12))/($close/$factor)"
    return names, exprs


def feature_fields(feature_set: str = "f158x") -> tuple[list[str], list[str]]:
    """返回 (列名, qlib 表达式)。池内截面排名不在表达式里，由 add_context 在读取/推理时计算。"""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set 必须是 {FEATURE_SETS} 之一，收到 {feature_set!r}")
    names, exprs = alpha158_fields()
    if feature_set == "f158x":
        extra = CONTEXT_BASE_FIELDS + EXTRA_FIELDS
        names = names + [n for n, _ in extra]
        exprs = exprs + [e for _, e in extra]
    return list(names), list(exprs)


def context_names(feature_set: str = "f158x") -> list[str]:
    return [n for n, _ in CONTEXT_FIELDS] if feature_set == "f158x" else []


def feature_names(feature_set: str = "f158x") -> list[str]:
    names, _ = feature_fields(feature_set)
    return names + context_names(feature_set)


def universe_instruments(ext_dir: Path) -> list[str]:
    """沪深 A 股（不含北交所与指数）。"""
    return [i[0] for i in read_instruments(ext_dir) if classify(i[0]) == "stock"]


# ---------------------------------------------------------------- 即时计算


def compute_fields(instruments: Sequence[str], feature_set: str, start: str, end: str, with_label: bool = True,
                   extra_exprs: Sequence[str] = ()) -> pd.DataFrame:
    """用 qlib 表达式引擎即时计算特征（每日推理、一致性校验用）。返回扁平列名的 DataFrame。"""
    from qlib.data import D

    names, exprs = feature_fields(feature_set)
    cols = list(exprs)
    col_names = list(names)
    if with_label:
        cols.append(LABEL_EXPR)
        col_names.append(LABEL_NAME)
    for e in extra_exprs:
        cols.append(e)
        col_names.append(e)
    df = D.features(list(instruments), cols, start_time=start, end_time=end, freq="day")
    df.columns = col_names
    return df


def add_context(df: pd.DataFrame, group_cols: Optional[list[str]] = None) -> pd.DataFrame:
    """加池内截面排名特征：在每个交易日给定的候选集内按分位排名（0~1）。

    df 的行就是当日的候选集（训练域样本或当日股票池），所以直接按 datetime 分组排名。
    """
    out = df.copy()
    if out.empty:
        for n, _ in CONTEXT_FIELDS:
            out[n] = np.float32(np.nan)
        return out
    dt = out.index.get_level_values("datetime")
    for name, base in CONTEXT_FIELDS:
        if base not in out:
            raise KeyError(f"缺少排名特征依赖的列 {base}")
        r = out.groupby(dt, sort=False)[base].rank(pct=True)
        out[name] = r.astype(np.float32)
    return out


# ---------------------------------------------------------------- 特征仓库


def store_dir(paths: Paths, feature_set: str) -> Path:
    return paths.feature_dir / "store" / feature_set


def store_parts(paths: Paths, feature_set: str, start: str, end: str) -> list[Path]:
    base = store_dir(paths, feature_set)
    years = range(int(start[:4]), int(end[:4]) + 1)
    return [base / f"year={y}" / "part.parquet" for y in years]


def build_store(paths: Optional[Paths] = None, feature_set: str = "f158x", start: Optional[str] = None,
                end: Optional[str] = None, instruments: Optional[Sequence[str]] = None, kernels: Optional[int] = None,
                keep_flag: Optional[str] = "in_u3", log: Log = print) -> list[Path]:
    """按年计算特征并落盘。只保留 keep_flag 对应训练域的行（None 表示全保留，仅测试用），带上三个域的标记。

    起点默认取训练起点前一年的 10 月（特征最长回看 60 个交易日，留足窗口余量）。
    """
    from qlib.data import D

    from .bootstrap import init_qlib

    paths = paths or load_paths()
    cfg = load_config()
    start = start or f"{int(cfg['splits']['train_start'][:4]) - 1}-10-01"
    end = end or cfg["splits"]["test_end"]
    init_qlib(paths, kernels=kernels)
    insts = list(instruments) if instruments is not None else universe_instruments(paths.ext_dir)
    cal = [str(d.date()) for d in D.calendar(start_time=start, end_time=end, freq="day")]
    years = sorted({d[:4] for d in cal})
    written = []
    for y in years:
        y_start, y_end = max(cal[0], f"{y}-01-01"), min(cal[-1], f"{y}-12-31")
        df = compute_fields(insts, feature_set, y_start, y_end, with_label=True)
        flags = D.features(insts, [f"${f[3:]}" for f in FLAGS], start_time=y_start, end_time=y_end, freq="day")
        flags.columns = list(FLAGS)
        df = df.join(flags, how="left")
        n_all = len(df)
        n_pool = int((df["in_pool"] == 1).sum())
        if keep_flag is not None:
            df = df[df[keep_flag] == 1]
        df[list(FLAGS)] = df[list(FLAGS)].fillna(0).astype(np.int8)
        out = store_dir(paths, feature_set) / f"year={y}" / "part.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, index=True)
        written.append(out)
        log(f"  {y}: 全市场 {n_all:,} 行（池内 {n_pool:,}） -> 保留 {len(df):,} 行，写入 {out}")
    return written


def read_store(paths: Paths, start: str, end: str, feature_set: str = "f158x",
               columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """读取 [start, end] 的特征仓库（扁平列名，index = (instrument, datetime)）。

    f158 的列是 f158x 的子集：没有单独建 f158 仓库时，直接从 f158x 仓库按列读取（parquet 按列存，不多读数据）。
    columns 给定时只读这些列（外加三个训练域标记），序列模型取窗口特征时用，避免把整个仓库读进内存。
    """
    source = feature_set
    if feature_set != "f158x" and not store_dir(paths, feature_set).exists() and store_dir(paths, "f158x").exists():
        source = "f158x"
    parts = [p for p in store_parts(paths, source, start, end) if p.exists()]
    if not parts:
        raise FileNotFoundError(f"特征仓库为空：{store_dir(paths, source)}，请先执行 python -m pool5d features build")
    if columns is None:
        names, _ = feature_fields(feature_set)      # 池内排名特征不在仓库里，读取后由 add_context 计算
        cols = list(names) + [LABEL_NAME, *FLAGS]
    else:
        cols = [c for c in columns if c not in FLAGS] + list(FLAGS)
    df = pd.concat([pd.read_parquet(p, columns=cols) for p in parts])
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    dt = df.index.get_level_values("datetime")
    return df[(dt >= lo) & (dt <= hi)].sort_index()


def main(args) -> int:
    cfg = load_config(getattr(args, "config", None))
    paths = load_paths(cfg)
    print(f"构建特征仓库：{store_dir(paths, args.feature_set)}\n特征集：{args.feature_set}")
    written = build_store(paths, feature_set=args.feature_set, start=args.start, end=args.end, kernels=args.kernels)
    print(f"完成：{len(written)} 个年度分区")
    return 0
