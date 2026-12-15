"""扩展数据补齐：Tushare 官方接口 → 扩展字段 bin（与基础数据集同一日历对齐）。

基础数据集只有 open/high/low/close/volume/amount/factor 七个字段，而股票池条件
（流通市值、非 ST）和真实回测（涨跌停价）还依赖三类数据。本模块负责：

  probe   每个接口各调 1 次，确认权限、返回行数与字段（不打印 token）
  fetch   按交易日补采 daily_basic / stk_limit；按日期窗口补采 stock_st（namechange 备选）
  build   镜像基础数据集到 qlib_ext，并把补采结果写成扩展字段 bin
  sync    日常更新：镜像新基础数据集 + 只补采新增交易日 + 重建扩展字段 bin
  report  扩展字段覆盖率（按年），即 Phase 0 闸口的检查项

扩展字段（features/<inst>/<field>.day.bin，日历索引与 close.day.bin 完全对齐）：
  circ_mv 流通市值（元）      total_mv 总市值（元）     turnover_rate 换手率（%）
  is_st   ST 标记（1/0/NaN，NaN 表示该日期不在 ST 数据覆盖范围内）
  up_limit / down_limit 涨跌停价（未复权原始价）—— 回测里用 $open/$factor 与之比较
  另带 turnover_rate_f / volume_ratio / pe_ttm / pb / ps_ttm，供后续特征工程使用

基础数据集目录全程只读。
"""

from __future__ import annotations

import argparse
import filecmp
import json
import re
import shutil
import time
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

from .config import Paths, load_config, load_paths
from .tushare_api import TushareClient, TushareError, TusharePermissionError, make_client

Log = Callable[[str], None]

# 只镜像这三类内容；基础数据集的 features 下只有 7 个行情字段
MIRROR_SUBDIRS = ("calendars", "instruments", "features")
STOCK_PREFIXES = (("SH", "60"), ("SH", "68"), ("SZ", "00"), ("SZ", "30"))

DAILY_BASIC_NUMERIC = [
    "turnover_rate", "turnover_rate_f", "volume_ratio",
    "pe_ttm", "pb", "ps_ttm",
    "total_share", "float_share", "free_share",
    "total_mv", "circ_mv",
]
DAILY_BASIC_FIELDS = ["ts_code", "trade_date"] + DAILY_BASIC_NUMERIC
STK_LIMIT_FIELDS = ["ts_code", "trade_date", "pre_close", "up_limit", "down_limit"]
STOCK_ST_FIELDS = ["ts_code", "name", "trade_date", "type"]
NAMECHANGE_FIELDS = ["ts_code", "name", "start_date", "end_date", "ann_date", "change_reason"]

# 官方文档给出的单次行数上限；返回行数接近上限的日期要做缺口检测，防止被静默截断
ROW_CAP = {"daily_basic": 6000, "stk_limit": 5800, "stock_st": 1000}

# 写入 bin 的字段：(表名, 列名, bin 字段名, 缩放)
BIN_FIELDS = [
    ("daily_basic", "circ_mv", "circ_mv", 1.0e4),        # 万元 -> 元
    ("daily_basic", "total_mv", "total_mv", 1.0e4),
    ("daily_basic", "turnover_rate", "turnover_rate", 1.0),
    ("daily_basic", "turnover_rate_f", "turnover_rate_f", 1.0),
    ("daily_basic", "volume_ratio", "volume_ratio", 1.0),
    ("daily_basic", "pe_ttm", "pe_ttm", 1.0),
    ("daily_basic", "pb", "pb", 1.0),
    ("daily_basic", "ps_ttm", "ps_ttm", 1.0),
    ("stk_limit", "up_limit", "up_limit", 1.0),
    ("stk_limit", "down_limit", "down_limit", 1.0),
]
OPTIONAL_FIELDS = ["turnover_rate_f", "volume_ratio", "pe_ttm", "pb", "ps_ttm"]
# Phase 0 闸口要求 2012 年后加权覆盖率 >= 98% 的字段
GATE_FIELDS = ["circ_mv", "total_mv", "turnover_rate", "is_st", "up_limit", "down_limit"]


# ---------------------------------------------------------------- 基础工具

def ts_to_inst(ts_code: str) -> str:
    """'600519.SH' -> 'SH600519'。"""
    code, _, mkt = str(ts_code).partition(".")
    return f"{mkt.upper()}{code}"


def inst_to_ts(inst: str) -> str:
    """'SH600519' -> '600519.SH'。"""
    return f"{inst[2:]}.{inst[:2].upper()}"


def classify(inst: str) -> str:
    """'stock' 沪深 A 股 / 'bj' 北交所 / 'index' 指数。"""
    mkt, code = inst[:2].upper(), inst[2:]
    if (mkt, code[:2]) in STOCK_PREFIXES:
        return "stock"
    if mkt == "BJ":
        return "bj"
    return "index"


def read_calendar(qlib_dir: Path) -> list[str]:
    lines = (qlib_dir / "calendars" / "day.txt").read_text(encoding="utf-8").splitlines()
    return [x.strip() for x in lines if x.strip()]


def read_instruments(qlib_dir: Path) -> list[tuple[str, str, str]]:
    rows = []
    for line in (qlib_dir / "instruments" / "all.txt").read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("\t")
        if len(parts) == 3:
            rows.append((parts[0].upper(), parts[1], parts[2]))
    return rows


def read_bin(path: Path) -> tuple[int, np.ndarray]:
    """读 Qlib bin：第 1 个 float32 是日历起始下标，其后是逐日取值。"""
    raw = np.fromfile(path, dtype="<f4")
    return int(raw[0]), raw[1:]


def write_bin(path: Path, start: int, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.hstack([np.asarray([start], dtype="<f4"), np.asarray(values, dtype="<f4")]).tofile(path)


def _copy_if_changed(src, dst) -> Path:
    src, dst = Path(src), Path(dst)
    if not dst.exists() or dst.stat().st_size != src.stat().st_size or not filecmp.cmp(src, dst, shallow=False):
        shutil.copy2(src, dst)
    return dst


def mirror_base(base_dir: Path, ext_dir: Path, log: Log = print) -> int:
    """把基础数据集的日历、标的表、行情字段复制到扩展目录（只复制有变化的文件）。"""
    base_dir, ext_dir = Path(base_dir).resolve(), Path(ext_dir).resolve()
    if base_dir == ext_dir or base_dir in ext_dir.parents:
        raise ValueError(f"扩展目录不能等于或位于基础数据集内部：base={base_dir} ext={ext_dir}")
    for sub in MIRROR_SUBDIRS:
        if not (base_dir / sub).is_dir():
            raise FileNotFoundError(f"基础数据集缺少目录：{base_dir / sub}")
        ext_dir.joinpath(sub).mkdir(parents=True, exist_ok=True)
        shutil.copytree(base_dir / sub, ext_dir / sub, dirs_exist_ok=True, copy_function=_copy_if_changed)
        filecmp.clear_cache()
    n_files = sum(1 for _ in (ext_dir / "features").glob("*/*.bin"))
    log(f"  镜像完成：{ext_dir}（features 下共 {n_files} 个 bin，含扩展字段）")
    return n_files


def _load_parts(part_dir: Path, pattern: str) -> pd.DataFrame:
    frames = [pd.read_parquet(p) for p in sorted(Path(part_dir).glob(pattern))]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------------------------------------------------------------- 权限探测

def cmd_probe(cfg: dict, paths: Paths, date: Optional[str] = None, log: Log = print) -> dict:
    """每个接口各调 1 次。结果只含权限状态、行数、字段，不含 token。"""
    day = (date or read_calendar(paths.base_dir)[-1]).replace("-", "")
    client = make_client(cfg, log=log)
    probes = [
        ("daily_basic", DAILY_BASIC_FIELDS, {"trade_date": day}),
        ("stk_limit", STK_LIMIT_FIELDS, {"trade_date": day}),
        ("stock_st", STOCK_ST_FIELDS, {"trade_date": day}),
        ("namechange", NAMECHANGE_FIELDS, {"ts_code": "600519.SH"}),
    ]
    results: dict = {"probe_date": day, "checked_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    log(f"Tushare 权限探测（trade_date={day}）：")
    for name, fields, params in probes:
        try:
            df = client.query(name, fields, **params)
            results[name] = {"ok": True, "rows": int(len(df)), "columns": [str(c) for c in df.columns]}
            log(f"  [OK]   {name:<11s} rows={len(df):<5d} cols={list(df.columns)}")
        except TusharePermissionError as e:
            results[name] = {"ok": False, "reason": "permission", "code": e.code, "msg": e.msg}
            log(f"  [DENY] {name:<11s} 无权限：{e.msg}")
        except TushareError as e:
            results[name] = {"ok": False, "reason": "error", "code": e.code, "msg": e.msg}
            log(f"  [FAIL] {name:<11s} {e.msg}")
    out = paths.data_report_dir / "tushare_probe.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"  已写入 {out}")
    return results


# ---------------------------------------------------------------- 补采

def dates_from_calendar(qlib_dir: Path, start: str) -> list[str]:
    """日历里 >= start 的交易日，格式 YYYYMMDD。"""
    start = start.replace("-", "")
    return [d.replace("-", "") for d in read_calendar(qlib_dir) if d.replace("-", "") >= start]


def fetch_by_date(
    client: TushareClient,
    api_name: str,
    fields: Sequence[str],
    numeric: Sequence[str],
    dates: Sequence[str],
    part_dir: Path,
    days_per_part: int = 50,
    log: Log = print,
) -> pd.DataFrame:
    """按 trade_date 逐日拉取；每 days_per_part 天落一个 parquet，可断点续传。"""
    part_dir.mkdir(parents=True, exist_ok=True)
    frames = [pd.read_parquet(p) for p in sorted(part_dir.glob("part_*.parquet"))]
    done: set[str] = set()
    for f in frames:
        done.update(f["trade_date"].astype(str).unique())
    todo = [d for d in dates if d not in done]
    log(f"[{api_name}] 共 {len(dates)} 个交易日，已完成 {len(dates) - len(todo)}，待补 {len(todo)}")
    if todo:
        t0 = time.time()
        n_rows = n_empty = 0
        buf: list[pd.DataFrame] = []
        last_row_day = ""        # 最近一个返回了数据的交易日；分片文件用它的日期命名（断点续传的依据）
        for i, day in enumerate(todo):
            df = client.query(api_name, fields, trade_date=day)
            if len(df):
                df["trade_date"] = df["trade_date"].astype(str)
                for c in numeric:
                    df[c] = pd.to_numeric(df[c], errors="coerce")
                buf.append(df)
                n_rows += len(df)
                last_row_day = day
            else:
                n_empty += 1
            if buf and (len(buf) >= days_per_part or i == len(todo) - 1):
                # 空返回的交易日不算完成（多半是当日数据还没发布），下次补采会重试，所以不写空分片
                pd.concat(buf, ignore_index=True).to_parquet(part_dir / f"part_{int(last_row_day)}_{i + 1:05d}.parquet", index=False)
                buf = []
            if (i + 1) % 200 == 0 or i == len(todo) - 1:
                rate = (i + 1) / max(time.time() - t0, 1e-9) * 60
                log(f"  [{api_name}] {i + 1}/{len(todo)} 天，{n_rows} 行，空返回 {n_empty}，"
                    f"{rate:.0f} 次/分，剩余约 {(len(todo) - i - 1) / max(rate, 1e-9):.0f} 分钟")
    return _load_parts(part_dir, "part_*.parquet")


def fetch_stock_st(
    client: TushareClient,
    dates: Sequence[str],
    part_dir: Path,
    window: int = 4,
    log: Log = print,
) -> pd.DataFrame:
    """按日期窗口拉 ST 名单；单次返回达到行数上限就缩小窗口，避免被静默截断。

    实测 2026 年每天约 200 只 ST、上限 1000 行，窗口必须 <= 4 个交易日；
    按 ts_code 查同样会被截断（长期 ST 股超过 1000 行），所以只能按日期窗口。
    窗口宽度会沿用上一次成功的值，行数偏少时逐步放宽。
    """
    cap = ROW_CAP["stock_st"]
    part_dir.mkdir(parents=True, exist_ok=True)
    pos = {d: k for k, d in enumerate(dates)}
    covered = np.zeros(len(dates), dtype=bool)
    for p in sorted(part_dir.glob("st_*.parquet")):
        _, s, e = p.stem.split("_")
        if s in pos and e in pos:
            covered[pos[s] : pos[e] + 1] = True
    todo = [d for d, ok in zip(dates, covered) if not ok]
    log(f"[stock_st] 共 {len(dates)} 个交易日，已覆盖 {len(dates) - len(todo)}，待补 {len(todo)}")
    i = n_calls = n_short = 0
    w_ok = window
    t0 = time.time()
    while i < len(todo):
        w = w_ok
        while True:
            j = min(i + w, len(todo)) - 1
            df = client.query("stock_st", STOCK_ST_FIELDS, start_date=todo[i], end_date=todo[j])
            n_calls += 1
            if len(df) >= cap and j > i:
                w = max(1, (j - i + 1) // 2)
                w_ok = w
                continue
            break
        df["trade_date"] = df["trade_date"].astype(str)
        present = [k for k in range(i, j + 1) if todo[k] in set(df["trade_date"])]
        if not present:
            # 2010 年以来任一交易日都有 ST 股，返回里没有本窗口的日期只可能是当日数据还没发布。
            # 不写分片（写了就会被当成已覆盖，这一天的 is_st 会一直是空值，股票池整体为空），留到下次同步重试
            log(f"  [stock_st] {todo[i]} ~ {todo[j]} 没有数据（当日数据可能还没发布），留待下次同步重试")
            break
        end = present[-1]        # 只记到实际有数据的那一天：窗口末尾的交易日可能还没发布，记上去就会被当成已覆盖
        if len(present) < j - i + 1:
            n_short += 1         # 窗口内有交易日没返回，记录下来供覆盖率报告排查
        df = df[df["trade_date"].isin({todo[k] for k in present})]
        df.to_parquet(part_dir / f"st_{todo[i]}_{todo[end]}.parquet", index=False)
        if len(df) < cap // 2:
            w_ok = min(w_ok + 1, window)
        i = end + 1
        if n_calls % 100 == 0 or i >= len(todo):
            log(f"  [stock_st] 覆盖到 {todo[end]}（{i}/{len(todo)} 天），窗口 {w} 天，{n_calls} 次调用，"
                f"缺日窗口 {n_short}，{time.time() - t0:.0f}s")
    return _load_parts(part_dir, "st_*.parquet")


def fetch_namechange(client: TushareClient, insts: Sequence[str], part_dir: Path, log: Log = print) -> pd.DataFrame:
    """备选：逐只股票拉历史名称变更，供从简称推导 ST 区间（约 5600 次调用）。"""
    part_dir.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    for p in sorted(part_dir.glob("part_*.parquet")):
        done.update(pd.read_parquet(p, columns=["ts_code"])["ts_code"].astype(str))
    todo = [inst_to_ts(i) for i in insts if inst_to_ts(i) not in done]
    log(f"[namechange] 共 {len(insts)} 只，已完成 {len(insts) - len(todo)}，待补 {len(todo)}")
    buf, n = [], 0
    for k, code in enumerate(todo):
        df = client.query("namechange", NAMECHANGE_FIELDS, ts_code=code)
        if len(df):
            buf.append(df)
        n += 1
        if n >= 500 or k == len(todo) - 1:
            pd.concat(buf, ignore_index=True).to_parquet(part_dir / f"part_{code}_{n:05d}.parquet", index=False)
            buf, n = [], 0
        if (k + 1) % 500 == 0:
            log(f"  [namechange] {k + 1}/{len(todo)}")
    return _load_parts(part_dir, "part_*.parquet")


def traded_pairs(qlib_dir: Path, min_idx: int) -> tuple[np.ndarray, np.ndarray]:
    """沪深 A 股里"有成交的 (股票下标, 日历下标)"对，按日历下标排序。"""
    insts = [i[0] for i in read_instruments(qlib_dir) if classify(i[0]) == "stock"]
    ks, ii = [], []
    for k, inst in enumerate(insts):
        f = qlib_dir / "features" / inst.lower() / "close.day.bin"
        if not f.exists():
            continue
        start, close = read_bin(f)
        pos = np.flatnonzero(~np.isnan(close)) + start
        pos = pos[pos >= min_idx]
        ks.append(pos)
        ii.append(np.full(len(pos), k))
    inst_arr = np.array(insts)
    if not ks:
        return inst_arr, np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    ks, ii = np.concatenate(ks), np.concatenate(ii)
    order = np.argsort(ks, kind="stable")
    return inst_arr, ks[order], ii[order]


def fill_date_gaps(
    client: TushareClient,
    api_name: str,
    fields: Sequence[str],
    numeric: Sequence[str],
    table: pd.DataFrame,
    part_dir: Path,
    qlib_dir: Path,
    log: Log = print,
) -> pd.DataFrame:
    """对返回行数接近上限的日期做缺口检测，缺的股票按 ts_code 单独补。"""
    cap = ROW_CAP[api_name]
    sizes = table.groupby("trade_date").size()
    capped = sorted(d for d, n in sizes.items() if n >= cap - 50)
    if not capped:
        return table
    log(f"[{api_name}] 有 {len(capped)} 个交易日的返回行数接近上限 {cap}，做缺口检测")
    cal = read_calendar(qlib_dir)
    cal_idx = {d.replace("-", ""): i for i, d in enumerate(cal)}
    want = [cal_idx[d] for d in capped if d in cal_idx]
    inst_arr, ks, ii = traded_pairs(qlib_dir, min(want) if want else 0)
    pos_map = table.groupby("trade_date").indices
    ts_col = table["ts_code"].astype(str).map(ts_to_inst).to_numpy()
    gap_dir = part_dir / "gaps"
    gap_dir.mkdir(parents=True, exist_ok=True)
    extra = []
    for d in capped:
        out = gap_dir / f"gap_{d}.parquet"
        if out.exists():
            extra.append(pd.read_parquet(out))
            continue
        lo, hi = np.searchsorted(ks, cal_idx[d]), np.searchsorted(ks, cal_idx[d], side="right")
        traded = set(inst_arr[ii[lo:hi]])
        have = set(ts_col[pos_map[d]]) if d in pos_map else set()
        missing = sorted(traded - have)
        rows = [client.query(api_name, fields, ts_code=inst_to_ts(m), start_date=d, end_date=d) for m in missing]
        gap = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=list(fields))
        if len(gap):
            gap["trade_date"] = gap["trade_date"].astype(str)
            for c in numeric:
                gap[c] = pd.to_numeric(gap[c], errors="coerce")
        gap.to_parquet(out, index=False)
        extra.append(gap)
        log(f"  [{api_name}] {d}: 当日交易 {len(traded)} 只，已有 {len(have & traded)}，缺 {len(missing)}，补回 {len(gap)} 行")
    return pd.concat([table] + extra, ignore_index=True) if extra else table


def load_ext_tables(ext_raw_dir: Path, gap_filled: bool = False) -> dict[str, pd.DataFrame]:
    """读回补采结果（含缺口补采的部分）。"""
    out = {}
    for name in ("daily_basic", "stk_limit"):
        df = _load_parts(ext_raw_dir / name, "part_*.parquet")
        gaps = _load_parts(ext_raw_dir / name / "gaps", "gap_*.parquet") if (ext_raw_dir / name / "gaps").exists() else pd.DataFrame()
        if len(gaps):
            df = pd.concat([df, gaps], ignore_index=True)
        out[name] = df
    return out


# ---------------------------------------------------------------- ST 标记

def _is_st_name(name: str) -> bool:
    """简称以 ST / *ST / SST / S*ST 等风险警示前缀开头，或"退"字开头（退市整理期）。"""
    raw = str(name).strip()
    core = re.sub(r"^[*S_\s]+", "", raw.upper())
    return core.startswith("ST") or raw.startswith("退")


def st_days_from_stock_st(df: pd.DataFrame, cal_idx: dict[str, int]) -> tuple[pd.DataFrame, int, int]:
    """stock_st 逐日记录 -> (inst, idx) 表 + 覆盖范围 [min_idx, max_idx]。"""
    df = df.copy()
    df["inst"] = df["ts_code"].astype(str).map(ts_to_inst)
    df["idx"] = df["trade_date"].astype(str).map(cal_idx)
    df = df.dropna(subset=["idx"])
    df["idx"] = df["idx"].astype(np.int64)
    days = df[["inst", "idx"]].drop_duplicates()
    return days, int(df["idx"].min()), int(df["idx"].max())


def st_intervals_from_namechange(df: pd.DataFrame) -> pd.DataFrame:
    """namechange 历史简称 -> ST 区间（inst, start_date, end_date, name），日期 YYYYMMDD。"""
    df = df.copy()
    df["start_date"] = df["start_date"].astype(str).str.replace("-", "", regex=False)
    df["end_date"] = df["end_date"].fillna("99999999").astype(str).str.replace("-", "", regex=False)
    df = df[df["name"].map(_is_st_name)].copy()
    df["inst"] = df["ts_code"].astype(str).map(ts_to_inst)
    out = df[["inst", "name", "start_date", "end_date"]].drop_duplicates().reset_index(drop=True)
    return out


def resolve_st_days(ext_raw_dir: Path, cal_idx: dict[str, int], log: Log = print) -> tuple[pd.DataFrame, tuple[int, int], str]:
    """ST 逐日表 (inst, idx) + 覆盖范围 + 数据源。优先 stock_st，其次 namechange。"""
    st = _load_parts(ext_raw_dir / "stock_st", "st_*.parquet")
    if len(st):
        days, lo, hi = st_days_from_stock_st(st, cal_idx)
        return days, (lo, hi), "stock_st"
    nc = _load_parts(ext_raw_dir / "namechange", "part_*.parquet")
    if len(nc):
        iv = st_intervals_from_namechange(nc)
        rows = [
            (r.inst, k)
            for r in iv.itertuples()
            for k in range(cal_idx.get(r.start_date, 10**9), cal_idx.get(r.end_date[: min(len(r.end_date), 8)], -1) + 1)
        ]
        days = pd.DataFrame(rows, columns=["inst", "idx"]).drop_duplicates()
        return days, (0, len(cal_idx) - 1), "namechange"
    return pd.DataFrame(columns=["inst", "idx"]), (0, -1), "none"


# ---------------------------------------------------------------- 建 bin

def _prep_table(df: pd.DataFrame, cal_idx: dict[str, int], cols: Sequence[str]) -> pd.DataFrame:
    """补采表 -> (inst, idx, cols...)，去掉日历外的行与重复行。"""
    df = df.copy()
    df["inst"] = df["ts_code"].astype(str).map(ts_to_inst)
    df["idx"] = df["trade_date"].astype(str).map(cal_idx)
    df = df.dropna(subset=["idx"])
    df["idx"] = df["idx"].astype(np.int64)
    df = df.drop_duplicates(["inst", "idx"], keep="last")
    return df[["inst", "idx"] + [c for c in cols if c in df.columns]]


def build_ext_bins(
    ext_dir: Path,
    tables: dict[str, pd.DataFrame],
    st_days: pd.DataFrame,
    st_cov: tuple[int, int],
    log: Log = print,
) -> dict[str, int]:
    """把补采表写进扩展字段 bin。bin 的 [起始下标, 长度] 与该股 close.day.bin 完全一致。"""
    cal = read_calendar(ext_dir)
    cal_idx = {d.replace("-", ""): i for i, d in enumerate(cal)}
    groups = {}
    for table_name in tables:
        cols = [c for t, c, _f, _s in BIN_FIELDS if t == table_name]
        prepped = _prep_table(tables[table_name], cal_idx, cols).sort_values("inst", kind="stable").reset_index(drop=True)
        codes, starts = np.unique(prepped["inst"].to_numpy(), return_index=True)
        bounds = np.append(starts, len(prepped))
        groups[table_name] = (codes, bounds, {c: prepped[c].to_numpy(dtype=np.float64) for c in ["idx"] + cols})
    st_map = {inst: gp["idx"].to_numpy() for inst, gp in st_days.groupby("inst")} if len(st_days) else {}

    n_inst = 0
    written: dict[str, int] = {}
    for inst, _s, _e in read_instruments(ext_dir):
        if classify(inst) != "stock":
            continue
        fdir = ext_dir / "features" / inst.lower()
        close_bin = fdir / "close.day.bin"
        if not close_bin.exists():
            continue
        start, close = read_bin(close_bin)
        n = len(close)
        for table_name, (codes, bounds, arrays) in groups.items():
            hit = np.searchsorted(codes, inst)
            if hit >= len(codes) or codes[hit] != inst:
                continue
            sl = slice(bounds[hit], bounds[hit + 1])
            pos = (arrays["idx"][sl] - start).astype(np.int64)   # 相对该股 bin 起点的下标
            ok = (pos >= 0) & (pos < n)
            for table, col, fname, scale in BIN_FIELDS:
                if table != table_name or col not in arrays:
                    continue
                arr = np.full(n, np.nan, dtype=np.float64)
                arr[pos[ok]] = arrays[col][sl][ok] * scale
                write_bin(fdir / f"{fname}.day.bin", start, arr)
                written[fname] = written.get(fname, 0) + 1
        # is_st：覆盖范围内有记录=1、无记录=0，覆盖范围外=NaN
        if st_cov[1] >= st_cov[0]:
            st = np.full(n, np.nan, dtype=np.float64)
            lo, hi = max(st_cov[0] - start, 0), min(st_cov[1] - start, n - 1)
            if hi >= lo:
                st[lo : hi + 1] = 0.0
            k = st_map.get(inst, np.array([], dtype=np.int64))
            k = k[(k >= start) & (k < start + n)]
            st[k - start] = 1.0
            write_bin(fdir / "is_st.day.bin", start, st)
            written["is_st"] = written.get("is_st", 0) + 1
        n_inst += 1
    log(f"  扩展字段 bin 已写入 {ext_dir}：{n_inst} 只沪深 A 股；各字段文件数 {written}")
    return written


def coverage_by_year(ext_dir: Path, min_year: int = 2010) -> tuple[pd.DataFrame, int]:
    """按年统计扩展字段覆盖率（分母 = 该年沪深 A 股有成交的 股票·日 数）。"""
    cal = read_calendar(ext_dir)
    years = np.array([int(d[:4]) for d in cal])
    uy = [y for y in sorted(set(years.tolist())) if y >= min_year]
    y_pos = {y: k for k, y in enumerate(uy)}
    yr_idx = np.array([y_pos.get(y, -1) for y in years])
    fields = GATE_FIELDS + OPTIONAL_FIELDS
    traded = np.zeros(len(uy), dtype=np.int64)
    covered = {f: np.zeros(len(uy), dtype=np.int64) for f in fields}
    st_cnt = np.zeros(len(uy), dtype=np.int64)
    n_stock = 0
    for inst, _s, _e in read_instruments(ext_dir):
        if classify(inst) != "stock":
            continue
        fdir = ext_dir / "features" / inst.lower()
        if not (fdir / "close.day.bin").exists():
            continue
        n_stock += 1
        start, close = read_bin(fdir / "close.day.bin")
        y = yr_idx[start : start + len(close)]
        mask = (~np.isnan(close)) & (y >= 0)
        traded += np.bincount(y[mask], minlength=len(uy))
        for f in fields:
            fb = fdir / f"{f}.day.bin"
            if not fb.exists():
                continue
            v = read_bin(fb)[1]
            m = mask[: len(v)] & ~np.isnan(v)
            covered[f] += np.bincount(y[: len(v)][m], minlength=len(uy))
        ib = fdir / "is_st.day.bin"
        if ib.exists():
            v = read_bin(ib)[1]
            m = mask[: len(v)] & (v == 1.0)
            st_cnt += np.bincount(y[: len(v)][m], minlength=len(uy))
    rows = []
    for k, y in enumerate(uy):
        row = {"year": y, "traded_stock_days": int(traded[k]), "st_stock_days": int(st_cnt[k])}
        for f in fields:
            row[f] = float(covered[f][k] / traded[k]) if traded[k] else float("nan")
        rows.append(row)
    return pd.DataFrame(rows), n_stock


def gate_check(cov_df: pd.DataFrame, log: Log = print) -> bool:
    """Phase 0 闸口：2012 年后各必需字段按 股票·日 加权的覆盖率 >= 98%。"""
    sub = cov_df[cov_df["year"] >= 2012]
    w = sub["traded_stock_days"].to_numpy(dtype=float)
    ok = True
    for f in GATE_FIELDS:
        if f not in sub.columns:
            log(f"  {f:<14s} 字段缺失  未达标")
            ok = False
            continue
        v = float((sub[f].fillna(0).to_numpy() * w).sum() / w.sum()) if w.sum() else 0.0
        ok &= v >= 0.98
        log(f"  {f:<14s} 2012 年后加权覆盖率 {v:.4%}  {'OK' if v >= 0.98 else '未达标'}")
    return ok


def cmd_report(cfg: dict, paths: Paths, log: Log = print) -> pd.DataFrame:
    cov_df, n_stock = coverage_by_year(paths.ext_dir)
    log(f"扩展字段覆盖率（{n_stock} 只沪深 A 股，分母 = 有成交的 股票·日）：")
    log("\n" + cov_df.to_string(index=False))
    gate_check(cov_df, log=log)
    out = paths.data_report_dir / "ext_coverage.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    cov_df.to_csv(out, index=False)
    log(f"  报告已写入 {out}")
    return cov_df


# ---------------------------------------------------------------- 子命令

def cmd_fetch(cfg: dict, paths: Paths, start: Optional[str] = None, skip_st: bool = False, log: Log = print) -> dict[str, str]:
    """补采 daily_basic / stk_limit / ST 历史，带缺口检测。各接口互不阻断。"""
    client = make_client(cfg, log=log)
    dates = dates_from_calendar(paths.base_dir, start or cfg["tushare"]["ext_start"])
    statuses: dict[str, str] = {}
    for name, fields, numeric in (
        ("daily_basic", DAILY_BASIC_FIELDS, DAILY_BASIC_NUMERIC),
        ("stk_limit", STK_LIMIT_FIELDS, ["pre_close", "up_limit", "down_limit"]),
    ):
        pdir = paths.ext_raw_dir / name
        try:
            table = fetch_by_date(client, name, fields, numeric, dates, pdir, log=log)
            table = fill_date_gaps(client, name, fields, numeric, table, pdir, paths.base_dir, log=log)
            statuses[name] = f"完成：{len(table)} 行（含缺口补采）"
        except TusharePermissionError as e:
            statuses[name] = f"无权限：{e.msg}"
        except TushareError as e:
            statuses[name] = f"中断（可断点续传）：{e.msg}"
        log(f"  [{name}] {statuses[name]}")
    if not skip_st:
        try:
            st = fetch_stock_st(client, dates, paths.ext_raw_dir / "stock_st", log=log)
            if not len(st):
                raise TusharePermissionError("stock_st 返回 0 行")
            lo, hi = min(st["trade_date"].astype(str)), max(st["trade_date"].astype(str))
            statuses["stock_st"] = f"完成：{len(st)} 行，覆盖 {lo} ~ {hi}"
        except TusharePermissionError as e:
            statuses["stock_st"] = f"无权限：{e.msg}；改用 namechange 从历史简称推导"
            log(f"  [stock_st] {statuses['stock_st']}")
            insts = [i[0] for i in read_instruments(paths.base_dir) if classify(i[0]) == "stock"]
            try:
                nc = fetch_namechange(client, insts, paths.ext_raw_dir / "namechange", log=log)
                statuses["namechange"] = f"完成：{len(nc)} 行" if len(nc) else "无数据"
            except TushareError as e:
                statuses["namechange"] = f"中断：{e.msg}"
        log(f"  ST：{statuses.get('stock_st')}  {statuses.get('namechange', '')}")
    log("补采汇总：" + json.dumps(statuses, ensure_ascii=False))
    out = paths.ext_raw_dir / "fetch_status.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(statuses, ensure_ascii=False, indent=2), encoding="utf-8")
    return statuses


def cmd_build(cfg: dict, paths: Paths, log: Log = print) -> dict:
    """镜像基础数据集 + 写扩展字段 bin（扩展字段每次全量重建，行情字段只增量复制）。"""
    tables = load_ext_tables(paths.ext_raw_dir)
    if not len(tables["daily_basic"]) or not len(tables["stk_limit"]):
        raise SystemExit("扩展数据未补采，请先运行：python -m pool5d data-ext fetch")
    t0 = time.time()
    mirror_base(paths.base_dir, paths.ext_dir, log=log)
    log(f"  镜像耗时 {time.time() - t0:.0f}s")
    cal_idx = {d.replace("-", ""): i for i, d in enumerate(read_calendar(paths.ext_dir))}
    st_days, st_cov, st_source = resolve_st_days(paths.ext_raw_dir, cal_idx, log=log)
    if st_source == "none":
        log("  警告：没有 ST 数据，不会生成 is_st 字段，股票池的'非ST'条件无法执行")
    log(f"  ST 数据源：{st_source}，ST 股票·日 {len(st_days)}，覆盖日历下标 {st_cov}")
    written = build_ext_bins(paths.ext_dir, tables, st_days, st_cov, log=log)
    summary = {
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "base_dir": str(paths.base_dir),
        "calendar_last": read_calendar(paths.ext_dir)[-1],
        "st_source": st_source,
        "rows": {k: int(len(v)) for k, v in tables.items()},
        "written": written,
    }
    (paths.ext_dir / "_ext_meta.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    cov_df, n_stock = coverage_by_year(paths.ext_dir)
    out = paths.data_report_dir / "ext_coverage.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    cov_df.to_csv(out, index=False)
    log("  覆盖率（分母 = 沪深 A 股有成交的 股票·日）：")
    log("\n" + cov_df.to_string(index=False))
    gate_check(cov_df, log=log)
    return {"st_source": st_source, "written": written, "coverage": cov_df}


def last_fetched_date(ext_raw_dir: Path) -> str:
    """已补采到的最后一个交易日（YYYYMMDD）；没补采过返回空串。"""
    last = 0
    for name in ("daily_basic", "stk_limit"):
        for p in (ext_raw_dir / name).glob("part_*.parquet"):
            last = max(last, int(p.stem.split("_")[1]))
    for p in (ext_raw_dir / "stock_st").glob("st_*.parquet"):
        last = max(last, int(p.stem.split("_")[2]))
    return f"{last:08d}" if last else ""


def day_status(ext_dir: Path, date: Optional[str] = None, sample: int = 150) -> dict[str, float]:
    """某个交易日（默认日历最后一天）各闸口字段的有值比例：抽样沪深 A 股里该日有值的占比。

    日常同步后用它判断"当日数据是否到位"：Tushare 的每日指标在交易日收盘后才更新，
    没到位时流通市值为空，股票池会整体为空（市值条件没有股票能通过）。
    """
    cal = [c.replace("-", "") for c in read_calendar(ext_dir)]
    day = (date or cal[-1]).replace("-", "")
    if day not in cal:
        raise ValueError(f"{day} 不是交易日（日历最后一天是 {cal[-1]}）")
    k = cal.index(day)
    insts = sorted(i[0] for i in read_instruments(ext_dir) if classify(i[0]) == "stock")
    step = max(1, len(insts) // sample)
    out: dict[str, float] = {}
    for f in GATE_FIELDS:
        vals = []
        for inst in insts[::step]:
            p = ext_dir / "features" / inst.lower() / f"{f}.day.bin"
            if not p.exists():
                continue
            start, arr = read_bin(p)
            if start <= k < start + len(arr):
                vals.append(not np.isnan(arr[k - start]))
        out[f] = float(np.mean(vals)) if vals else 0.0
    return out


def readiness_message(status: dict[str, float], date: str, threshold: float = 0.5) -> Optional[str]:
    """数据未到位时的提示；到位时返回 None。停牌股当日各字段为空，所以正常情况下比例略低于 100%。"""
    missing = [f for f, v in status.items() if v < threshold]
    if not missing:
        return None
    return (f"{date} 的 {'、'.join(missing)} 还没有数据：多半是 Tushare 当日数据尚未更新（交易日一般 15~17 点）。"
            "此时不要打分（股票池会为空）；稍后重新执行 data-ext sync 会自动补采这一天。")


def cmd_sync(cfg: dict, paths: Paths, base_dir: Optional[str] = None, log: Log = print) -> None:
    """日常更新：基础数据集出新目录后同步镜像，只补采新增交易日，然后重建扩展字段 bin。

    ST 数据源是 namechange 时，新增交易日的 ST 状态来自尚未结束的区间，无需重新拉取；
    新增的 ST 股票会在下次全量 fetch 时补上——建议每周跑一次全量 fetch。
    """
    if base_dir:
        paths = Paths(**{**paths.__dict__, "base_dir": Path(base_dir)})
    log(f"同步：base={paths.base_dir} -> ext={paths.ext_dir}")
    last = last_fetched_date(paths.ext_raw_dir)
    cal = read_calendar(paths.base_dir)
    if not last:
        raise SystemExit("尚未做过全量补采，请先运行：python -m pool5d data-ext fetch")
    start = next((d for d in cal if d.replace("-", "") > last), cal[-1])
    log(f"  已补采至 {last}，本次从 {start} 起增量补采")
    cmd_fetch(cfg, paths, start=start, skip_st=not (paths.ext_raw_dir / "stock_st").exists(), log=log)
    cmd_build(cfg, paths, log=log)
    last = read_calendar(paths.ext_dir)[-1]
    status = day_status(paths.ext_dir)
    log(f"  日历最后一天 {last} 的字段就绪情况：" + "，".join(f"{k} {v:.0%}" for k, v in status.items()))
    note = readiness_message(status, last)
    if note:
        log("  [注意] " + note)


def main(args: argparse.Namespace) -> int:
    cfg = load_config(getattr(args, "config", None))
    paths = load_paths(cfg)
    if args.action == "probe":
        cmd_probe(cfg, paths, date=args.date)
    elif args.action == "fetch":
        cmd_fetch(cfg, paths, start=args.start, skip_st=args.skip_st)
    elif args.action == "build":
        cmd_build(cfg, paths)
    elif args.action == "sync":
        cmd_sync(cfg, paths, base_dir=args.base_dir)
    elif args.action == "report":
        cmd_report(cfg, paths)
    else:  # pragma: no cover
        return 1
    return 0
