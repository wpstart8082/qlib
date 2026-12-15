"""Tushare 官方源的日线与复权因子：按交易日分片落盘，已落盘的交易日不再拉。

模型用的价格就是这两个接口算出来的前复权价（与宿主机 fetch_daily_raw.py / fetch_adj_factors.py
取数和单位换算完全一致：vol 手→股 ×100，amount 千元→元 ×1000），Mongo 的行情只用来对账。
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable, Sequence

import pandas as pd

from pool5d.tushare_api import TushareClient

Log = Callable[[str], None]

DAILY_FIELDS = ["ts_code", "trade_date", "open", "high", "low", "close", "pre_close", "vol", "amount"]
DAILY_NUMERIC = ["open", "high", "low", "close", "pre_close", "vol", "amount"]
FACTOR_FIELDS = ["ts_code", "trade_date", "adj_factor"]
FACTOR_NUMERIC = ["adj_factor"]
# Tushare 单次返回约 6,000 行封顶；全市场目前约 5,400 行，接近封顶说明可能被截断，要留痕
ROW_WARN = 5800


def write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    """先写临时文件再改名，避免中断留下半个分片。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def fetch_parts(client: TushareClient, api_name: str, fields: Sequence[str], numeric: Sequence[str],
                dates: Sequence[str], part_dir: Path, log: Log = print) -> dict:
    """逐日拉取，每个交易日一个 parquet（part_YYYYMMDD.parquet）。

    返回 0 行的交易日（多半是当日数据还没发布）不落盘，下次运行再补；某一天报错则整体抛出，
    已落盘的分片保留（断点续传）。dates 用 YYYYMMDD。
    """
    part_dir.mkdir(parents=True, exist_ok=True)
    out = {"fetched": 0, "skipped": 0, "empty": [], "warn_rows": []}
    todo = [d for d in dates if not (part_dir / f"part_{d}.parquet").exists()]
    out["skipped"] = len(dates) - len(todo)
    if not todo:
        return out
    t0 = time.time()
    rows = 0
    for i, day in enumerate(todo):
        df = client.query(api_name, fields, trade_date=day)
        if len(df):
            df["trade_date"] = df["trade_date"].astype(str)
            for c in numeric:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            write_parquet_atomic(df, part_dir / f"part_{day}.parquet")
            out["fetched"] += 1
            rows += len(df)
            if len(df) >= ROW_WARN:
                out["warn_rows"].append({"date": day, "rows": int(len(df))})
        else:
            out["empty"].append(day)
        if (i + 1) % 50 == 0 or i == len(todo) - 1:
            rate = (i + 1) / max(time.time() - t0, 1e-9)
            log(f"  [{api_name}] {i + 1}/{len(todo)} 天，{rows} 行，空返回 {len(out['empty'])}，"
                f"{rate:.1f} 次/秒，剩余约 {(len(todo) - i - 1) / max(rate, 1e-9) / 60:.1f} 分钟")
    if out["warn_rows"]:
        log(f"  [{api_name}] 注意：有 {len(out['warn_rows'])} 个交易日的返回行数接近上限 {ROW_WARN}，"
            f"可能被截断：{out['warn_rows'][:3]}")
    return out


def load_parts(part_dir: Path) -> pd.DataFrame:
    """读回全部日分片。没有分片时返回空表（无列）。"""
    files = sorted(part_dir.glob("part_*.parquet"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)


def have_dates(part_dir: Path) -> set[str]:
    return {p.stem.split("_", 1)[1] for p in part_dir.glob("part_*.parquet")}
