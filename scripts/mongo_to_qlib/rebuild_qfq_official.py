"""Rebuild the qfq qlib-ready CSV cache purely from tushare official data.

    adj = raw(official daily) × F(t)/F(symbol's last day)

完全脱离 mongo 的混合口径价格（见 README"口径发现"一节）。
指数无复权概念，直接复用 mongo 提取的指数 CSV（csv_cache）。

Usage:
    python rebuild_qfq_official.py --raw <official_daily_raw.parquet> \
        --factor-file <official_adj_factor.parquet> \
        --out-dir <csv_cache_qfq_tsofficial> [--index-csv <csv_cache>]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

import extract_mongo_to_qlib as ex


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--factor-file", required=True, type=Path)
    parser.add_argument("--out-dir", default="E:/AIProject/Qlib/data/mongo_extract/csv_cache_qfq_tsofficial", type=Path)
    parser.add_argument("--index-csv", default="E:/AIProject/Qlib/data/mongo_extract/csv_cache", type=Path)
    args = parser.parse_args()

    t0 = time.time()
    src = ex.OfficialFactors(args.factor_file)
    print("loading official daily raw parquet ...", flush=True)
    raw = pd.read_parquet(args.raw)
    raw["code6"] = raw["ts_code"].map(lambda c: "".join(ch for ch in str(c) if ch.isdigit()))
    raw["mkt"] = raw["ts_code"].map(lambda c: str(c).split(".")[-1].lower() if "." in str(c) else "")
    raw = raw.sort_values(["code6", "mkt", "trade_date"]).reset_index(drop=True)
    print(f"raw rows: {len(raw)}, elapsed={time.time() - t0:.0f}s", flush=True)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    n_sym = 0
    n_rows = 0
    no_factor: list[str] = []
    missing_factor_lookups = 0
    for (code6, mkt), g in raw.groupby(["code6", "mkt"], sort=False):
        inst = f"{mkt}{code6}"
        d_ints = pd.to_numeric(g["trade_date"].astype(str).str.replace("-", ""), errors="coerce").astype("int64").values
        f_arr, miss = src.lookup(inst, d_ints)
        df = pd.DataFrame({
            "date": pd.to_datetime(g["trade_date"].astype(str), format="%Y%m%d"),
            "open": g["open"].values, "high": g["high"].values,
            "low": g["low"].values, "close": g["close"].values,
            "volume": g["volume"].values, "amount": g["amount"].values,
            "factor": f_arr if f_arr is not None else 1.0,
        })
        df = df.dropna(subset=["date", "close"])
        df = df[df["close"] > 0]
        if f_arr is None:
            no_factor.append(inst)
            missing_factor_lookups += len(df)
        for c in ("open", "high", "low", "close"):
            df[c] = df[c] * df["factor"]
        if df.empty:
            continue
        df.to_csv(out_dir / f"{inst}.csv", index=False)
        n_sym += 1
        n_rows += len(df)
        if n_sym % 500 == 0:
            print(f"  {n_sym} instruments, {n_rows} rows, elapsed={time.time() - t0:.0f}s", flush=True)

    # 指数：无复权概念，复用 mongo 提取的指数 CSV。
    # 注意：000510/000680 实为中证系指数（mongo full_symbol 误标 .SZ），且与深市股票
    # 000510(新金路)/000680(山子高科) 代码冲突——命名 csi 前缀避免覆盖股票 CSV。
    CSI_PREFIX = {"sh000510": "csi000510", "sh000680": "csi000680"}
    n_idx = 0
    if args.index_csv.exists():
        for p in args.index_csv.glob("*.csv"):
            stem = p.stem
            if stem.startswith(("sh000", "sz399", "h00")):  # 指数文件（h00922=红利全收益）
                target = out_dir / f"{CSI_PREFIX.get(stem, stem)}.csv"
                shutil.copy(p, target)
                n_idx += 1

    summary = {
        "rebuilt_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": "tushare official daily × official adj_factor（未复权全历史，无 mongo 口径混染）",
        "stock_instruments": n_sym,
        "stock_rows": n_rows,
        "index_instruments": n_idx,
        "no_factor_instruments": no_factor,
        "missing_factor_lookups": missing_factor_lookups,
        "note": "前复权（锚定各标的最新交易日）；factor=前复权因子，raw=adj/factor；volume/amount 为官方原始值",
    }
    (out_dir / "_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"done in {time.time() - t0:.0f}s | stocks={n_sym} rows={n_rows} indexes={n_idx} | {out_dir}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    sys.exit(main())
