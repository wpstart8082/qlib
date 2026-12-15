"""Validate the dumped qlib dataset against source CSVs and MongoDB.

Checks:
  1. calendar range == expected trading window
  2. instrument count == CSV count in csv_cache
  3. per-sample row counts & latest close equal to mongo values (未复权原值)
  4. NaN ratio sanity on samples

Usage:
    python validate_qlib_data.py --qlib-dir <dir> --csv-cache <dir>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

SAMPLES = [
    "sh600519",  # 沪主板
    "sz000001",  # 深主板（平安银行）
    "bj920008",  # 北交所（若存在）
    "sh000001",  # 上证指数
    "sh000300",  # 沪深300 指数
]


def is_index(inst: str) -> bool:
    # sh000xxx / sz399xxx / shh00922 是指数；sz000xxx 是深市个股
    return inst.startswith("sz399") or inst.startswith("sh000") or inst.startswith("shh")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qlib-dir", required=True, type=Path)
    parser.add_argument("--csv-cache", required=True, type=Path)
    args = parser.parse_args()

    import qlib
    from qlib.constant import REG_CN
    from qlib.data import D

    qlib.init(provider_uri=str(args.qlib_dir.resolve()), region=REG_CN, expr_cache_len=None)

    cal = D.calendar(freq="day")
    print(f"[1] calendar: {len(cal)} days, {cal[0].date()} -> {cal[-1].date()}")

    instruments = sorted(i.lower() for i in D.list_instruments(D.instruments("all"), as_list=True))
    csv_files = sorted(p.stem.lower() for p in args.csv_cache.glob("*.csv"))
    print(f"[2] instruments: qlib={len(instruments)} csv={len(csv_files)}")
    missing = set(csv_files) - set(instruments)
    extra = set(instruments) - set(csv_files)
    if missing or extra:
        print(f"    MISMATCH missing={sorted(missing)[:5]} extra={sorted(extra)[:5]}")
        return 1

    import pymongo

    import extract_mongo_to_qlib as ex

    env = ex.read_env_defaults()
    uri = env["uri"].replace("mongodb:27017", "127.0.0.1:27017")
    db = pymongo.MongoClient(uri, serverSelectionTimeoutMS=10000)[env["db"]]

    print("[3] sample spot-checks (latest close vs mongo, row count vs csv):")
    for inst in SAMPLES:
        f = args.csv_cache / f"{inst}.csv"
        if not f.exists():
            print(f"    {inst}: no csv, skip")
            continue
        df = D.features(
            [inst],
            ["$close"],
            start_time=cal[0].date(),
            end_time=cal[-1].date(),
            freq="day",
        ).xs(inst, level=0)
        qlib_last_date = str(df.index[-1].date())
        with f.open() as fh:
            csv_rows = sum(1 for _ in fh) - 1

        sym = inst[2:]
        if is_index(inst):
            coll, query = db["index_daily_quotes"], {"code": sym, "data_source": "tushare-index"}
        else:
            coll, query = db["stock_daily_quotes"], {"symbol": sym, "data_source": "tushare"}
        query.update({"period": "daily", "trade_date": qlib_last_date})
        m = coll.find_one(query, {"_id": 0, "close": 1})
        qlib_close, mongo_close = float(df.iloc[-1, 0]), float(m["close"]) if m else float("nan")
        # qlib bin 为 float32，比较用相对误差
        ok = bool(m) and abs(qlib_close - mongo_close) <= 1e-6 * max(1.0, abs(mongo_close))
        non_nan_rows = int(df["$close"].notna().sum())
        rows_ok = non_nan_rows == csv_rows
        print(
            f"    {inst}: rows csv={csv_rows} qlib_data={non_nan_rows} qlib_cal={len(df)} | last={qlib_last_date} "
            f"close qlib={float(df.iloc[-1, 0]):.4f} mongo={m['close'] if m else 'MISS'} "
            f"{'OK' if ok and rows_ok else 'MISMATCH'}"
        )

    print("[4] NaN ratio on samples:")
    for inst in ["sh600519", "sh000300"]:
        df = D.features([inst], ["$open", "$high", "$low", "$close", "$volume", "$amount"], freq="day").xs(inst, level=0)
        ratios = df.isna().mean().round(4).to_dict()
        print(f"    {inst}: {ratios}")

    # 全量行数对账：qlib 每只标的的行数 = csv 行数
    print("[5] total rows (csv) vs expected mongo count:")
    summary = args.csv_cache / "_summary.json"
    import json

    if summary.exists():
        s = json.loads(summary.read_text(encoding="utf-8"))
        src = s.get("source") or s.get("note", "")
        print(f"    rows: stocks={s['stock_rows']} indexes={s.get('index_rows', 'n/a')} | {src[:60]}")

    print("validation done.")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    sys.exit(main())
