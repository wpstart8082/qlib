"""Fetch tushare official adj_factor for the whole market, day by day.

按交易日批量拉取（每次调用返回当日全市场因子，~8640 次调用），节流 + 限频重试，
增量写入 parquet（ts_code, trade_date, adj_factor），供 rebuild_qfq_official.py 使用。

Usage:
    python fetch_adj_factors.py [--out factors.parquet] [--cal <day.txt>] [--pace 5]
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

import extract_mongo_to_qlib as ex

API = "http://api.tushare.pro"


def post_adj_factor(token: str, trade_date: str) -> list:
    for attempt in range(6):
        try:
            r = requests.post(
                API,
                json={"api_name": "adj_factor", "token": token,
                      "params": {"trade_date": trade_date.replace("-", "")},
                      "fields": "ts_code,trade_date,adj_factor"},
                timeout=30,
            )
            r.raise_for_status()
            j = r.json()
        except (requests.RequestException, ValueError):
            time.sleep(5 * (attempt + 1))
            continue
        if j.get("code") == 0:
            return j["data"]["items"]
        msg = str(j.get("msg", ""))
        if "频率" in msg or "每分钟" in msg:
            time.sleep(min(70, 15 * (attempt + 1)))
            continue
        raise RuntimeError(f"tushare error on {trade_date}: {msg}")
    raise RuntimeError(f"rate-limit retries exhausted on {trade_date}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="E:/AIProject/Qlib/data/mongo_extract/official_adj_factor.parquet")
    parser.add_argument("--cal", default="E:/AIProject/Qlib/data/mongo_extract/qlib_cn_raw_20261210/calendars/day.txt")
    parser.add_argument("--pace", default=0.21, type=float, help="调用间隔秒（5/s ≈ 300/min < 500 上限）")
    args = parser.parse_args()

    token = None
    if ex.TRADINGAGENTS_ENV.exists():
        m = re.search(r"^TUSHARE_TOKEN=(\S+)\s*$", ex.TRADINGAGENTS_ENV.read_text(encoding="utf-8"), re.M)
        token = m.group(1) if m else None
    if not token:
        print("no TUSHARE_TOKEN", file=sys.stderr)
        return 2

    cal = [d.strip() for d in Path(args.cal).read_text(encoding="utf-8").splitlines() if d.strip()]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    part_dir = out.with_suffix("")
    part_dir.mkdir(exist_ok=True)

    # 断点续传：已有分片则跳过对应日期段
    done_parts = sorted(part_dir.glob("part_*.parquet"))
    start_i = len(done_parts) * 200
    if start_i:
        print(f"resuming from date index {start_i} ({len(done_parts)} parts exist)")
    if start_i >= len(cal):
        print("all done")
        return 0

    t0 = time.time()
    buf: list[pd.DataFrame] = []
    for i, day in enumerate(cal[start_i:], start=start_i):
        items = post_adj_factor(token, day)
        if items:
            df = pd.DataFrame(items, columns=["ts_code", "trade_date", "adj_factor"])
            df["adj_factor"] = pd.to_numeric(df["adj_factor"], errors="coerce")
            buf.append(df)
        if (i + 1 - start_i) % 200 == 0 or i == len(cal) - 1:
            part = part_dir / f"part_{i + 1:05d}.parquet"
            pd.concat(buf, ignore_index=True).to_parquet(part, index=False)
            buf = []
            print(f"{i + 1}/{len(cal)} days done, elapsed={time.time() - t0:.0f}s", flush=True)
        time.sleep(args.pace)

    pd.concat([pd.read_parquet(p) for p in sorted(part_dir.glob("part_*.parquet"))], ignore_index=True).to_parquet(out, index=False)
    n = len(pd.read_parquet(out, columns=["ts_code"]))
    print(f"done: {n} factor rows -> {out}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    sys.exit(main())
