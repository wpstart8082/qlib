"""Fetch tushare official raw daily bars (未复权) for the whole market, day by day.

背景：TradingAgents-CN mongo 的 stock_daily_quotes 是混合口径——历史段是锚定
2025-06-26 的前复权快照、增量段是原始价，边界有尺度断裂，不能用于全历史训练数据。
本脚本按交易日拉取官方 `daily`（未复权 OHLCV + 官方昨收），与 fetch_adj_factors.py
同模式（节流、限频重试、断点续传），产出 rebuild_qfq_official.py 的输入。

单位换算（对齐 mongo 语义）：tushare vol(手)→volume(股) ×100；amount(千元)→(元) ×1000。

Usage:
    python fetch_daily_raw.py [--out daily_raw.parquet] [--cal <day.txt>] [--pace 5]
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
FIELDS = "ts_code,trade_date,open,high,low,close,pre_close,vol,amount"


def post_daily(token: str, trade_date: str) -> list:
    for attempt in range(6):
        try:
            r = requests.post(
                API,
                json={"api_name": "daily", "token": token,
                      "params": {"trade_date": trade_date.replace("-", "")},
                      "fields": FIELDS},
                timeout=60,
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
    parser.add_argument("--out", default="E:/AIProject/Qlib/data/mongo_extract/official_daily_raw.parquet")
    parser.add_argument("--cal", default="E:/AIProject/Qlib/data/mongo_extract/qlib_cn_raw_20261210/calendars/day.txt")
    parser.add_argument("--pace", default=0.25, type=float, help="调用间隔秒（4/s ≈ 240/min < 500 上限）")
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
    part_dir = out.with_suffix("")
    part_dir.mkdir(parents=True, exist_ok=True)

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
        items = post_daily(token, day)
        if items:
            df = pd.DataFrame(items, columns=FIELDS.split(","))
            for c in ("open", "high", "low", "close", "pre_close", "vol", "amount"):
                df[c] = pd.to_numeric(df[c], errors="coerce")
            # 单位对齐 mongo 语义：手→股、千元→元
            df["volume"] = df.pop("vol") * 100.0
            df["amount"] = df["amount"] * 1000.0
            buf.append(df)
        if (i + 1 - start_i) % 200 == 0 or i == len(cal) - 1:
            part = part_dir / f"part_{i + 1:05d}.parquet"
            pd.concat(buf, ignore_index=True).to_parquet(part, index=False)
            buf = []
            print(f"{i + 1}/{len(cal)} days done, elapsed={time.time() - t0:.0f}s", flush=True)
        time.sleep(args.pace)

    full = pd.concat([pd.read_parquet(p) for p in sorted(part_dir.glob("part_*.parquet"))], ignore_index=True)
    full.to_parquet(out, index=False)
    print(f"done: {len(full)} rows -> {out}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    sys.exit(main())
