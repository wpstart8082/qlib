"""Cross-check our derived qfq factors against tushare's official adj_factor.

tushare adj_factor 是后复权累计因子 F_t（上市=1 起算、除权日递增），
官方前复权因子 = F_t / F_T。与我们的 factor（同样锚定最新交易日）逐日对比。

Usage:
    python crosscheck_official_factor.py --qlib-dir <dir> [--samples 600519,000001,...]
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import extract_mongo_to_qlib as ex

API = "http://api.tushare.pro"


def _post(token: str, params: dict) -> dict:
    """带限频重试的 tushare 请求（adj_factor 上限 500 次/分钟）。"""
    for attempt in range(4):
        r = requests.post(API, json={"api_name": "adj_factor", "token": token,
                                     "params": params, "fields": "trade_date,adj_factor"},
                          timeout=30)
        r.raise_for_status()
        j = r.json()
        if j.get("code") == 0:
            time.sleep(1.0)  # 节流
            return j
        if "频率" in str(j.get("msg", "")):
            time.sleep(65 * (attempt + 1))
            continue
        raise RuntimeError(f"tushare error: {j.get('msg')}")
    raise RuntimeError("tushare rate limit retries exhausted")


def fetch_official_factor(token: str, ts_code: str) -> pd.DataFrame:
    """tushare adj_factor 全量（API 单页上限 6000，需 offset 翻页）+ 日期补横杠。"""
    items, offset, page = [], 0, 6000
    while True:
        j = _post(token, {"ts_code": ts_code, "offset": offset})
        batch = j["data"]["items"]
        items.extend(batch)
        if len(batch) < page:
            break
        offset += page
    df = pd.DataFrame(items, columns=["trade_date", "adj_factor"])
    df["adj_factor"] = pd.to_numeric(df["adj_factor"])
    df["trade_date"] = df["trade_date"].astype(str)
    df["trade_date"] = df["trade_date"].str[:4] + "-" + df["trade_date"].str[4:6] + "-" + df["trade_date"].str[6:8]
    return df.drop_duplicates("trade_date").sort_values("trade_date").reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qlib-dir", required=True, type=Path)
    parser.add_argument("--samples", default="600519,000001,000651,600036,300750")
    parser.add_argument("--tolerance", default=0.005, type=float, help="可接受偏差（我们允许漏调 <0.5% 的小额分红）")
    args = parser.parse_args()

    token = None
    if ex.TRADINGAGENTS_ENV.exists():
        m = re.search(r"^TUSHARE_TOKEN=(\S+)\s*$", ex.TRADINGAGENTS_ENV.read_text(encoding="utf-8"), re.M)
        token = m.group(1) if m else None
    if not token:
        print("no TUSHARE_TOKEN, skip cross-check")
        return 0

    # 读 qlib bin（复用 dump 后的最终数据）
    base = args.qlib_dir
    cal = [d.strip() for d in (base / "calendars" / "day.txt").read_text().splitlines()]

    def read_factor(inst: str) -> pd.Series:
        a = np.fromfile(base / "features" / inst / "factor.day.bin", dtype="<f4")
        start = int(a[0])
        idx = cal[start : start + len(a) - 1]
        return pd.Series(a[1:], index=idx, name="ours")

    print(f"{'symbol':<10} {'比对天数':>8} {'最大偏差':>10} {'>tol 天数':>10}  说明")
    worst = 0.0
    for sym in args.samples.split(","):
        sym = sym.strip()
        mkt = "SH" if sym.startswith(("6",)) else ("BJ" if sym.startswith(("8", "9", "4")) else "SZ")
        ts_code = f"{sym}.{mkt}"
        try:
            off = fetch_official_factor(token, ts_code)
        except Exception as e:
            print(f"{sym:<10} {'-':>8} {'-':>10} {'-':>10}  fetch failed: {e}")
            continue
        off["qfq_factor"] = off["adj_factor"] / off["adj_factor"].iloc[-1]
        ours = read_factor(f"{mkt.lower()}{sym}")
        j = off.set_index("trade_date")["qfq_factor"].to_frame("official").join(
            ours.rename("ours"), how="inner"
        )
        if j.empty:
            print(f"{sym:<10} {'-':>8} {'-':>10} {'-':>10}  no overlap")
            continue
        dev = (j["ours"] - j["official"]).abs() / j["official"]
        n_bad = int((dev > args.tolerance).sum())
        worst = max(worst, float(dev.max()))
        note = "OK" if n_bad == 0 else "见下方明细"
        print(f"{sym:<10} {len(j):>8} {float(dev.max()):>10.5f} {n_bad:>10}  {note}")
        if n_bad:
            bad = j[dev > args.tolerance].copy()
            bad["dev"] = dev[dev > args.tolerance]
            # 偏差集中的年份（判断是否系统性漏检某段历史）
            bad["year"] = bad.index.str[:4]
            print("  偏差按年分布:", bad["year"].value_counts().sort_index().to_dict())
            print(bad.tail(5).to_string())
    print(f"\noverall max deviation: {worst:.5f} (tolerance {args.tolerance} = 小额分红漏调容忍)")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    sys.exit(main())
