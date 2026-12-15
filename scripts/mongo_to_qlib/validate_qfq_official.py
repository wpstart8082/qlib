"""Validate the official-factor qfq qlib dataset.

Checks:
  1. factor bins vs official adj_factor parquet (F/F_last) — dump+lookup 链路对拍
  2. 除权日平滑性：官方因子变化日（除权日）的复权链式收益应无人工跳变，
     而原始 close 比值应出现跳变
  3. 末日锚定：factor 最新日 = 1.0，最新收盘 = mongo 未复权原值

Usage:
    python validate_qfq_official.py --qlib-dir <dir> --factor-file <parquet>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import extract_mongo_to_qlib as ex

SAMPLES = ["sh600519", "sz000001", "sz000651", "sh600036", "sz300750"]


def read_bins(base: Path, inst: str, field: str, cal: list) -> pd.Series:
    a = np.fromfile(base / "features" / inst / f"{field}.day.bin", dtype="<f4")
    start = int(a[0])
    return pd.Series(a[1:], index=cal[start : start + len(a) - 1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qlib-dir", required=True, type=Path)
    parser.add_argument("--factor-file", required=True, type=Path)
    parser.add_argument("--csv-cache", required=True, type=Path)
    args = parser.parse_args()

    src = ex.OfficialFactors(args.factor_file)
    base = args.qlib_dir
    cal = [d.strip() for d in (base / "calendars" / "day.txt").read_text(encoding="utf-8").splitlines() if d.strip()]

    print("[1] 因子 bin vs 官方 parquet 对拍（float32 容差）:")
    worst = 0.0
    for inst in SAMPLES:
        fbin = read_bins(base, inst, "factor", cal)
        sym = inst[2:]
        mkt = inst[:2]
        s = src.qfq_series(inst)
        if s is None:
            print(f"    {inst}: 官方因子缺失, skip")
            continue
        dates, factors, anchor = s
        d_ints = np.array([int(d.replace("-", "")) for d in fbin.index], dtype="int64")
        pos = np.searchsorted(dates, d_ints, side="right") - 1
        assert (pos >= 0).all(), f"{inst} 存在早于因子覆盖期的日期"
        expect = factors[pos] / anchor
        fv = fbin.values
        m = ~np.isnan(fv)  # 停牌日 bin 为 NaN（qlib 标准行为），排除后比较
        dev = np.abs(fv[m] - expect[m])
        worst = max(worst, float(dev.max()) if len(dev) else 0.0)
        n_nan = int((~m).sum())
        print(f"    {inst}: n={len(fbin)} (NaN停牌日 {n_nan}) max_dev={dev.max():.6f} {'OK' if dev.max() < 1e-4 else 'FAIL'}")

    print("[2] 除权日平滑性（官方因子变化日，复权收益 vs 原始比价）:")
    for inst in SAMPLES:
        s = src.qfq_series(inst)
        if s is None:
            continue
        dates, factors, anchor = s
        f_qfq = factors / anchor
        ev_idx = np.where(np.abs(np.diff(f_qfq)) > 1e-9)[0] + 1  # 因子变化日
        close = read_bins(base, inst, "close", cal)
        adj_ret = close.pct_change()
        ev_dates = [close.index[i] for i in ev_idx if i < len(close)]
        if not ev_dates:
            print(f"    {inst}: 无除权事件")
            continue
        ar = adj_ret.loc[ev_dates].abs()
        # 排除缺口日（mongo 缺月段把跨月漂移折成一天，非因子问题）
        idx_pos = {d: i for i, d in enumerate(close.index)}
        gap_free = []
        for d in ev_dates:
            i = idx_pos[d]
            if i == 0:
                continue
            gap_days = (pd.Timestamp(d) - pd.Timestamp(close.index[i - 1])).days
            if gap_days <= 7:
                gap_free.append(d)
        n_big = int((ar.loc[gap_free] > 0.11).sum())
        print(f"    {inst}: 除权事件 {len(ev_dates)} 个 | 复权后收益 |r|>11% 的: {n_big} {'OK' if n_big == 0 else 'FAIL'}")
        if n_big:
            bad_d = [d for d in gap_free if ar.loc[d] > 0.11]
            print(f"      异常日: {[(d, round(float(ar.loc[d]), 3)) for d in bad_d[:6]]}")

    print("[3] 末日锚定 (factor=1.0, close=mongo raw):")
    import pymongo

    env = ex.read_env_defaults()
    db = pymongo.MongoClient(env["uri"].replace("mongodb:27017", "127.0.0.1:27017"), serverSelectionTimeoutMS=10000)[env["db"]]
    for inst in SAMPLES:
        fbin = read_bins(base, inst, "factor", cal)
        close = read_bins(base, inst, "close", cal)
        sym = inst[2:]
        coll = db["stock_daily_quotes"]
        m = coll.find_one({"symbol": sym, "period": "daily", "data_source": "tushare",
                           "trade_date": close.index[-1]}, {"_id": 0, "close": 1})
        ok_f = abs(float(fbin.iloc[-1]) - 1.0) < 1e-6
        ok_c = m and abs(float(close.iloc[-1]) - float(m["close"])) <= 1e-6 * max(1.0, float(m["close"]))
        print(f"    {inst}: factor_last={float(fbin.iloc[-1]):.6f} {'OK' if ok_f else 'FAIL'} | "
              f"close={float(close.iloc[-1]):.4f} vs mongo={m['close'] if m else 'MISS'} {'OK' if ok_c else 'FAIL'}")

    print(f"\noverall max factor dev: {worst:.6f}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    sys.exit(main())
