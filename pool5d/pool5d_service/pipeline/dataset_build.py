"""在新目录里重建 qlib 数据集：沪深 A 股前复权日线 + 沪深300。

口径逐条对照宿主机脚本（scripts/mongo_to_qlib/ 下的 fetch_daily_raw.py、fetch_adj_factors.py、
rebuild_qfq_official.py、extract_mongo_to_qlib.py 的 normalize / OfficialFactors，以及 qlib 的 dump_bin）：

- 前复权价 = 原价 × F(t) / F(该股最新一个因子)；F 按交易日取值、向前填充；只有 OHLC 乘因子；
- volume / amount 取原值（股、元）；
- 每只股票的 bin 从它在数据集里的第一个交易日到最后一个交易日，中间停牌日补 NaN；
  bin 的第一个 float32 是起始下标，其后是逐日取值，全部按 float32 落盘。
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from pool5d.data_ext import classify, ts_to_inst, write_bin

Log = Callable[[str], None]
FIELDS = ("open", "high", "low", "close", "volume", "amount", "factor")
BENCH = "SH000300"                      # predict 命令行会探测它；服务里只用于和命令行行为对齐


def qfq_factors(date_ints: np.ndarray, factor_dates: np.ndarray, factor_values: np.ndarray) -> np.ndarray:
    """前复权因子 F(t)/F(最新)。t 早于已知的第一个因子时 F 记 1.0，再与其它日期一起除以锚点。"""
    pos = np.searchsorted(factor_dates, date_ints, side="right") - 1
    valid = pos >= 0
    f = np.where(valid, factor_values[np.clip(pos, 0, len(factor_values) - 1)], 1.0)
    anchor = float(factor_values[-1])
    return f / anchor if anchor > 0 else np.full_like(f, 1.0)


def prep_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Tushare daily → 沪深 A 股的干净行情：inst / d(YYYYMMDD) / OHLC / vol / amount。"""
    out = df.copy()
    out["inst"] = out["ts_code"].astype(str).map(ts_to_inst)
    out = out[out["inst"].map(classify) == "stock"]
    out["d"] = out["trade_date"].astype(str).str.replace("-", "", regex=False)
    for c in ("open", "high", "low", "close", "vol", "amount"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=["close"])
    out = out[out["close"] > 0]
    out = out.drop_duplicates(["inst", "d"], keep="last")
    return out.sort_values(["inst", "d"], kind="mergesort").reset_index(drop=True)


def prep_factors(df: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Tushare adj_factor → {inst: (升序的日期 int 数组, 因子数组)}。"""
    if df is None or not len(df):
        return {}
    out = df.copy()
    out["inst"] = out["ts_code"].astype(str).map(ts_to_inst)
    out["d"] = out["trade_date"].astype(str).str.replace("-", "", regex=False).astype(np.int64)
    out["adj_factor"] = pd.to_numeric(out["adj_factor"], errors="coerce")
    out = out.dropna(subset=["adj_factor"])
    out = out.sort_values(["inst", "d"], kind="mergesort").drop_duplicates(["inst", "d"], keep="last")
    return {inst: (g["d"].to_numpy(dtype=np.int64), g["adj_factor"].to_numpy(dtype=np.float64))
            for inst, g in out.groupby("inst", sort=False)}


def build_dataset(daily: pd.DataFrame, factors: pd.DataFrame | None, calendar: list[str], out_dir: Path,
                  bench_bars: Optional[pd.DataFrame] = None, log: Log = print) -> dict:
    """在新目录里写出 calendars / instruments / features。calendar 是交易日列表（YYYY-MM-DD）。

    返回统计信息，其中 first_days 是每只股票在数据集里的第一个交易日（估算上市天数用）。
    """
    if not calendar:
        raise ValueError("日历为空，无法构建数据集")
    cal8 = [c.replace("-", "") for c in calendar]
    cal_idx = {d: i for i, d in enumerate(cal8)}
    df = prep_daily(daily)
    if df.empty:
        raise ValueError("窗口内没有任何沪深 A 股行情")
    df["k"] = df["d"].map(cal_idx)
    n_outside = int(df["k"].isna().sum())
    df = df.dropna(subset=["k"])
    df["k"] = df["k"].astype(np.int64)
    fac = prep_factors(factors)

    (out_dir / "calendars").mkdir(parents=True, exist_ok=True)
    (out_dir / "instruments").mkdir(parents=True, exist_ok=True)
    (out_dir / "calendars" / "day.txt").write_text("\n".join(calendar) + "\n", encoding="utf-8")

    instruments: list[tuple[str, str, str]] = []
    first_days: dict[str, str] = {}
    n_rows = n_no_factor = 0
    for inst, g in df.groupby("inst", sort=True):
        d = g["d"].to_numpy(dtype=np.int64)
        k = g["k"].to_numpy()
        fd = fac.get(inst)
        if fd is None:
            f = np.ones(len(g), dtype=np.float64)
            n_no_factor += len(g)
        else:
            f = qfq_factors(d, fd[0], fd[1])
        start, n = int(k[0]), int(k[-1] - k[0]) + 1
        pos = k - start
        cols = {
            "open": g["open"].to_numpy(dtype=np.float64) * f,
            "high": g["high"].to_numpy(dtype=np.float64) * f,
            "low": g["low"].to_numpy(dtype=np.float64) * f,
            "close": g["close"].to_numpy(dtype=np.float64) * f,
            "volume": g["vol"].to_numpy(dtype=np.float64) * 100.0,      # 手 -> 股
            "amount": g["amount"].to_numpy(dtype=np.float64) * 1000.0,  # 千元 -> 元
            "factor": f,
        }
        fdir = out_dir / "features" / inst.lower()
        for name in FIELDS:
            arr = np.full(n, np.nan, dtype=np.float64)
            arr[pos] = cols[name]
            write_bin(fdir / f"{name}.day.bin", start, arr)
        instruments.append((inst, calendar[start], calendar[int(k[-1])]))
        first_days[inst] = calendar[start]
        n_rows += len(g)

    if bench_bars is not None and len(bench_bars):
        bench = _write_bench(bench_bars, cal_idx, calendar, out_dir)
        if bench:
            instruments.append(bench)

    instruments.sort()
    (out_dir / "instruments" / "all.txt").write_text(
        "".join(f"{i}\t{s}\t{e}\n" for i, s, e in instruments), encoding="utf-8")
    info = {
        "n_instruments": len(instruments),
        "n_stocks": len(first_days),
        "n_rows": n_rows,
        "n_rows_outside_calendar": n_outside,
        "n_rows_without_factor": n_no_factor,
        "calendar_first": calendar[0],
        "calendar_last": calendar[-1],
    }
    log(f"  数据集：{info['n_stocks']} 只股票，{n_rows} 行行情，日历 {calendar[0]} ~ {calendar[-1]}"
        + (f"，{n_no_factor} 行没有复权因子（按 1.0 处理）" if n_no_factor else ""))
    return {"info": info, "first_days": first_days}


def _write_bench(bars: pd.DataFrame, cal_idx: dict[str, int], calendar: list[str], out_dir: Path) -> tuple[str, str, str] | None:
    """指数日线原样写入（不复权，factor 恒为 1）。返回 instruments/all.txt 里的一行，没有可用数据时返回 None。"""
    b = bars.copy()
    b["d"] = b["date"].astype(str).str.replace("-", "", regex=False)
    for name in ("open", "high", "low", "close", "volume", "amount"):
        b[name] = pd.to_numeric(b[name], errors="coerce")
    b = b[b["close"].notna() & (b["close"] > 0)]
    b = b.drop_duplicates("d", keep="last").sort_values("d")
    b = b[b["d"].isin(cal_idx.keys())]
    if b.empty:
        return None
    k = b["d"].map(cal_idx).to_numpy(dtype=np.int64)
    start, n = int(k[0]), int(k[-1] - k[0]) + 1
    pos = k - start
    cols = {name: b[name].to_numpy(dtype=np.float64) for name in ("open", "high", "low", "close", "volume", "amount")}
    cols["factor"] = np.ones(len(b), dtype=np.float64)
    fdir = out_dir / "features" / BENCH.lower()
    for name in FIELDS:
        arr = np.full(n, np.nan, dtype=np.float64)
        arr[pos] = cols[name]
        write_bin(fdir / f"{name}.day.bin", start, arr)
    return BENCH, calendar[start], calendar[int(k[-1])]
