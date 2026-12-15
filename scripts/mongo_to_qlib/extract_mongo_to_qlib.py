"""Extract complete A-share daily data from TradingAgents-CN MongoDB into
per-instrument CSVs, formatted for qlib's ``scripts/dump_bin.py``.

Source: mongodb ``stock_daily_quotes`` (data_source=tushare, period=daily)
        mongodb ``index_daily_quotes`` (data_source=tushare-index)

--adjust qfq (default): 读时前复权，复用 TradingAgents-CN 的
``app/services/stock_adjust_service.daily_scale_factors``（官方 pre_close(D) vs
close(D-1) 推事件因子，累计锚定各标的最新交易日=1.0）。OHLC ×因子写入，
factor 列为前复权因子（raw = adj / factor），volume/amount 保持原始值。
--adjust none: 未复权原值导出。

Output layout (one CSV per instrument, named e.g. ``sh600519.csv``):
    columns: date, open, high, low, close, volume, amount[, factor]

Usage:
    python extract_mongo_to_qlib.py [--adjust qfq|none] [--out-dir <dir>] [--workers 8]

Connection defaults are read from ``E:/AIProject/TradingAgents-CN/.env``
(MONGO_URI / MONGO_DB); CLI args override.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import pymongo

TRADINGAGENTS_ENV = Path("E:/AIProject/TradingAgents-CN/.env")
ADJUST_SERVICE = Path("E:/AIProject/TradingAgents-CN/app/services/stock_adjust_service.py")
FIELDS = ["open", "high", "low", "close", "volume", "amount"]
STOCK_PROJECTION = {
    "_id": 0,
    "trade_date": 1,
    "full_symbol": 1,
    "pre_close": 1,
    **{f: 1 for f in FIELDS},
}
SYMBOL_RE = re.compile(r"^\d{6}$")

_adjust_mod = None


def load_adjust_service():
    """Load TradingAgents-CN's pure-function adjust service standalone (no package deps).

    加载时一次性打上伪事件防护（f>1 或 f<=0.05 判为 mongo 缺口/坏行产生的假因子，
    跳过不调——宁少调勿错调）。必须只包装一次：normalize 由多线程并发调用，
    每股动态替换会造成 guard 互相嵌套直至 RecursionError。"""
    global _adjust_mod
    if _adjust_mod is None:
        spec = importlib.util.spec_from_file_location("stock_adjust_service", ADJUST_SERVICE)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _orig = mod.event_factor

        def _guarded_event_factor(pre_close, prev_close, deviation=0.005):
            f = _orig(pre_close, prev_close, deviation)
            if f is not None and not (0.05 < f <= 1.0):
                stats_guarded.append(1)
                return None
            return f

        mod.event_factor = _guarded_event_factor
        _adjust_mod = mod
    return _adjust_mod


def read_env_defaults() -> Dict[str, str]:
    """Read mongo connection defaults from the TradingAgents-CN .env file."""
    defaults = {"uri": None, "db": "tradingagentscn"}
    if TRADINGAGENTS_ENV.exists():
        for line in TRADINGAGENTS_ENV.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^MONGO(?:DB)?_(?:URI|CONNECTION_STRING)=(\S+)$", line.strip())
            if m:
                defaults["uri"] = m.group(1)
            m = re.match(r"^MONGO(?:DB)?_DATABASE(?:_NAME)?=(\S+)$", line.strip())
            if m:
                defaults["db"] = m.group(1)
    return defaults


def market_of(symbol: str) -> str:
    """Derive exchange suffix from the 6-digit code."""
    if symbol.startswith(("60", "68")):
        return "SH"  # 沪主板 / 科创板
    if symbol.startswith(("00", "30")):
        return "SZ"  # 深主板 / 创业板
    return "BJ"  # 北交所 (83xxxx / 92xxxx)


def instrument_name(symbol: str) -> str:
    return f"{market_of(symbol).lower()}{symbol}"


def index_name(code: str) -> str:
    """Map an index code to an instrument filename stem."""
    if code.startswith("000"):
        return f"sh{code}"  # 上证系列指数
    if code.startswith("399"):
        return f"sz{code}"  # 深证系列指数
    return code.lower().replace(".", "")  # 如 H00922 -> h00922


def normalize(df: pd.DataFrame, adjust: str, inst_name: str = "", factor_src=None) -> pd.DataFrame:
    """Clean one instrument's rows into the dump_bin CSV schema (optionally 前复权)."""
    df = df.rename(columns={"trade_date": "date"})
    df["date"] = df["date"].astype(str).str.replace("-", "", regex=False)
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    for f in FIELDS:
        df[f] = pd.to_numeric(df[f], errors="coerce")
    df = df.dropna(subset=["date", "close"])
    df = df[df["close"] > 0]
    df = df.drop_duplicates(subset="date", keep="last")
    df = df.sort_values("date").reset_index(drop=True)

    if adjust == "qfq":
        if factor_src is not None:
            # 官方 adj_factor 源（全历史权威口径）
            f_arr, missing = factor_src.lookup(inst_name, df["date"].dt.strftime("%Y%m%d").astype("int64").values)
            if f_arr is None:
                warn = f"no official factors for {inst_name}"
                stats_guarded.append(missing)
                df["factor"] = 1.0
            else:
                df["factor"] = f_arr
        else:
            # 复用 TradingAgents-CN 的读时前复权（服务已在加载时打上伪事件防护）。
            # 注意：该方法依赖 mongo 行内 pre_close 为除权基准价，2014 年中以前的
            # 历史里该前提大多不成立（见 crosscheck 对拍），仅适合近期窗口场景。
            svc = load_adjust_service()
            recs = df[["date", "close", "pre_close"]].copy()
            recs["trade_date"] = recs["date"].dt.strftime("%Y-%m-%d")
            factors = svc.daily_scale_factors(recs.to_dict("records"))
            df["factor"] = df["date"].dt.strftime("%Y-%m-%d").map(factors).fillna(1.0)
            n_events = int((df["factor"].diff().fillna(0) != 0).sum())
            stats_qfq.append(n_events)
        for f in ("open", "high", "low", "close"):
            df[f] = df[f] * df["factor"]
        df = df[["date", *FIELDS, "factor"]]
    else:
        df = df[["date", *FIELDS]]
    return df


stats_qfq: List[int] = []
stats_guarded: List[int] = []  # 每标的被防护拦下的伪事件数（f>1 / f<=0.05）


class OfficialFactors:
    """tushare adj_factor 离线库（fetch_adj_factors.py 产出）。

    per-symbol 紧凑存储：升序 int32 日期(YYYYMMDD) + float 因子，
    searchsorted 查找 + 前向填充；qfq 因子 = F(t)/F(该标的最末交易日)。"""

    def __init__(self, path: Path):
        import numpy as np
        import pyarrow.parquet as pq

        self._np = np
        grouped: Dict[str, Tuple[List[int], List[float]]] = {}
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=2_000_000, columns=["ts_code", "trade_date", "adj_factor"]):
            chunk = batch.to_pandas().dropna(subset=["adj_factor"])
            for ts_code, d, f in zip(chunk["ts_code"].values, chunk["trade_date"].values, chunk["adj_factor"].values):
                code6 = re.sub(r"\D", "", str(ts_code))
                mkt = str(ts_code).split(".")[-1].lower() if "." in str(ts_code) else ""
                key = f"{mkt}{code6}"
                g = grouped.setdefault(key, ([], []))
                g[0].append(int(str(d).replace("-", "")))
                g[1].append(float(f))
        self._store: Dict[str, Tuple[Any, Any]] = {}
        for key, (dates, factors) in grouped.items():
            order = self._np.argsort(dates, kind="stable")
            self._store[key] = (
                self._np.asarray(dates, dtype="int64")[order],
                self._np.asarray(factors, dtype="float64")[order],
            )
        print(f"official factors: {len(self._store)} symbols loaded")

    def qfq_series(self, inst_name: str) -> Optional[Tuple[Any, Any, float]]:
        arr = self._store.get(inst_name)
        if arr is None:
            return None
        dates, factors = arr
        anchor = float(factors[-1])
        return dates, factors, anchor

    def lookup(self, inst_name: str, date_ints: Any) -> Tuple[Any, Any]:
        """日期数组 → (qfq因子数组, 未命中数)。命中失败用前值填充（f>0 才有效）。"""
        np = self._np
        s = self.qfq_series(inst_name)
        if s is None:
            return None, len(date_ints)
        dates, factors, anchor = s
        pos = np.searchsorted(dates, date_ints, side="right") - 1
        valid = pos >= 0
        f = np.where(valid, factors[np.clip(pos, 0, len(factors) - 1)], 1.0)
        f = f / anchor if anchor > 0 else np.full_like(f, 1.0)
        return f, int((~valid).sum())


def fetch_instrument(coll, query: Dict, out_path: Path, adjust: str = "qfq", factor_src=None) -> Tuple[str, int, Optional[str], Optional[str], str]:
    """Fetch rows for one instrument and write its CSV. Returns (name, rows, start, end, warn)."""
    name = out_path.stem
    for attempt in range(3):
        try:
            cursor = (
                coll.find(query, STOCK_PROJECTION)
                .sort("trade_date", 1)
                .batch_size(2048)
            )
            df = pd.DataFrame(list(cursor))
            break
        except pymongo.PyMongoError as e:
            if attempt == 2:
                return name, 0, None, None, f"FAILED: {e}"
            time.sleep(2 * (attempt + 1))
    if df.empty:
        return name, 0, None, None, "no rows"

    warn = ""
    suffix = None
    if "full_symbol" in df.columns and df["full_symbol"].notna().any():
        fs = str(df["full_symbol"].dropna().iloc[0])
        if "." in fs:
            suffix = fs.split(".")[-1].upper()
        expect = market_of(re.sub(r"\D", "", name) or name)
        if suffix and suffix != expect and suffix != "CSI":
            warn = f"full_symbol suffix {suffix} != derived {expect}"
    df = normalize(df, adjust, name, factor_src)
    if df.empty:
        return name, 0, None, None, warn or "empty after clean"

    df.to_csv(out_path, index=False)
    return (
        name,
        len(df),
        df["date"].min().strftime("%Y-%m-%d"),
        df["date"].max().strftime("%Y-%m-%d"),
        warn,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adjust", default="qfq", choices=["qfq", "none"], help="qfq=前复权(默认); none=未复权")
    parser.add_argument("--factor-file", default=None, type=Path,
                        help="官方 adj_factor parquet（fetch_adj_factors.py 产出）；给出则优先于 pre_close 推导")
    parser.add_argument("--out-dir", default=None, type=Path)
    parser.add_argument("--mongo-uri", default=None)
    parser.add_argument("--db", default=None)
    parser.add_argument("--workers", default=8, type=int)
    args = parser.parse_args()
    if args.out_dir is None:
        if args.adjust != "qfq":
            suffix = "csv_cache_raw"
        else:
            suffix = "csv_cache_qfq_official" if args.factor_file else "csv_cache_qfq"
        args.out_dir = Path(f"E:/AIProject/Qlib/data/mongo_extract/{suffix}")

    factor_src = None
    if args.factor_file:
        factor_src = OfficialFactors(args.factor_file)

    env = read_env_defaults()
    uri = args.mongo_uri or env["uri"]
    dbname = args.db or env["db"]
    if not uri:
        print("ERROR: mongo uri not found; pass --mongo-uri", file=sys.stderr)
        return 2
    uri = uri.replace("mongodb:27017", "127.0.0.1:27017")  # 容器内服务名 -> 本机映射端口

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    client = pymongo.MongoClient(uri, serverSelectionTimeoutMS=10000)
    client.admin.command("ping")
    db = client[dbname]
    sdq = db["stock_daily_quotes"]
    idq = db["index_daily_quotes"]
    cal = db["trade_calendar"]
    print(f"connected: db={dbname}")

    latest = sdq.find_one({"period": "daily", "data_source": "tushare"}, sort=[("trade_date", -1)])
    print(f"latest trade_date in mongo: {latest['trade_date']}")

    # ---- stocks ----
    symbols = [s for s in sdq.distinct("symbol", {"period": "daily", "data_source": "tushare"}) if SYMBOL_RE.match(s)]
    symbols.sort()
    print(f"symbols to extract: {len(symbols)}")

    t0 = time.time()
    stats: List[Tuple[str, int, Optional[str], Optional[str], str]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                fetch_instrument,
                sdq,
                {"symbol": s, "period": "daily", "data_source": "tushare"},
                out_dir / f"{instrument_name(s)}.csv",
                args.adjust,
                factor_src,
            ): s
            for s in symbols
        }
        done = 0
        for fut in as_completed(futures):
            stats.append(fut.result())
            done += 1
            if done % 500 == 0:
                print(f"  stocks {done}/{len(symbols)} elapsed={time.time() - t0:.0f}s")
    failed = [r for r in stats if r[1] == 0 and r[4].startswith("FAILED")]
    warned = [r for r in stats if r[4] and not r[4].startswith("FAILED")]
    empty = [r for r in stats if r[1] == 0 and not r[4].startswith("FAILED")]
    for r in failed:
        print(f"  FAILED {r[0]}: {r[4]}", file=sys.stderr)
    for r in warned:
        print(f"  warn {r[0]}: {r[4]}")
    if empty:
        print(f"  {len(empty)} instruments had no usable rows: {[r[0] for r in empty][:10]} ...")

    # ---- indexes ----
    idx_stats: List[Tuple[str, int, Optional[str], Optional[str], str]] = []
    idx_codes = sorted(c for c in idq.distinct("code") if SYMBOL_RE.match(c) or re.match(r"^H\d+$", c))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                fetch_instrument,
                idq,
                {"code": c, "period": "daily", "data_source": "tushare-index"},
                out_dir / f"{index_name(c)}.csv",
                "none",  # 指数无除权概念，不做复权
            ): c
            for c in idx_codes
        }
        for fut in as_completed(futures):
            idx_stats.append(fut.result())
    for r in sorted(idx_stats):
        print(f"  index {r[0]}: rows={r[1]} {r[2]} -> {r[3]} {r[4]}")

    # ---- calendar cross-check: observed dates vs trade_calendar ----
    all_dates = set()
    for p in out_dir.glob("*.csv"):
        with p.open() as f:
            f.readline()  # header
            for line in f:
                all_dates.add(line.split(",", 1)[0][:10])
    cal_dates = {
        d["cal_date"][:10]
        for d in cal.find({"is_open": True, "exchange": "SSE"}, {"cal_date": 1})
    }
    not_in_cal = sorted(all_dates - cal_dates)
    print(f"calendar: observed={len(all_dates)} trade_calendar={len(cal_dates)} data-days missing from calendar={len(not_in_cal)}")
    if not_in_cal:
        print(f"  e.g. {not_in_cal[:5]}")

    total_rows = sum(r[1] for r in stats)
    summary = {
        "mongo_db": dbname,
        "extracted_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "latest_trade_date": latest["trade_date"],
        "stock_instruments": sum(1 for r in stats if r[1] > 0),
        "stock_rows": total_rows,
        "index_instruments": sum(1 for r in idx_stats if r[1] > 0),
        "index_rows": sum(r[1] for r in idx_stats),
        "calendar_observed_days": len(all_dates),
        "days_missing_from_trade_calendar": len(not_in_cal),
        "empty_instruments": [r[0] for r in empty],
        "adjust": args.adjust,
        "factor_source": ("official_adj_factor" if args.factor_file else ("pre_close_derived" if args.adjust == "qfq" else "none")),
        "qfq_event_count": sum(stats_qfq) if (args.adjust == "qfq" and not args.factor_file) else None,
        "qfq_guarded_pseudo_events": len(stats_guarded) if (args.adjust == "qfq" and not args.factor_file) else None,
        "qfq_factor_missing_lookups": len(stats_guarded) if args.factor_file else None,
        "note": (
            (
                "前复权（官方 tushare adj_factor，锚定各标的最新交易日）；factor=前复权因子，"
                "raw=adj/factor；volume/amount 为原始值"
                if args.factor_file
                else "前复权（pre_close 事件因子推导，仅近期窗口可靠，全历史请用 --factor-file）；"
                     "factor=前复权因子，raw=adj/factor；volume/amount 为原始值"
            )
            if args.adjust == "qfq"
            else "未复权原始价（mongo adjust=none）"
        ),
    }
    (out_dir / "_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"done in {time.time() - t0:.0f}s | stocks={summary['stock_instruments']} rows={total_rows} | {out_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
