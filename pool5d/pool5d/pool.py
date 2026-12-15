"""股票池：唯一定义、建池与体检。

口径（configs/pool_definition.yaml，建池 / 回测 / 每日推理三处共用）：
  收盘价 > MA60；3% < 当日涨幅 < 9%；0% < 5 日累计涨跌幅 < 12%；
  0.5% < 3 日累计涨跌幅 < 12%；20 日日均成交额 > 2 亿；流通市值 > 30 亿；非 ST。

所有窗口按"个股自身有成交的交易日"计（停牌日跳过）。Qlib 自带的滚动算子是
min_periods=1，停牌日会让窗口在日历上变短，口径不同，所以这里用 numpy 自己算。

除股票池外，同一趟扫描顺带产出两个训练域（R2 对比用）：
  u2 放宽池：收盘 > MA60、涨幅 > 0、5 日涨幅 ∈ (-2%, 20%)、20 日均额 > 1 亿、流通市值 > 30 亿、非 ST
  u3 全市场：非 ST、流通市值 > 30 亿
每个域写成 features/<inst>/<name>.day.bin（1=入选，0=当日有成交但未入选，NaN=未交易）。
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from .config import POOL_CONFIG, Paths, load_config, load_pool_params, load_paths
from .data_ext import classify, read_bin, read_calendar, read_instruments, write_bin

Log = Callable[[str], None]
UNIVERSES = ("pool", "u2", "u3")
FUNNEL_CONDS = ("ma", "pct", "ret_n1", "ret_n2", "amt", "circ_mv")


@dataclass(frozen=True)
class PoolParams:
    ma_window: int = 60
    pct_chg_min: float = 0.03
    pct_chg_max: float = 0.09
    ret_n1: int = 5
    ret_n1_min: float = 0.0
    ret_n1_max: float = 0.12
    ret_n2: int = 3
    ret_n2_min: float = 0.005
    ret_n2_max: float = 0.12
    amount_window: int = 20
    amount_min: float = 2.0e8
    circ_mv_min: float = 3.0e9
    exclude_st: bool = True
    min_listed_days: int = 60
    include_bj: bool = False

    @classmethod
    def from_yaml(cls, path: Optional[Path | str] = None) -> "PoolParams":
        p = load_pool_params(path or POOL_CONFIG)
        return cls(**{k: v for k, v in p.items() if k in cls.__dataclass_fields__})


# ---------------------------------------------------------------- 单只股票的核心计算

def rolling_mean_full(x: np.ndarray, window: int) -> np.ndarray:
    """x 是"有成交的交易日"序列；第 i 位为最近 window 个交易日的均值，不满窗口为 NaN。"""
    return pd.Series(x, dtype=np.float64).rolling(window, min_periods=window).mean().to_numpy()


def rolling_ret(close: np.ndarray, n: int) -> np.ndarray:
    """N 日累计涨跌幅 close_T / close_{T-N} - 1（T-N 不存在时为 NaN）。"""
    out = np.full(len(close), np.nan)
    if len(close) > n:
        out[n:] = close[n:] / close[:-n] - 1.0
    return out


def traded_features(close, amount, circ_mv, is_st, p: PoolParams, listed_offset: int = 0) -> dict[str, np.ndarray]:
    """由某只股票"有成交的交易日"序列算出选股条件用到的全部中间量，只用当日及以前的数据。

    listed_offset：序列起点之前该股已经上市的交易日数。全历史数据集里序列从上市首日开始，恒为 0；
    只保留最近一段的滚动窗口数据集里，老股票的序列从窗口起点开始，要把它在起点之前已上市的天数补进来，
    否则上市天数会从 1 重新数、整段窗口的前 min_listed_days 天都进不了股票池。
    """
    return {
        "close": close,
        "pct": rolling_ret(close, 1),
        "ma": rolling_mean_full(close, p.ma_window),
        "ret_n1": rolling_ret(close, p.ret_n1),
        "ret_n2": rolling_ret(close, p.ret_n2),
        "amt": rolling_mean_full(amount, p.amount_window),
        "circ_mv": circ_mv,
        "is_st": is_st,
        "listed": np.arange(1 + listed_offset, len(close) + 1 + listed_offset),
    }


def _not_st(f: dict, p: PoolParams) -> np.ndarray:
    # is_st 为 NaN 表示该日不在 ST 数据覆盖范围内，无法确认"非 ST"，一律剔除
    return f["is_st"] == 0 if p.exclude_st else np.ones(len(f["close"]), dtype=bool)


def _cond(f: dict, p: PoolParams) -> dict[str, np.ndarray]:
    """股票池的 6 个价格/流动性/规模条件（不含隐含条件），漏斗统计与入池共用。"""
    return {
        "ma": f["close"] > f["ma"],
        "pct": (f["pct"] > p.pct_chg_min) & (f["pct"] < p.pct_chg_max),
        "ret_n1": (f["ret_n1"] > p.ret_n1_min) & (f["ret_n1"] < p.ret_n1_max),
        "ret_n2": (f["ret_n2"] > p.ret_n2_min) & (f["ret_n2"] < p.ret_n2_max),
        "amt": f["amt"] > p.amount_min,
        "circ_mv": f["circ_mv"] > p.circ_mv_min,
    }


def _base(f: dict, p: PoolParams) -> np.ndarray:
    """隐含条件：上市满 N 个交易日、非 ST、流通市值已知。"""
    return (f["listed"] >= p.min_listed_days) & _not_st(f, p) & ~np.isnan(f["circ_mv"])


def rule_pool(f: dict, p: PoolParams) -> np.ndarray:
    m = _base(f, p)
    for c in _cond(f, p).values():
        m &= c
    return m


def rule_u2(f: dict, p: PoolParams) -> np.ndarray:
    return (
        _base(f, p)
        & (f["close"] > f["ma"])
        & (f["pct"] > 0)
        & (f["ret_n1"] > -0.02) & (f["ret_n1"] < 0.20)
        & (f["amt"] > 1.0e8)
    )


def rule_u3(f: dict, p: PoolParams) -> np.ndarray:
    return _base(f, p) & (f["circ_mv"] > p.circ_mv_min)


RULES = {"pool": rule_pool, "u2": rule_u2, "u3": rule_u3}


def read_field(fdir: Path, name: str, start: int, n: int) -> np.ndarray:
    """读 features/<inst>/<name>.day.bin 并对齐到 [start, start+n) 的日历区间；文件不存在时全 NaN。"""
    out = np.full(n, np.nan)
    f = fdir / f"{name}.day.bin"
    if not f.exists():
        return out
    s, v = read_bin(f)
    lo, hi = max(start, s), min(start + n, s + len(v))
    if hi > lo:
        out[lo - start : hi - start] = v[lo - s : hi - s]
    return out


def eval_instrument(fdir: Path, p: PoolParams, listed_offset: int = 0) -> Optional[tuple[int, int, np.ndarray, dict, dict[str, np.ndarray]]]:
    """单只股票。

    返回 (日历起始下标, close 字段长度, 有成交日的日历下标, 中间量, {域名: 按有成交日对齐的布尔数组})。
    """
    if not (fdir / "close.day.bin").exists():
        return None
    start, close = read_bin(fdir / "close.day.bin")
    traded = ~np.isnan(close)
    amount = read_field(fdir, "amount", start, len(close))[traded]
    circ_mv = read_field(fdir, "circ_mv", start, len(close))[traded]
    is_st = read_field(fdir, "is_st", start, len(close))[traded]
    f = traded_features(close[traded].astype(np.float64), amount.astype(np.float64), circ_mv.astype(np.float64), is_st, p,
                        listed_offset)
    masks = {name: rule(f, p) for name, rule in RULES.items()}
    return start, len(close), np.flatnonzero(traded) + start, f, masks


def target_instruments(ext_dir: Path, p: PoolParams) -> list[str]:
    kinds = {"stock"} | ({"bj"} if p.include_bj else set())
    return [i[0] for i in read_instruments(ext_dir) if classify(i[0]) in kinds]


def feature_dir(ext_dir: Path, inst: str) -> Path:
    return ext_dir / "features" / inst.lower()


# ---------------------------------------------------------------- 全市场扫描

@dataclass
class ScanResult:
    detail: pd.DataFrame       # 股票池明细：trade_date, inst, close, pct_chg, ret5, ret3, amt20, circ_mv
    daily_size: pd.DataFrame   # 每个交易日的池规模：trade_date, pool, u2, u3
    funnel: pd.DataFrame       # 按年的漏斗通过率（分母 = 满足隐含条件的有成交 股票·日）
    n_instruments: int = 0


def scan_universes(ext_dir: Path, p: PoolParams, write: bool = True, stats_start: str = "2012-01-01",
                   log: Log = print, listed_offsets: Optional[dict[str, int]] = None) -> ScanResult:
    """一趟扫描：写 pool/u2/u3 字段，收集股票池明细、逐日池规模与漏斗计数。

    listed_offsets：{股票: 序列起点之前已上市的交易日数}，缺省（None）即全历史数据集的口径，见 traded_features。
    """
    cal = read_calendar(ext_dir)
    k0 = bisect_left(cal, stats_start)   # stats_start 及之后的第一个交易日
    years = np.array([int(d[:4]) for d in cal])
    uy = [y for y in sorted(set(years.tolist())) if y >= years[k0]]
    ypos = {y: k for k, y in enumerate(uy)}
    size = {u: np.zeros(len(cal), dtype=np.int64) for u in UNIVERSES}
    single = {c: np.zeros(len(uy), dtype=np.int64) for c in FUNNEL_CONDS}
    both = np.zeros(len(uy), dtype=np.int64)
    base_n = np.zeros(len(uy), dtype=np.int64)
    details = []
    n_done = 0
    for inst in target_instruments(ext_dir, p):
        res = eval_instrument(feature_dir(ext_dir, inst), p, (listed_offsets or {}).get(inst, 0))
        if res is None:
            continue
        start, n_close, ti, f, masks = res
        traded_rel = ti - start
        for name in UNIVERSES:
            size[name][ti] += masks[name]
            if write:
                arr = np.full(n_close, np.nan)
                arr[traded_rel] = masks[name]
                write_bin(feature_dir(ext_dir, inst) / f"{name}.day.bin", start, arr)
        m = masks["pool"]
        if m.any():
            details.append(pd.DataFrame({
                "inst": inst,
                "k": ti[m],
                "close": f["close"][m], "pct_chg": f["pct"][m],
                "ret5": f["ret_n1"][m], "ret3": f["ret_n2"][m],
                "amt20": f["amt"][m], "circ_mv": f["circ_mv"][m],
            }))
        # 漏斗：只统计 stats_start 之后的 股票·日
        if len(ti) and ti[-1] >= k0:
            sel = (ti >= k0) & _base(f, p)
            if sel.any():
                yr = np.array([ypos[years[k]] for k in ti[sel]])
                base_n += np.bincount(yr, minlength=len(uy))
                for name, c in _cond(f, p).items():
                    single[name] += np.bincount(yr[c[sel]], minlength=len(uy))
                both += np.bincount(yr[m[sel]], minlength=len(uy))
        n_done += 1
    daily = pd.DataFrame({"trade_date": cal, **{u: size[u] for u in UNIVERSES}})
    funnel = pd.DataFrame({"year": uy, "base_stock_days": base_n})
    for name in FUNNEL_CONDS:
        funnel[name] = np.where(base_n > 0, single[name] / np.maximum(base_n, 1), np.nan)
    funnel["all"] = np.where(base_n > 0, both / np.maximum(base_n, 1), np.nan)
    if details:
        detail = pd.concat(details, ignore_index=True)
        detail.insert(0, "trade_date", [cal[k] for k in detail["k"]])
        detail = detail.drop(columns=["k"]).sort_values(["trade_date", "inst"]).reset_index(drop=True)
    else:
        detail = pd.DataFrame(columns=["trade_date", "inst", "close", "pct_chg", "ret5", "ret3", "amt20", "circ_mv"])
    log(f"  已扫描 {n_done} 只沪深 A 股（写 bin={write}）")
    return ScanResult(detail=detail, daily_size=daily, funnel=funnel, n_instruments=n_done)


def size_by_year(daily_size: pd.DataFrame, start_date: str = "2012-01-01") -> pd.DataFrame:
    d = daily_size[daily_size["trade_date"] >= start_date].copy()
    d["year"] = d["trade_date"].str[:4]
    g = d.groupby("year")["pool"]
    out = pd.DataFrame({
        "trading_days": g.size(),
        "pool_stock_days": g.sum().astype(np.int64),
        "avg_pool_size": g.mean(),
        "median_pool_size": g.median(),
        "min_pool_size": g.min().astype(np.int64),
        "max_pool_size": g.max().astype(np.int64),
        "days_pool_lt_10": d.assign(s=d["pool"] < 10).groupby("year")["s"].sum().astype(np.int64),
        "avg_u2_size": d.groupby("year")["u2"].mean(),
        "avg_u3_size": d.groupby("year")["u3"].mean(),
    }).reset_index()
    return out


def pool_on_date(ext_dir: Path, date: str, p: PoolParams, listed_offsets: Optional[dict[str, int]] = None) -> pd.DataFrame:
    """单个交易日的股票池明细（每日推理用），与建池走完全相同的代码路径。"""
    cal = read_calendar(ext_dir)
    day = date if "-" in date else f"{date[:4]}-{date[4:6]}-{date[6:]}"
    k = bisect_left(cal, day)
    if k >= len(cal) or cal[k] != day:
        raise ValueError(f"{day} 不是交易日（日历最后一天是 {cal[-1]}）")
    rows = []
    for inst in target_instruments(ext_dir, p):
        res = eval_instrument(feature_dir(ext_dir, inst), p, (listed_offsets or {}).get(inst, 0))
        if res is None:
            continue
        _start, _n, ti, f, masks = res
        hit = masks["pool"] & (ti == k)
        if not hit.any():
            continue
        i = int(np.flatnonzero(hit)[0])
        rows.append({
            "trade_date": day, "inst": inst,
            "close": f["close"][i], "pct_chg": f["pct"][i], "ret5": f["ret_n1"][i],
            "ret3": f["ret_n2"][i], "amt20": f["amt"][i], "circ_mv": f["circ_mv"][i],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 子命令

def cmd_build(cfg: dict, paths: Paths, params_path: Optional[str] = None, log: Log = print,
              listed_offsets: Optional[dict[str, int]] = None) -> ScanResult:
    """建池 + 体检：写 pool/u2/u3 字段，落盘明细表、逐日规模、按年统计。"""
    p = PoolParams.from_yaml(params_path)
    res = scan_universes(paths.ext_dir, p, write=True, log=log, listed_offsets=listed_offsets)
    paths.pool_dir.mkdir(parents=True, exist_ok=True)
    res.detail.to_parquet(paths.pool_dir / "pool.parquet", index=False)
    res.daily_size.to_parquet(paths.pool_dir / "pool_size_daily.parquet", index=False)
    size = size_by_year(res.daily_size)
    size.to_csv(paths.pool_dir / "pool_size_by_year.csv", index=False)
    res.funnel.to_csv(paths.pool_dir / "pool_funnel_by_year.csv", index=False)
    log("  池规模（按年）：\n" + size.to_string(index=False))
    log("  漏斗通过率（按年，分母 = 上市满 N 日/非ST/流通市值已知 的有成交 股票·日）：\n"
        + res.funnel.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return res


def load_pool(paths: Paths) -> pd.DataFrame:
    return pd.read_parquet(paths.pool_dir / "pool.parquet")


def main(args) -> int:
    cfg = load_config(getattr(args, "config", None))
    paths = load_paths(cfg)
    p = PoolParams.from_yaml(args.params)
    print(f"建池：{paths.ext_dir}\n口径：{p}")
    if args.no_write:
        res = scan_universes(paths.ext_dir, p, write=False)
        print("  池规模（按年，未落盘）：\n" + size_by_year(res.daily_size).to_string(index=False))
        return 0
    cmd_build(cfg, paths, params_path=args.params)
    return 0
