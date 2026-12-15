"""数据与特征校验：Phase 0 闸口的验证项，也是日常更新数据后的回归检查。

  mirror   扩展数据集里的行情字段与基础数据集逐字节一致
  ext      扩展字段对账：随机抽 股票·日，用 qlib 读扩展字段，与 Tushare 原始值比较
  st       ST 标记对账：stock_st 有记录的日子 is_st = 1，覆盖范围内没有记录的日子 is_st = 0
  label    标签对齐：特征仓库的 LABEL0 等于直接读 open.day.bin 算出的 open[T+6] / open[T+1] - 1
  feature  特征一致性：特征仓库某日的特征，与当日用表达式即时重算的结果一致
  scale    缩放不变性：行情与复权因子同乘一个常数（相当于前复权锚点变化）后，F158X 特征不变
  pool     股票池复算：用 pandas 独立重算若干股票的全历史入池标记，与 pool.day.bin 逐日比较

用法：python -m pool5d validate [--checks mirror,ext,st,label,feature,scale,pool]
报告：data/pool5d/reports/validation.md；任一项不通过时退出码为 1。
"""

from __future__ import annotations

import filecmp
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from .config import Paths, load_config, load_paths
from .data_ext import BIN_FIELDS, classify, read_bin, read_calendar, read_instruments, ts_to_inst, write_bin

Log = Callable[[str], None]
BASE_FIELDS = ("open", "high", "low", "close", "volume", "amount", "factor")
CHECKS = ("mirror", "ext", "st", "label", "feature", "scale", "pool")
RTOL = 1e-5          # float32 落盘带来的相对误差在 1e-7 量级
LABEL_ATOL = 2e-7    # 标签 = 开盘价比值 − 1：比值在 1 附近，float32 的 1 ulp ≈ 6e-8，相减后是绝对的舍入误差


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str


def _iso(day) -> str:
    return str(pd.Timestamp(day).date())


def _sample_raw_rows(part_dir: Path, n: int, rng: np.random.Generator, min_date: str = "20120101",
                     n_parts: int = 12) -> pd.DataFrame:
    """从补采分片里随机抽 n 行：先随机挑分片再在分片内抽样，不必把整表读进内存。"""
    files = sorted(p for p in Path(part_dir).glob("part_*.parquet") if p.stem.split("_")[1] >= min_date)
    if not files:
        raise FileNotFoundError(f"{part_dir} 下没有 {min_date} 之后的补采分片")
    idx = rng.choice(len(files), size=min(n_parts, len(files)), replace=False)
    df = pd.concat([pd.read_parquet(files[i]) for i in idx], ignore_index=True)
    # Tushare 的表里还有北交所股票、B 股、基金等，扩展数据集只给沪深 A 股建了 bin，抽样时排除
    keep = df["ts_code"].astype(str).map(lambda c: classify(ts_to_inst(c)) == "stock").to_numpy()
    df = df[keep]
    df = df.assign(trade_date=df["trade_date"].astype(str))
    df["day"] = df["trade_date"].str[:4] + "-" + df["trade_date"].str[4:6] + "-" + df["trade_date"].str[6:8]
    return df.iloc[rng.choice(len(df), size=min(n, len(df)), replace=False)].reset_index(drop=True)


def _query_by_instrument(rows: pd.DataFrame, fields: Sequence[str]) -> pd.DataFrame:
    """按股票分组，用 qlib 一次性读出每只股票 [最早抽样日, 最晚抽样日] 的指定字段。rows 需有 inst、day 两列。"""
    from qlib.data import D

    frames = []
    for inst, g in rows.dropna(subset=["day"]).groupby("inst"):
        days = sorted(g["day"].unique())
        got = D.features([inst], list(fields), start_time=days[0], end_time=days[-1], freq="day")
        frames.append(got)
    return pd.concat(frames) if frames else pd.DataFrame()


# ---------------------------------------------------------------- 行情镜像


def check_mirror(paths: Paths, rng: np.random.Generator, log: Log = print, n: int = 60) -> CheckResult:
    """扩展数据集的日历、标的表与行情字段 bin 应与基础数据集逐字节一致。"""
    base, ext = paths.base_dir, paths.ext_dir
    bad: list[str] = []
    for rel in ("calendars/day.txt", "instruments/all.txt"):
        if not filecmp.cmp(base / rel, ext / rel, shallow=False):
            bad.append(rel)
    insts = [i[0] for i in read_instruments(ext) if classify(i[0]) == "stock"]
    sample = rng.choice(insts, size=min(n, len(insts)), replace=False)
    n_cmp = 0
    for inst in sample:
        for f in BASE_FIELDS:
            src = base / "features" / inst.lower() / f"{f}.day.bin"
            dst = ext / "features" / inst.lower() / f"{f}.day.bin"
            if not dst.exists():
                bad.append(f"{inst}.{f} 缺失")
            else:
                n_cmp += 1
                if not filecmp.cmp(src, dst, shallow=False):
                    bad.append(f"{inst}.{f}")
    filecmp.clear_cache()
    detail = f"日历、标的表一致；抽查 {len(sample)} 只股票 × {len(BASE_FIELDS)} 个行情字段共 {n_cmp} 个 bin，不一致 {len(bad)} 个"
    if bad:
        detail += "：" + "，".join(bad[:8])
    return CheckResult("mirror", not bad, detail)


# ---------------------------------------------------------------- 扩展字段


def check_ext(paths: Paths, rng: np.random.Generator, log: Log = print, n: int = 200) -> list[CheckResult]:
    """qlib 读到的扩展字段 = Tushare 原始值 × 单位换算。"""
    results = []
    for table in ("daily_basic", "stk_limit"):
        cols = [(c, f, s) for t, c, f, s in BIN_FIELDS if t == table]
        rows = _sample_raw_rows(paths.ext_raw_dir / table, n, rng)
        rows["inst"] = rows["ts_code"].map(ts_to_inst)
        got = _query_by_instrument(rows, [f"${f}" for _c, f, _s in cols])
        by_day = {d: g.droplevel("datetime") for d, g in got.groupby(level="datetime")} if len(got) else {}   # 索引只剩 instrument
        n_cmp = n_bad = n_miss = 0
        worst = 0.0
        examples: list[str] = []
        for r in rows.itertuples():
            g = by_day.get(pd.Timestamp(r.day))
            for col, fname, scale in cols:
                n_cmp += 1
                raw = getattr(r, col)
                if g is None or r.inst not in g.index:
                    n_miss += 1
                    examples.append(f"{r.inst} {r.day} {fname}: qlib 无数据")
                    continue
                a = float(g.loc[r.inst, f"${fname}"])
                b = float(raw) * scale
                if pd.isna(a) or pd.isna(b):
                    if not (pd.isna(a) and pd.isna(b)):
                        n_bad += 1
                        examples.append(f"{r.inst} {r.day} {fname}: qlib={a} 原始={b}")
                    continue
                rel = abs(a - b) / max(abs(b), 1e-9)
                worst = max(worst, rel)
                if rel > RTOL:
                    n_bad += 1
                    examples.append(f"{r.inst} {r.day} {fname}: qlib={a:.6g} 原始={b:.6g}")
        detail = (f"抽查 {len(rows)} 个 股票·日 × {len(cols)} 个字段共 {n_cmp} 个值：不一致 {n_bad}，qlib 无数据 {n_miss}，"
                  f"最大相对误差 {worst:.2e}")
        if examples:
            detail += "；" + "；".join(examples[:5])
        results.append(CheckResult(f"ext:{table}", n_bad == 0 and n_miss == 0, detail))
    return results


def check_st(paths: Paths, rng: np.random.Generator, log: Log = print, n: int = 150) -> CheckResult:
    """stock_st 有记录的 股票·日 is_st 应为 1；同一时期普通股票应为 0。"""
    st = pd.concat([pd.read_parquet(p) for p in sorted((paths.ext_raw_dir / "stock_st").glob("st_*.parquet"))],
                   ignore_index=True)
    st["trade_date"] = st["trade_date"].astype(str)
    keys = set(zip(st["ts_code"].astype(str), st["trade_date"]))
    pos = st[st["ts_code"].astype(str).map(lambda c: classify(ts_to_inst(c)) == "stock")]
    pos = pos.iloc[rng.choice(len(pos), size=min(n, len(pos)), replace=False)].copy()
    pos["expect"] = 1.0
    base = _sample_raw_rows(paths.ext_raw_dir / "daily_basic", n * 6, rng, min_date="20110101")
    neg = base[~base[["ts_code", "trade_date"]].apply(tuple, axis=1).isin(keys)].head(n).copy()
    neg["expect"] = 0.0
    rows = pd.concat([pos, neg], ignore_index=True)
    rows["inst"] = rows["ts_code"].map(ts_to_inst)
    rows["day"] = rows["trade_date"].astype(str).str[:4] + "-" + rows["trade_date"].astype(str).str[4:6] + "-" + rows["trade_date"].astype(str).str[6:8]
    got = _query_by_instrument(rows, ["$is_st"])
    by_day = {d: g.droplevel("datetime") for d, g in got.groupby(level="datetime")} if len(got) else {}   # 索引只剩 instrument
    n_cmp = n_bad = 0
    examples: list[str] = []
    for r in rows.itertuples():
        n_cmp += 1
        g = by_day.get(pd.Timestamp(r.day))
        a = np.nan if g is None or r.inst not in g.index else float(g.loc[r.inst, "$is_st"])
        if not (a == r.expect):
            n_bad += 1
            examples.append(f"{r.inst} {r.day}: is_st={a} 期望={r.expect}")
    detail = f"ST 记录 {len(pos)} 条 + 普通股票·日 {len(neg)} 条，共 {n_cmp} 个值，不一致 {n_bad} 个"
    if examples:
        detail += "；" + "；".join(examples[:5])
    return CheckResult("st", n_bad == 0, detail)


# ---------------------------------------------------------------- 特征仓库

def _store_part(paths: Paths, year: int) -> Path:
    return paths.feature_dir / "store" / "f158x" / f"year={year}" / "part.parquet"


def _read_indexed(path: Path, columns: Sequence[str], filters=None) -> pd.DataFrame:
    """读 parquet 并保证 instrument / datetime 是普通列（它们在文件里是索引）。"""
    df = pd.read_parquet(path, columns=list(columns), filters=filters)
    if "instrument" not in df.columns:
        df = df.reset_index()
    return df


def check_label(paths: Paths, rng: np.random.Generator, log: Log = print, years: Sequence[int] = (2013, 2016, 2019, 2022, 2025),
                n_per_year: int = 60) -> CheckResult:
    """LABEL0 == open[T+6] / open[T+1] - 1，直接读 open.day.bin 复算（不经过 qlib 表达式引擎）。"""
    cal = read_calendar(paths.ext_dir)
    pos = {d: k for k, d in enumerate(cal)}
    n_cmp = n_bad = n_skip = 0
    worst = 0.0
    examples: list[str] = []
    for y in years:
        rows = _read_indexed(_store_part(paths, y), ["LABEL0"]).dropna(subset=["LABEL0"])
        rows = rows.iloc[rng.choice(len(rows), size=min(n_per_year, len(rows)), replace=False)]
        for r in rows.itertuples():
            k = pos[_iso(r.datetime)]
            start, v = read_bin(paths.ext_dir / "features" / r.instrument.lower() / "open.day.bin")
            i1, i6 = k - start + 1, k - start + 6
            if i6 >= len(v):
                n_skip += 1
                continue
            n_cmp += 1
            a = float(r.LABEL0)
            if np.isnan(v[i1]) or np.isnan(v[i6]):
                ok = np.isnan(a)
                diff = 0.0 if ok else float("inf")
            else:
                b = float(v[i6]) / float(v[i1]) - 1.0
                diff = abs(a - b)
                ok = diff <= max(LABEL_ATOL, RTOL * abs(b))
            worst = max(worst, diff)
            if not ok:
                n_bad += 1
                examples.append(f"{r.instrument} {cal[k]}: 仓库={a:.6f} 复算={'nan' if np.isnan(v[i1]) or np.isnan(v[i6]) else f'{b:.6f}'}")
    detail = f"抽查 {n_cmp} 条标签（越界跳过 {n_skip} 条），不一致 {n_bad} 条，最大绝对偏差 {worst:.2e}"
    if examples:
        detail += "；" + "；".join(examples[:5])
    return CheckResult("label", n_bad == 0, detail)


def check_feature(paths: Paths, rng: np.random.Generator, log: Log = print, years: Sequence[int] = (2014, 2019, 2023),
                  n_per_year: int = 10) -> CheckResult:
    """特征仓库里某 (股票, 日) 的全部表达式特征，与当日用 D.features 即时重算的一致（训练与推理同源）。"""
    from qlib.data import D

    from .features import LABEL_EXPR, LABEL_NAME, feature_fields

    names, exprs = feature_fields("f158x")
    cols = list(names) + [LABEL_NAME]
    cal = read_calendar(paths.ext_dir)
    pos = {d: k for k, d in enumerate(cal)}
    all_insts = [i for i in read_instruments(paths.ext_dir) if classify(i[0]) == "stock"]
    n_rows = n_bad = n_cells = 0
    worst = 0.0
    examples: list[str] = []
    for y in years:
        cand = [i[0] for i in all_insts if i[1] <= f"{y}-12-31" and i[2] >= f"{y}-01-01"]
        pick = list(rng.choice(cand, size=min(60, len(cand)), replace=False))
        rows = _read_indexed(_store_part(paths, y), cols, filters=[("instrument", "in", pick)]).dropna(subset=[LABEL_NAME])
        rows = rows.iloc[rng.choice(len(rows), size=min(n_per_year, len(rows)), replace=False)]
        for r in rows.itertuples():
            day = _iso(r.datetime)
            start = cal[max(0, pos[day] - 200)]
            got = D.features([r.instrument], list(exprs) + [LABEL_EXPR], start_time=start, end_time=day, freq="day")
            fresh = got.xs(pd.Timestamp(day), level="datetime").iloc[0].to_numpy(dtype=float)
            stored = np.asarray([getattr(r, c) for c in cols], dtype=float)
            n_rows += 1
            bad_cells = ~(np.isclose(stored, fresh, rtol=1e-4, atol=1e-5) | (np.isnan(stored) & np.isnan(fresh)))
            finite = ~np.isnan(stored) & ~np.isnan(fresh)
            if finite.any():
                worst = max(worst, float(np.max(np.abs(stored[finite] - fresh[finite]) / np.maximum(np.abs(fresh[finite]), 1e-3))))
            n_cells += int(finite.sum())
            if bad_cells.any():
                n_bad += 1
                j = int(np.flatnonzero(bad_cells)[0])
                examples.append(f"{r.instrument} {day} {cols[j]}: 仓库={stored[j]:.6g} 重算={fresh[j]:.6g}")
    detail = f"抽查 {n_rows} 行 × {len(cols)} 列（{n_cells} 个非空值）：不一致的行 {n_bad}，最大相对偏差 {worst:.2e}"
    if examples:
        detail += "；" + "；".join(examples[:5])
    return CheckResult("feature", n_bad == 0, detail)


def check_scale(paths: Paths, rng: np.random.Generator, log: Log = print, n_inst: int = 8, start: str = "2019-01-01",
                end: str = "2019-12-31", factor: float = 1.37) -> CheckResult:
    """行情与复权因子同乘常数后特征不变 —— 这是"每日只追加新日期、历史特征不重算"的前提。

    在临时目录里复制少量股票：一份原样，一份把 open/high/low/close/factor 同乘 factor，分别计算 F158X 后比较。
    """
    from qlib.data import D

    from .bootstrap import init_qlib
    from .features import feature_fields

    cal = read_calendar(paths.ext_dir)
    cand = [i[0] for i in read_instruments(paths.ext_dir)
            if classify(i[0]) == "stock" and i[1] <= "2005-01-01" and i[2] >= end]
    sample = sorted(rng.choice(cand, size=min(n_inst, len(cand)), replace=False))
    fields = BASE_FIELDS + ("circ_mv", "turnover_rate", "volume_ratio", "is_st")
    names, exprs = feature_fields("f158x")
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            out = {}
            for tag, c in (("plain", 1.0), ("scaled", factor)):
                root = Path(tmp) / tag
                (root / "calendars").mkdir(parents=True)
                shutil.copy(paths.ext_dir / "calendars" / "day.txt", root / "calendars" / "day.txt")
                (root / "instruments").mkdir()
                (root / "instruments" / "all.txt").write_text(
                    "\n".join(f"{i}\t{cal[0]}\t{cal[-1]}" for i in sample) + "\n", encoding="utf-8")
                for inst in sample:
                    dst = root / "features" / inst.lower()
                    dst.mkdir(parents=True)
                    for f in fields:
                        s, v = read_bin(paths.ext_dir / "features" / inst.lower() / f"{f}.day.bin")
                        if c != 1.0 and f in ("open", "high", "low", "close", "factor"):
                            v = v.astype(np.float64) * c
                        write_bin(dst / f"{f}.day.bin", s, v)
                init_qlib(provider_uri=root, kernels=1)
                out[tag] = D.features(list(sample), list(exprs), start_time=start, end_time=end, freq="day")
        a, b = out["plain"], out["scaled"]
        same_shape = a.shape == b.shape and list(a.index) == list(b.index)
        if not same_shape:
            return CheckResult("scale", False, f"两次计算的结果形状不同：{a.shape} vs {b.shape}")
        av, bv = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
        both = ~np.isnan(av) & ~np.isnan(bv)
        nan_mismatch = int((np.isnan(av) != np.isnan(bv)).sum())
        # 判据：|a-b| <= 1e-4 + 1e-4·|b|。行情是 float32 落盘的，同乘常数后每个价格带 ~1e-7 的舍入误差，
        # 经过"相近数相减"（如 (2·close-high-low)/(high-low)）会放大到 1e-5 量级 —— 这是数值噪声，不是特征依赖复权锚点。
        # 所以不能只看相对误差（真值约为 0 的格子会被误判）；真正依赖锚点的特征偏差会与自身取值同量级。
        n_bad = int((~np.isclose(av, bv, rtol=1e-4, atol=1e-4) & both).sum())
        abs_dev = np.abs(av - bv)
        worst_abs = float(abs_dev[both].max()) if both.any() else 0.0
        sd = np.nanstd(np.where(both, bv, np.nan), axis=0)
        worst_rel = float(np.nanmax(np.nanmax(abs_dev, axis=0) / np.maximum(sd, 1e-12)))
        ok = n_bad == 0 and nan_mismatch == 0
        worst_name = names[int(np.nanargmax(np.nanmax(abs_dev, axis=0) / np.maximum(sd, 1e-12)))] if len(names) else ""
        detail = (f"{len(sample)} 只股票 × {start} ~ {end}，{both.sum():,} 个非空特征值：超出 |a-b| ≤ 1e-4 + 1e-4·|b| 的 {n_bad} 个，"
                  f"空值模式不一致 {nan_mismatch} 个，最大绝对偏差 {worst_abs:.1e}，"
                  f"相对特征自身标准差的最大偏差 {worst_rel:.1e}（{worst_name}）")
        return CheckResult("scale", ok, detail)
    finally:
        # 切回正式数据目录：必须显式传 provider_uri（不传的话 init_qlib 会把它当成"意外切换数据源"而报错）
        init_qlib(paths, provider_uri=paths.ext_dir)


# ---------------------------------------------------------------- 股票池


def check_pool(paths: Paths, rng: np.random.Generator, log: Log = print, n: int = 80) -> CheckResult:
    """独立复算：对随机若干只股票，用 pandas 的 shift/rolling 重新判断每一天是否入池，与 pool.day.bin 比较。"""
    from .pool import PoolParams

    p = PoolParams.from_yaml()
    insts = [i[0] for i in read_instruments(paths.ext_dir) if classify(i[0]) == "stock"]
    sample = rng.choice(insts, size=min(n, len(insts)), replace=False)
    n_days = n_members = n_bad = 0
    examples: list[str] = []
    cal = read_calendar(paths.ext_dir)
    for inst in sample:
        fdir = paths.ext_dir / "features" / inst.lower()
        if not (fdir / "close.day.bin").exists() or not (fdir / "pool.day.bin").exists():
            continue
        start, close = read_bin(fdir / "close.day.bin")
        traded = ~np.isnan(close)

        def on_traded(name: str) -> np.ndarray:
            f = fdir / f"{name}.day.bin"
            out = np.full(len(close), np.nan)
            if f.exists():
                s, v = read_bin(f)
                lo, hi = max(start, s), min(start + len(close), s + len(v))
                if hi > lo:
                    out[lo - start : hi - start] = v[lo - s : hi - s]
            return out[traded]

        c = pd.Series(close[traded].astype(np.float64))
        ma = c.rolling(p.ma_window, min_periods=p.ma_window).mean()
        pct = c / c.shift(1) - 1.0
        ret5 = c / c.shift(p.ret_n1) - 1.0
        ret3 = c / c.shift(p.ret_n2) - 1.0
        amt = pd.Series(on_traded("amount")).rolling(p.amount_window, min_periods=p.amount_window).mean()
        mv = pd.Series(on_traded("circ_mv"))
        st = pd.Series(on_traded("is_st"))
        listed = pd.Series(np.arange(1, len(c) + 1), index=c.index)
        mask = (
            (c > ma) & (pct > p.pct_chg_min) & (pct < p.pct_chg_max)
            & (ret5 > p.ret_n1_min) & (ret5 < p.ret_n1_max) & (ret3 > p.ret_n2_min) & (ret3 < p.ret_n2_max)
            & (amt > p.amount_min) & (mv > p.circ_mv_min) & (st == 0) & (listed >= p.min_listed_days)
        ).fillna(False).to_numpy(dtype=bool)
        stored = read_bin(fdir / "pool.day.bin")[1][traded]
        bad = np.flatnonzero((stored == 1) != mask)
        n_days += len(mask)
        n_members += int(mask.sum())
        n_bad += len(bad)
        for i in bad[:3]:
            examples.append(f"{inst} {cal[int(np.flatnonzero(traded)[i]) + start]}: bin={stored[i]} 复算={mask[i]}")
    detail = f"抽查 {len(sample)} 只股票共 {n_days:,} 个有成交 股票·日，其中入池 {n_members:,}，不一致 {n_bad} 个"
    if examples:
        detail += "；" + "；".join(examples[:5])
    return CheckResult("pool", n_bad == 0, detail)


# ---------------------------------------------------------------- 汇总

_FUNCS = {
    "mirror": lambda paths, rng, log: [check_mirror(paths, rng, log)],
    "ext": lambda paths, rng, log: check_ext(paths, rng, log),
    "st": lambda paths, rng, log: [check_st(paths, rng, log)],
    "label": lambda paths, rng, log: [check_label(paths, rng, log)],
    "feature": lambda paths, rng, log: [check_feature(paths, rng, log)],
    "scale": lambda paths, rng, log: [check_scale(paths, rng, log)],
    "pool": lambda paths, rng, log: [check_pool(paths, rng, log)],
}


def run_checks(paths: Paths, checks: Sequence[str] = CHECKS, seed: int = 20261211, log: Log = print) -> list[CheckResult]:
    from .bootstrap import init_qlib

    unknown = [c for c in checks if c not in CHECKS]
    if unknown:
        raise ValueError(f"未知的校验项 {unknown}，可选 {CHECKS}")
    init_qlib(paths, kernels=2)
    rng = np.random.default_rng(seed)
    results: list[CheckResult] = []
    for name in checks:
        t0 = time.time()
        log(f"== {name}")
        res = _FUNCS[name](paths, rng, log)
        for r in res:
            log(f"  [{'通过' if r.ok else '未通过'}] {r.name}：{r.detail}（{time.time() - t0:.0f}s）")
        results.extend(res)
    return results


def write_report(paths: Paths, results: Sequence[CheckResult]) -> Path:
    out = paths.data_report_dir / "validation.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 数据与特征校验报告", "",
        f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}；随机种子固定，抽样可复现。", "",
        "| 校验项 | 结果 | 说明 |", "|---|---|---|",
    ]
    for r in results:
        lines.append(f"| {r.name} | {'通过' if r.ok else '**未通过**'} | {r.detail} |")
    n_bad = sum(not r.ok for r in results)
    lines += ["", f"共 {len(results)} 项，通过 {len(results) - n_bad} 项，未通过 {n_bad} 项。"]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main(args) -> int:
    cfg = load_config(getattr(args, "config", None))
    paths = load_paths(cfg)
    checks = [c.strip() for c in (getattr(args, "checks", None) or ",".join(CHECKS)).split(",") if c.strip()]
    results = run_checks(paths, checks, seed=getattr(args, "seed", 20261211))
    out = write_report(paths, results)
    print(f"报告已写入 {out}")
    return 0 if all(r.ok for r in results) else 1
