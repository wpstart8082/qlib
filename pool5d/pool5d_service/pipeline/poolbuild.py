"""建股票池：在滚动窗口数据集上重写 pool / u2 / u3 标记，并落盘明细。"""
from __future__ import annotations

from bisect import bisect_left
from datetime import date
from typing import Callable, Optional

import pandas as pd

from pool5d.config import Paths
from pool5d.pool import PoolParams, ScanResult, cmd_build

Log = Callable[[str], None]
# 日历覆盖不到上市日时用自然日差估算：一年约 243 个交易日 / 365 个自然日
TRADING_DAYS_RATIO = 0.66


def listed_offsets(first_days: dict[str, str], basic: pd.DataFrame, calendar: list[str],
                   min_listed_days: int) -> tuple[dict[str, int], int]:
    """每只股票在窗口起点之前已经上市的交易日数（见 pool.traded_features 的 listed_offset）。

    - 日历覆盖到上市日：直接数上市日到它在窗口内首个交易日之间的交易日；
    - 覆盖不到（上市比日历起点还早）：按自然日差 × 0.66 估算；
    - 缺上市日期：窗口第一天就有行情的按老股处理（补 min_listed_days，刚好够条件），
      窗口中途才开始有行情的按新上市处理（从 0 数起，保守）。

    返回 (偏移表, 缺上市日期的股票数)。窗口内才上市的股票偏移为 0。
    """
    cal = calendar
    lst = dict(zip(basic["inst"], basic["list_date"])) if len(basic) else {}
    out: dict[str, int] = {}
    unknown = 0
    for inst, first in first_days.items():
        ld = lst.get(inst, "")
        if len(ld) != 8 or not ld.isdigit():
            out[inst] = min_listed_days if first <= cal[0] else 0
            unknown += 1
            continue
        iso = f"{ld[:4]}-{ld[4:6]}-{ld[6:]}"
        if iso >= first:
            out[inst] = 0
            continue
        if iso >= cal[0]:
            out[inst] = bisect_left(cal, first) - bisect_left(cal, iso)
        else:
            gap = (date.fromisoformat(first) - date.fromisoformat(iso)).days
            out[inst] = int(gap * TRADING_DAYS_RATIO)
    return out, unknown


def build_pool(paths: Paths, offsets: dict[str, int], params_path: Optional[Path | str] = None,
               log: Log = print) -> ScanResult:
    """写 pool / u2 / u3 bin，并把明细表（pool.parquet 等）写到 paths.pool_dir。"""
    return cmd_build({}, paths, params_path=params_path, log=log, listed_offsets=offsets)


def pool_detail(pool_dir: Path, day: str) -> pd.DataFrame:
    """某个交易日的股票池明细（trade_date, inst, close, pct_chg, ret5, ret3, amt20, circ_mv）。"""
    f = pool_dir / "pool.parquet"
    if not f.exists():
        return pd.DataFrame()
    df = pd.read_parquet(f, filters=[("trade_date", "==", day)])
    return df
