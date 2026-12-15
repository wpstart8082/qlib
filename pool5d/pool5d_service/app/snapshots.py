"""快照读取：按交易日加载全市场特征快照与当日名单，带缓存。API 进程只读这些文件，不碰 qlib。"""
from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional

import pandas as pd

RESCAN_SECONDS = 2.0       # 重新列目录的最短间隔
CACHE_SIZE = 6             # 内存里保留几个交易日的特征表


def normalize_date(v: Any) -> str:
    """'2026-12-12' / '20261212' / '2026/12/12' -> '2026-12-12'；不合法抛 ValueError。"""
    s = str(v).strip().replace("/", "").replace("-", "")
    if len(s) != 8 or not s.isdigit():
        raise ValueError(f"日期格式应为 YYYY-MM-DD：{v!r}")
    try:
        return pd.Timestamp(f"{s[:4]}-{s[4:6]}-{s[6:]}").strftime("%Y-%m-%d")
    except ValueError as e:
        raise ValueError(f"不是合法日期：{v!r}") from e


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


class SnapshotStore:
    def __init__(self, snapshots_dir: Path, state_dir: Path):
        self._dir = snapshots_dir
        self._state_dir = state_dir
        self._lock = threading.Lock()
        self._dates: list[str] = []
        self._scanned = 0.0
        self._cache: OrderedDict[str, tuple[pd.DataFrame, dict, int]] = OrderedDict()   # 日期 -> (特征表, 名单, 文件 mtime_ns)
        # 日期+模型版本 -> (默认打分表, 附带的上下文, 快照文件 mtime_ns)。流水线重算某天后文件换了，缓存即作废
        self._sheets: OrderedDict[tuple[str, str], tuple[pd.DataFrame, dict, Optional[int]]] = OrderedDict()
        self._state: dict = {}
        self._calendar: list[str] = []       # 数据集日历（到就绪日为止）
        self._forward: list[str] = []        # 就绪日之后已知的交易日
        self._cal_source = ""
        self._names: dict[str, str] = {}

    # ------------------------------------------------------------------ 索引
    def refresh(self, force: bool = False) -> None:
        """重新列快照目录、读日历与股票名称。流水线换文件后最多 RESCAN_SECONDS 生效。"""
        if not force and self._dates and time.monotonic() - self._scanned < RESCAN_SECONDS:
            return
        # 快照目录还没建（初始化完成之前）也要读日历与状态：调度器算"期望就绪日"靠的是日历
        dates = sorted(p.stem for p in self._dir.glob("*.parquet") if p.with_suffix(".json").exists()) if self._dir.exists() else []
        cal = _read_json(self._state_dir / "calendar.json")
        with self._lock:
            self._dates = dates
            self._scanned = time.monotonic()
            self._state = _read_json(self._state_dir / "state.json")
            self._calendar = list(cal.get("calendar") or [])
            self._forward = list(cal.get("forward") or [])
            self._cal_source = str(cal.get("source") or "")
            self._names = dict(_read_json(self._state_dir / "names.json").get("names") or {})
            for d in [d for d in self._cache if d not in dates]:
                self._cache.pop(d, None)

    def dates(self) -> list[str]:
        self.refresh()
        with self._lock:
            return list(self._dates)

    def latest(self) -> str | None:
        self.refresh()
        with self._lock:
            return self._dates[-1] if self._dates else None

    def has(self, date: str) -> bool:
        self.refresh()
        with self._lock:
            return date in self._dates

    # ------------------------------------------------------------------ 内容
    def load(self, date: str) -> tuple[pd.DataFrame, dict]:
        """(特征表 index=instrument, 当日名单)。文件不存在时抛 FileNotFoundError。

        缓存按文件修改时间校验：流水线每次会重算最近几天的快照（除权后前复权因子整体变化），文件换了就用新的。
        """
        path = self._dir / f"{date}.parquet"
        try:
            mtime = path.stat().st_mtime_ns
        except FileNotFoundError:
            with self._lock:
                self._cache.pop(date, None)
            raise
        with self._lock:
            hit = self._cache.get(date)
            if hit is not None and hit[2] == mtime:
                self._cache.move_to_end(date)
                return hit[0], hit[1]
        df = pd.read_parquet(path).set_index("instrument")
        if not df.index.is_monotonic_increasing:
            df = df.sort_index()
        meta = _read_json(path.with_suffix(".json"))
        with self._lock:
            self._cache[date] = (df, meta, mtime)
            self._cache.move_to_end(date)
            while len(self._cache) > CACHE_SIZE:
                self._cache.popitem(last=False)
            # 特征表变了，这一日用它算出来的默认打分表也要重算
            for k in [k for k in self._sheets if k[0] == date]:
                self._sheets.pop(k, None)
        return df, meta

    def meta(self, date: str) -> dict:
        """只读某日的名单与统计（小 JSON），不加载特征表。"""
        return _read_json(self._dir / f"{date}.json")

    def trading_days(self) -> list[str]:
        """全部已知交易日（数据集日历 + 之后已知的），升序。"""
        self.refresh()
        with self._lock:
            days = sorted(set(self._calendar) | set(self._forward))
            return days

    def names(self) -> dict[str, str]:
        self.refresh()
        with self._lock:
            return dict(self._names)

    def state(self) -> dict:
        self.refresh()
        with self._lock:
            return dict(self._state)

    def calendar_info(self) -> dict:
        self.refresh()
        with self._lock:
            return {"calendar": list(self._calendar), "forward": list(self._forward), "source": self._cal_source}

    def _mtime(self, date: str) -> Optional[int]:
        try:
            return (self._dir / f"{date}.parquet").stat().st_mtime_ns
        except OSError:
            return None

    def default_sheet(self, date: str, version: str) -> tuple[pd.DataFrame, dict] | None:
        """缓存的当日默认打分表：(输出表, 附带的上下文)。快照文件在缓存之后被改写过（流水线每天重算最近几天）就当作没有缓存。"""
        with self._lock:
            hit = self._sheets.get((date, version))
        if hit is None:
            return None
        if hit[2] != self._mtime(date):
            with self._lock:
                self._sheets.pop((date, version), None)
            return None
        return hit[0], hit[1]

    def put_default_sheet(self, date: str, version: str, out: pd.DataFrame, ctx: dict) -> None:
        with self._lock:
            self._sheets[(date, version)] = (out, ctx, self._mtime(date))
            while len(self._sheets) > CACHE_SIZE:
                self._sheets.popitem(last=False)
