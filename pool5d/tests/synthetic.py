"""单测用的合成 qlib 数据集：几只股票 + 沪深300 指数，可精确控制"开盘涨停 / 跌停 / 停牌"。

复权因子恒为 1，所以前复权价 = 未复权价，涨跌停价直接可比。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pool5d.data_ext import write_bin

STOCKS = ["SH600000", "SH600001", "SH600002", "SH600003", "SH600004", "SH600005"]
INDEX = "SH000300"
FIELDS = ["open", "high", "low", "close", "volume", "amount", "factor", "up_limit", "down_limit"]


class SyntheticMarket:
    def __init__(self, n_days: int = 45, seed: int = 7):
        self.cal = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2024-01-02", periods=n_days)]
        n = n_days
        rng = np.random.default_rng(seed)
        self.data: dict[str, pd.DataFrame] = {}
        for k, inst in enumerate(STOCKS):
            close = (10.0 + 2.0 * k) * np.cumprod(1.0 + rng.normal(0.0, 0.015, n))
            open_ = close * (1.0 + rng.normal(0.0, 0.004, n))
            df = pd.DataFrame({
                "open": open_,
                "high": np.maximum(open_, close) * 1.01,
                "low": np.minimum(open_, close) * 0.99,
                "close": close,
                "volume": rng.uniform(2e6, 2e7, n),
                "factor": 1.0,
            })
            self.data[inst] = df
        idx = pd.DataFrame({"close": 4000.0 * np.cumprod(1.0 + rng.normal(0.0, 0.01, n)), "volume": 1e9, "factor": 1.0})
        idx["open"] = idx["close"] * (1.0 + rng.normal(0.0, 0.003, n))
        idx["high"] = np.maximum(idx["open"], idx["close"]) * 1.001
        idx["low"] = np.minimum(idx["open"], idx["close"]) * 0.999
        self.data[INDEX] = idx

    def set(self, inst: str, day: int, **values) -> "SyntheticMarket":
        for col, v in values.items():
            self.data[inst].loc[day, col] = v
        return self

    def limit_up(self, inst: str, day: int) -> "SyntheticMarket":
        """一字涨停：开高低收都在涨停价（最低价略高于昨收也可，这里直接用涨停价）。"""
        up = round(float(self.data[inst]["close"].iloc[day - 1]) * 1.1, 2)
        return self.set(inst, day, open=up, high=up, low=up, close=up)

    def limit_down(self, inst: str, day: int) -> "SyntheticMarket":
        down = round(float(self.data[inst]["close"].iloc[day - 1]) * 0.9, 2)
        return self.set(inst, day, open=down, high=down, low=down, close=down)

    def suspend(self, inst: str, day: int) -> "SyntheticMarket":
        return self.set(inst, day, open=np.nan, high=np.nan, low=np.nan, close=np.nan, volume=np.nan, amount=np.nan)

    def open_of(self, inst: str, day: int) -> float:
        """写入 bin（float32）后再读出来的开盘价，断言时用它避免精度问题。"""
        return float(np.float32(self.data[inst]["open"].iloc[day]))

    def write(self, root: Path) -> Path:
        for inst, df in self.data.items():
            df["amount"] = df["close"] * df["volume"]
            prev = df["close"].shift(1)
            if inst == INDEX:
                df["up_limit"] = np.nan
                df["down_limit"] = np.nan
            else:
                df["up_limit"] = (prev * 1.1).round(2)
                df["down_limit"] = (prev * 0.9).round(2)
        (root / "calendars").mkdir(parents=True)
        (root / "calendars" / "day.txt").write_text("\n".join(self.cal) + "\n", encoding="utf-8")
        (root / "instruments").mkdir(parents=True)
        rows = [f"{inst}\t{self.cal[0]}\t{self.cal[-1]}" for inst in self.data]
        (root / "instruments" / "all.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
        for inst, df in self.data.items():
            d = root / "features" / inst.lower()
            for col in FIELDS:
                v = df[col].to_numpy(dtype=float) if col in df else np.full(len(df), np.nan)
                write_bin(d / f"{col}.day.bin", 0, np.where(np.isnan(v), np.nan, v))
        return root
