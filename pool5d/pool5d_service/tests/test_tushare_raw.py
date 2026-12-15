"""tushare_raw 的单元测试：原子落盘、按日分片读写、断点续传、坏 API 帧处理；不访问网络。

单位换算（vol 手→股 ×100、amount 千元→元 ×1000）发生在 dataset_build.build_dataset，
本层只做 to_numeric 与原值落盘，所以这里断言"原值不变"，换算公式在 test_dataset_build 里验。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

from pool5d_service.pipeline.tushare_raw import (
    ROW_WARN,
    fetch_parts,
    have_dates,
    load_parts,
    write_parquet_atomic,
)
from pool5d_service.tests.helpers import ServiceCase

DATES = ["20240102", "20240103", "20240104", "20240105"]
FIELDS = ["ts_code", "trade_date", "open", "high", "low", "close", "pre_close", "vol", "amount"]
NUMERIC = ["open", "high", "low", "close", "pre_close", "vol", "amount"]


def _noop(_msg: str) -> None:
    pass


class FakeClient:
    """记录每次调用的假客户端：published 里的交易日返回 rows_per_day 只股票的行情，其余返回空表。"""

    def __init__(self, published=(), rows_per_day: int = 2):
        self.published = set(published)
        self.rows_per_day = rows_per_day
        self.queried: list[tuple[str, str]] = []

    def query(self, api_name, fields, **kw):
        self.queried.append((api_name, kw.get("trade_date")))
        day = kw.get("trade_date")
        if day not in self.published:
            return pd.DataFrame(columns=fields)
        rows = []
        for k in range(self.rows_per_day):
            rows.append({"ts_code": f"60000{k}.SH", "trade_date": day, "open": 10.0 + k, "high": 11.0 + k,
                         "low": 9.0 + k, "close": 10.5 + k, "pre_close": 10.0 + k,
                         "vol": 15000 + k, "amount": 15600 + k})
        return pd.DataFrame(rows, columns=fields)


class TestWriteParquetAtomic(ServiceCase):
    def test_write_then_read_roundtrip(self):
        """原子写：写完目标文件内容正确、临时文件不残留、父目录自动创建。"""
        p = self.root / "a" / "b" / "part_20240102.parquet"
        df = pd.DataFrame({"ts_code": ["600000.SH"], "close": [10.5], "vol": [15000]})
        write_parquet_atomic(df, p)
        back = pd.read_parquet(p)
        self.assertEqual(back["ts_code"].iloc[0], "600000.SH")
        self.assertEqual(float(back["close"].iloc[0]), 10.5)
        self.assertEqual(list(p.parent.glob("*.tmp")), [])            # 临时文件已改名，不残留
        self.assertTrue(p.parent.is_dir())

    def test_failed_write_leaves_old_file_untouched(self):
        """写失败时目标文件保持旧内容，读的一方永远看不到半个文件。"""
        from unittest import mock

        p = self.root / "part.parquet"
        good = pd.DataFrame({"ts_code": ["600000.SH"], "close": [10.5]})
        write_parquet_atomic(good, p)
        with mock.patch.object(pd.DataFrame, "to_parquet", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                write_parquet_atomic(pd.DataFrame({"ts_code": ["600001.SH"], "close": [1.0]}), p)
        self.assertEqual(list(p.parent.glob("*.tmp")), [])            # 临时文件已清理，目标未被替换
        back = pd.read_parquet(p)
        self.assertEqual(back["ts_code"].iloc[0], "600000.SH")
        self.assertEqual(float(back["close"].iloc[0]), 10.5)


class TestFetchParts(ServiceCase):
    def test_one_part_per_trading_day(self):
        """逐日拉取：每个非空交易日落一个分片；空返回（当日未发布）不落盘并记入 empty。"""
        client = FakeClient(published=DATES[:1] + DATES[2:])          # 20240103 空（未发布）
        out = fetch_parts(client, "daily", FIELDS, NUMERIC, DATES, self.root / "daily", log=_noop)
        self.assertEqual(out["fetched"], 3)
        self.assertEqual(out["skipped"], 0)
        self.assertEqual(out["empty"], ["20240103"])
        self.assertEqual(out["warn_rows"], [])
        self.assertEqual(sorted(p.stem for p in (self.root / "daily").glob("part_*.parquet")),
                         ["part_20240102", "part_20240104", "part_20240105"])
        # 每个交易日各调一次接口
        self.assertEqual([q[1] for q in client.queried], DATES)

    def test_resume_skips_existing_days(self):
        """断点续传：已落盘的交易日不再调用接口，只补上一次为空的那天。"""
        part = self.root / "daily"
        fetch_parts(FakeClient(published=DATES[:1] + DATES[2:]), "daily", FIELDS, NUMERIC, DATES, part, log=_noop)
        client = FakeClient(published=DATES)
        out = fetch_parts(client, "daily", FIELDS, NUMERIC, DATES, part, log=_noop)
        self.assertEqual(out["fetched"], 1)
        self.assertEqual(out["skipped"], 3)
        self.assertEqual(out["empty"], [])
        self.assertEqual(client.queried, [("daily", "20240103")])     # 只补缺的那一天
        self.assertEqual(have_dates(part), set(DATES))
        table = load_parts(part)
        self.assertEqual(len(table), 8)                                # 3 天 × 2 只 + 1 天 × 2 只
        self.assertEqual(sorted(table["trade_date"].unique()), DATES)

    def test_numeric_strings_coerced_and_values_unscaled(self):
        """字符串数值转成数字后原值落盘：vol/amount 保持 Tushare 原单位，换算不在这层做。"""
        day = DATES[0]

        class StringClient:
            def query(self, api_name, fields, **kw):
                return pd.DataFrame([{"ts_code": "600000.SH", "trade_date": day, "open": "10.5", "high": "11.0",
                                      "low": "9.9", "close": "10.8", "pre_close": "10.2", "vol": "15000",
                                      "amount": "15600"}], columns=fields)

        fetch_parts(StringClient(), "daily", FIELDS, NUMERIC, [day], self.root / "daily", log=_noop)
        df = pd.read_parquet(self.root / "daily" / f"part_{day}.parquet")
        for c in NUMERIC:
            self.assertTrue(pd.api.types.is_numeric_dtype(df[c]), c)
        self.assertEqual(float(df["vol"].iloc[0]), 15000.0)            # 手（不 ×100）
        self.assertEqual(float(df["amount"].iloc[0]), 15600.0)         # 千元（不 ×1000）
        self.assertEqual(float(df["close"].iloc[0]), 10.8)

    def test_missing_column_raises_and_keeps_prior_parts(self):
        """缺列的坏帧整体抛出；此前已落的分片保留（断点续传的基础）。"""

        class BadClient:
            def __init__(self):
                self.calls = 0

            def query(self, api_name, fields, **kw):
                self.calls += 1
                if kw.get("trade_date") == DATES[1]:
                    return pd.DataFrame({"ts_code": ["600000.SH"], "trade_date": [DATES[1]]})   # 缺全部数值列
                return pd.DataFrame([{"ts_code": "600000.SH", "trade_date": kw.get("trade_date"),
                                      "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "pre_close": 1.0,
                                      "vol": 1.0, "amount": 1.0}], columns=fields)

        client = BadClient()
        with self.assertRaises(KeyError):
            fetch_parts(client, "daily", FIELDS, NUMERIC, DATES, self.root / "daily", log=_noop)
        self.assertEqual(client.calls, 2)                              # 第二天报错后停止
        self.assertTrue((self.root / "daily" / f"part_{DATES[0]}.parquet").exists())

    def test_row_warn_near_cap(self):
        """返回行数达到 ROW_WARN 的交易日记入 warn_rows 留痕（可能被截断）。"""

        class BigClient:
            def query(self, api_name, fields, **kw):
                n = ROW_WARN
                return pd.DataFrame({"ts_code": [f"{600000 + k % 900}.SH" for k in range(n)],
                                     "trade_date": [kw.get("trade_date")] * n, "open": [1.0] * n, "high": [1.0] * n,
                                     "low": [1.0] * n, "close": [1.0] * n, "pre_close": [1.0] * n,
                                     "vol": [1.0] * n, "amount": [1.0] * n})

        out = fetch_parts(BigClient(), "daily", FIELDS, NUMERIC, [DATES[0], DATES[1]], self.root / "daily", log=_noop)
        self.assertEqual(out["fetched"], 2)
        self.assertEqual([w["date"] for w in out["warn_rows"]], DATES[:2])
        self.assertEqual(out["warn_rows"][0]["rows"], ROW_WARN)


class TestLoadPartsAndHaveDates(ServiceCase):
    def test_load_parts_concat_and_empty(self):
        """分片按文件名排序合并；没有分片时返回无列空表。"""
        part = self.root / "daily"
        write_parquet_atomic(pd.DataFrame({"ts_code": ["600000.SH"], "trade_date": ["20240102"], "v": [1]}),
                             part / "part_20240102.parquet")
        write_parquet_atomic(pd.DataFrame({"ts_code": ["600000.SH"], "trade_date": ["20240103"], "v": [2]}),
                             part / "part_20240103.parquet")
        df = load_parts(part)
        self.assertEqual(len(df), 2)
        self.assertEqual(df["trade_date"].tolist(), ["20240102", "20240103"])   # 文件名序即日期序
        self.assertEqual(df["v"].sum(), 3)
        empty = load_parts(self.root / "nothing")
        self.assertTrue(empty.empty)
        self.assertEqual(len(empty.columns), 0)

    def test_have_dates_from_stems(self):
        """have_dates 读分片文件名得到已落盘的交易日集合。"""
        part = self.root / "daily"
        self.assertEqual(have_dates(part), set())
        write_parquet_atomic(pd.DataFrame({"a": [1]}), part / "part_20240102.parquet")
        write_parquet_atomic(pd.DataFrame({"a": [2]}), part / "part_20240105.parquet")
        self.assertEqual(have_dates(part), {"20240102", "20240105"})


if __name__ == "__main__":
    unittest.main()
