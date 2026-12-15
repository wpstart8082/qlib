"""mongo_source 与 runner.reconcile 的单元测试：假集合对象（不连真 Mongo）、凭据脱敏、只读守卫。

mongomock 不在本虚拟环境里，所以这里按代码实际调用面（find / sort / admin.command）实现一个
极小的假集合；monkeypatch 掉 MongoClient，绝不发起网络连接。
"""

from __future__ import annotations

import sys
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import pandas as pd
from pymongo.errors import PyMongoError, ServerSelectionTimeoutError

from pool5d_service.pipeline.layout import Layout
from pool5d_service.pipeline.mongo_source import MongoReader, MongoUnavailable, scrub
from pool5d_service.pipeline.runner import reconcile
from pool5d_service.tests.helpers import ServiceCase

URI = "mongodb://svc:p5d-s3cr3t@10.0.0.1:27017/tradingagentscn"


def _noop(_msg: str) -> None:
    pass


# ---------------------------------------------------------------- 假 Mongo 对象

def _matches(doc: dict, query: dict) -> bool:
    for key, cond in query.items():
        v = doc.get(key)
        if isinstance(cond, dict):
            for op, ref in cond.items():
                if op in ("$gte", "$lte"):
                    if v is None or not isinstance(v, type(ref)) and not isinstance(ref, type(v)):
                        return False                        # 类型不同（字符串 vs 日期）视为不匹配，与 Mongo 一致
                    if op == "$gte" and v < ref:
                        return False
                    if op == "$lte" and v > ref:
                        return False
                else:
                    return False
        elif v != cond:
            return False
    return True


class FakeCursor:
    def __init__(self, docs):
        self._docs = list(docs)

    def sort(self, keys):
        for key, direction in reversed(keys):
            self._docs.sort(key=lambda d: d.get(key), reverse=direction < 0)
        return self

    def __iter__(self):
        return iter(self._docs)


class FakeCollection:
    def __init__(self, docs=None, on_find=None):
        self.docs = list(docs or [])
        self.on_find = on_find            # 测试特定行为（如按查询类型区分返回）时用

    def find(self, query, projection=None):
        if self.on_find is not None:
            return self.on_find(query)
        return FakeCursor([d for d in self.docs if _matches(d, query)])

    def fail(self, query, projection=None):
        raise PyMongoError(f"auth failed on mongodb://svc:p5d-s3cr3t@10.0.0.1:27017/admin")


class FakeDatabase:
    def __init__(self, collections):
        self._collections = collections

    def __getitem__(self, name):
        return self._collections.get(name, FakeCollection())


class FakeClient:
    """替身 MongoClient：admin.command 抛 raise 里配置的异常；[db][coll] 返回假集合。"""

    def __init__(self, uri, collections=None, ping_error=None, **kwargs):
        self.uri = uri
        self.kwargs = kwargs
        self.collections = collections or {}
        self.ping_error = ping_error
        self.closed = False

        class _Admin:
            @staticmethod
            def command(cmd):
                if ping_error is not None:
                    raise ping_error
                return {"ok": 1.0}

        self.admin = _Admin()

    def __getitem__(self, name):
        return FakeDatabase(self.collections)

    def close(self):
        self.closed = True


def make_reader(collections=None, ping_error=None, timeout_ms=2500):
    """在打补丁的 MongoClient 下构造 MongoReader，返回 (reader, 真实构造出来的 FakeClient)。"""
    holder = {}

    def factory(uri, **kwargs):
        client = FakeClient(uri, collections=collections, ping_error=ping_error, **kwargs)
        holder["client"] = client
        return client

    with mock.patch("pool5d_service.pipeline.mongo_source.MongoClient", side_effect=factory):
        reader = MongoReader(URI, "tradingagentscn", timeout_ms=timeout_ms)
    return reader, holder["client"]


# ---------------------------------------------------------------- 脱敏与连接

class TestScrub(unittest.TestCase):
    def test_masks_user_password_in_uri(self):
        """连接串里的 用户:密码@ 被抹掉，其余部分保留。"""
        self.assertEqual(scrub(URI), "mongodb://***@10.0.0.1:27017/tradingagentscn")
        self.assertNotIn("p5d-s3cr3t", scrub(URI))
        self.assertEqual(scrub("mongodb+srv://u:pw@cluster.example.com/db?x=1"),
                         "mongodb+srv://***@cluster.example.com/db?x=1")
        self.assertEqual(scrub("普通错误信息，不含连接串"), "普通错误信息，不含连接串")

    def test_check_ok(self):
        reader, _client = make_reader()
        ok, why = reader.check()
        self.assertTrue(ok)
        self.assertEqual(why, "ok")
        self.assertEqual(reader.server, "1.0")

    def test_check_timeout_message_scrubbed(self):
        """ping 超时的异常说明里不带密码，且保留异常类型名。"""
        err = ServerSelectionTimeoutError(f"Timed out connecting to {URI} after 2500ms")
        reader, _client = make_reader(ping_error=err)
        ok, why = reader.check()
        self.assertFalse(ok)
        self.assertIn("ServerSelectionTimeoutError", why)
        self.assertIn("mongodb://***@", why)
        self.assertNotIn("p5d-s3cr3t", why)

    def test_timeout_kwargs_forwarded_to_client(self):
        """timeout_ms 透传给 MongoClient 的三个超时参数，并带上 appname。"""
        _reader, client = make_reader()
        self.assertEqual(client.kwargs["serverSelectionTimeoutMS"], 2500)
        self.assertEqual(client.kwargs["connectTimeoutMS"], 2500)
        self.assertEqual(client.kwargs["socketTimeoutMS"], 2500)
        self.assertEqual(client.kwargs["appname"], "pool5d-service")

    def test_read_errors_raise_mongo_unavailable_scrubbed(self):
        """find 抛 PyMongoError 时包装成 MongoUnavailable，消息先脱敏。"""
        coll = FakeCollection()
        coll.find = coll.fail
        reader, _client = make_reader(collections={"trade_calendar": coll})
        with self.assertRaises(MongoUnavailable) as ctx:
            reader.trading_days("2024-01-01", "2024-01-31")
        self.assertTrue(issubclass(MongoUnavailable, RuntimeError))
        self.assertIn("trade_calendar", str(ctx.exception))
        self.assertNotIn("p5d-s3cr3t", str(ctx.exception))


# ---------------------------------------------------------------- 各集合读法

class TestTradingDays(ServiceCase):
    def test_open_days_only(self):
        """is_open 为真的日期才返回（1 / True 都算真，0 与缺失算假）。"""
        docs = [{"cal_date": "2024-01-02", "is_open": 1}, {"cal_date": "2024-01-03", "is_open": 0},
                {"cal_date": "2024-01-04", "is_open": True}, {"cal_date": "2024-01-05", "is_open": "1"}]
        reader, _client = make_reader(collections={"trade_calendar": FakeCollection(docs)})
        self.assertEqual(reader.trading_days("2024-01-01", "2024-01-31"),
                         ["2024-01-02", "2024-01-04", "2024-01-05"])

    def test_datetime_dates_read_via_fallback(self):
        """集合里是 BSON 日期时：字符串条件查空，回落到日期范围查询再取一次。"""
        docs = [{"cal_date": datetime(2024, 1, 2), "is_open": 1}, {"cal_date": datetime(2024, 1, 3), "is_open": 0},
                {"cal_date": datetime(2024, 1, 4), "is_open": 1}]
        reader, _client = make_reader(collections={"trade_calendar": FakeCollection(docs)})
        self.assertEqual(reader.trading_days("2024-01-01", "2024-01-31"), ["2024-01-02", "2024-01-04"])

    def test_same_day_twice_open_wins(self):
        """同一日期出现两条记录（一条 is_open=0、一条 1）时合并为开市。"""
        docs = [{"cal_date": "2024-01-02", "is_open": 0}, {"cal_date": "2024-01-02", "is_open": 1}]
        reader, _client = make_reader(collections={"trade_calendar": FakeCollection(docs)})
        self.assertEqual(reader.trading_days("2024-01-01", "2024-01-31"), ["2024-01-02"])

    def test_falls_back_to_datetime_range_query(self):
        """字符串条件查不到（集合里是日期类型）时换成日期范围再查一次。"""
        def on_find(query):
            cond = query["cal_date"]
            if isinstance(next(iter(cond.values())), str):
                return FakeCursor([])                       # 字符串比较匹配不到日期字段
            return FakeCursor([{"cal_date": datetime(2024, 1, 2), "is_open": 1},
                               {"cal_date": datetime(2024, 1, 3), "is_open": 1}])

        reader, _client = make_reader(collections={"trade_calendar": FakeCollection(on_find=on_find)})
        self.assertEqual(reader.trading_days("2024-01-01", "2024-01-31"), ["2024-01-02", "2024-01-03"])

    def test_missing_is_open_counts_as_closed(self):
        docs = [{"cal_date": "2024-01-02"}, {"cal_date": "2024-01-03", "is_open": 1}]
        reader, _client = make_reader(collections={"trade_calendar": FakeCollection(docs)})
        self.assertEqual(reader.trading_days("2024-01-01", "2024-01-31"), ["2024-01-03"])


class TestIndexBars(ServiceCase):
    def test_conversion_and_sort(self):
        """指数日K：trade_date 转成 date 列并按日期升序，数值字符串转 float。"""
        docs = [{"code": "000300", "trade_date": "2024-01-03", "open": "3450.5", "high": 3460, "low": None,
                 "close": "3455.2", "volume": "1.2e9", "amount": 4.0e12},
                {"code": "000300", "trade_date": "2024-01-02", "open": 3440.0, "high": 3450.0, "low": 3435.0,
                 "close": 3448.0, "volume": 1.1e9, "amount": 3.9e12}]
        reader, _client = make_reader(collections={"index_daily_quotes": FakeCollection(docs)})
        df = reader.index_bars("000300", "2024-01-01", "2024-01-31")
        self.assertEqual(df["date"].tolist(), ["2024-01-02", "2024-01-03"])     # 升序
        self.assertEqual(set(df.columns), {"date", "open", "high", "low", "close", "volume", "amount"})
        self.assertEqual(float(df["open"].iloc[1]), 3450.5)
        self.assertEqual(float(df["close"].iloc[0]), 3448.0)
        self.assertTrue(pd.isna(df["low"].iloc[1]))                 # 缺字段 -> NaN，不是 0


class TestStockBasic(ServiceCase):
    def test_market_rules_and_normalization(self):
        """inst 前缀优先取 full_symbol 后缀，否则按 6 位代码推断；list_date 归一成 YYYYMMDD。"""
        docs = [
            {"code": "600519", "full_symbol": "600519.SH", "name": "贵州茅台", "list_date": "2001-08-27"},
            {"code": "000001", "full_symbol": "", "name": "平安银行", "list_date": None},
            {"code": "300750", "full_symbol": None, "name": "宁德时代", "list_date": "2018-06-11"},
            {"code": "430047", "full_symbol": "430047.BJ", "name": "北交所股", "list_date": "2021-11-15"},
            {"code": "830799", "full_symbol": "830799.BJ", "name": "北证股", "list_date": "2023-03-01"},
            {"code": "ABC123", "full_symbol": "", "name": "坏代码", "list_date": "2020-01-01"},
            {"code": "12345", "full_symbol": "", "name": "位数不足", "list_date": "2020-01-01"},
            {"name": "无代码", "list_date": "2020-01-01"},
        ]
        reader, _client = make_reader(collections={"stock_basic_info": FakeCollection(docs)})
        df = reader.stock_basic()
        self.assertEqual(list(df.columns), ["inst", "name", "list_date"])
        rows = df.set_index("inst")
        self.assertEqual(rows["name"]["SH600519"], "贵州茅台")
        self.assertEqual(rows["list_date"]["SH600519"], "20010827")
        self.assertEqual(rows["list_date"]["SZ000001"], "")          # list_date 为空 -> 空串
        self.assertEqual(rows["list_date"]["SZ300750"], "20180611")  # full_symbol 缺失时按代码推断市场
        self.assertEqual(rows["list_date"]["BJ430047"], "20211115")
        self.assertEqual(rows["list_date"]["BJ830799"], "20230301")
        self.assertEqual(len(df), 5)                                 # 坏代码 / 位数不足 / 无代码都被剔除


class TestStockCloses(ServiceCase):
    def test_close_series_with_symbol_fallback(self):
        """收盘价表：symbol 缺失时用 code；数值字符串转 float；index 是 inst。"""
        docs = [{"trade_date": "2024-01-05", "adjust": "none", "symbol": "600000", "close": "10.50"},
                {"trade_date": "2024-01-05", "adjust": "none", "code": "000001", "close": 19.1},
                {"trade_date": "2024-01-05", "adjust": "none", "symbol": "830799", "close": 5.5},
                {"trade_date": "2024-01-05", "adjust": "none", "symbol": "60A000", "close": 1.0},
                {"trade_date": "2024-01-05", "adjust": "none", "symbol": "600004", "close": "30"}]
        reader, _client = make_reader(collections={"stock_daily_quotes": FakeCollection(docs)})
        s = reader.stock_closes("2024-01-05")
        self.assertEqual(s.index.tolist(), ["SH600000", "SZ000001", "BJ830799", "SH600004"])
        self.assertEqual(s.dtype, float)
        self.assertEqual(float(s["SH600000"]), 10.5)
        self.assertEqual(float(s["SH600004"]), 30.0)


# ---------------------------------------------------------------- 对账与只读守卫

class TestReconcile(ServiceCase):
    def _prepare_part(self, closes: dict[str, float]) -> Layout:
        lay = Layout(self.root / "data")
        lay.daily_dir.mkdir(parents=True)
        rows = [{"ts_code": ts, "trade_date": "20240105", "close": c} for ts, c in closes.items()]
        (lay.daily_dir / "part_20240105.parquet").parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(lay.daily_dir / "part_20240105.parquet", index=False)
        return lay

    def test_payload_matches_when_prices_agree(self):
        """收盘价一致的 payload：ok 为真、mismatch 为 0、日期是 ISO 格式。"""
        lay = self._prepare_part({f"60000{k}.SH": 10.0 + k for k in range(4)})
        theirs = pd.Series({f"SH60000{k}": 10.0 + k for k in range(4)}, dtype=float)
        reader = mock.Mock()
        reader.stock_closes.return_value = theirs
        rec = reconcile(lay, reader, "20240105")
        self.assertEqual((rec["date"], rec["n_service"], rec["n_mongo"], rec["n_compared"]), ("2024-01-05", 4, 4, 4))
        self.assertEqual(rec["n_mismatch"], 0)
        self.assertTrue(rec["ok"])
        self.assertEqual(rec["examples"], [])
        self.assertIn("checked_at", rec)
        reader.stock_closes.assert_called_once_with("2024-01-05")

    def test_mismatches_counted_and_ok_flips_false(self):
        """偏差 <= 0.0051 不算不一致；超过 5 只不一致时 ok 翻为假，examples 带具体值。"""
        closes = {f"60000{k}.SH": 10.0 for k in range(10)}
        lay = self._prepare_part(closes)
        theirs = pd.Series({f"SH60000{k}": (10.0 if k < 4 else 11.0) for k in range(10)}, dtype=float)
        reader = mock.Mock()
        reader.stock_closes.return_value = theirs
        rec = reconcile(lay, reader, "20240105")
        self.assertEqual(rec["n_compared"], 10)
        self.assertEqual(rec["n_mismatch"], 6)
        self.assertFalse(rec["ok"])                                # 6 > max(5, 0.001*10)
        self.assertEqual(len(rec["examples"]), 6)
        inst, mine, mongo = rec["examples"][0]
        self.assertEqual((inst, mine, mongo), ("SH600004", 10.0, 11.0))
        # 容差内（0.005 < 0.0051）不算不一致
        theirs2 = pd.Series({f"SH60000{k}": 10.005 for k in range(10)}, dtype=float)
        reader.stock_closes.return_value = theirs2
        self.assertTrue(reconcile(lay, reader, "20240105")["ok"])


class TestReadOnlyGuard(unittest.TestCase):
    FORBIDDEN = ("insert_one(", "insert_many(", "update_one(", "update_many(", "replace_one(", "delete_one(",
                 "delete_many(", "find_one_and_update(", "find_one_and_replace(", "find_one_and_delete(",
                 "bulk_write(", "drop(", "create_index(")

    def test_mongo_layers_contain_no_write_operations(self):
        """静态守卫：mongo_source 与 runner 的源码里不能出现任何 Mongo 写操作（服务对 Mongo 只读）。"""
        base = Path(__file__).resolve().parents[1] / "pipeline"
        for name in ("mongo_source.py", "runner.py"):
            text = (base / name).read_text(encoding="utf-8")
            for token in self.FORBIDDEN:
                self.assertNotIn(token, text, f"{name} 不应包含 {token}")
        # mongo_source 的文档字符串本身声明只读，别把它改丢了
        self.assertIn("只读", (base / "mongo_source.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
