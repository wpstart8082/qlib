"""Mongo 只读访问：交易日历、指数行情、股票基础信息、收盘价对账。

TradingAgents-CN 负责往 Mongo 里写，这个服务只读。本模块只封装 find / ping，没有任何写操作；
连接串里带密码，所以异常信息先脱敏再抛给日志。
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any

import pandas as pd
from pymongo import MongoClient
from pymongo.errors import PyMongoError

_URI_CREDS = re.compile(r"(mongodb(?:\+srv)?://)[^@\s/]+@")


def scrub(text: str) -> str:
    """把连接串里的 用户:密码@ 抹掉。"""
    return _URI_CREDS.sub(r"\1***@", text)


def _iso(v: Any) -> str:
    """cal_date / trade_date 既可能是 'YYYY-MM-DD' 字符串，也可能是 BSON 日期。"""
    if isinstance(v, datetime):
        return v.strftime("%Y-%m-%d")
    return str(v)[:10]


class MongoUnavailable(RuntimeError):
    """连不上 Mongo。"""


class MongoReader:
    def __init__(self, uri: str, database: str, timeout_ms: int = 10000):
        self._client = MongoClient(
            uri,
            serverSelectionTimeoutMS=timeout_ms,
            connectTimeoutMS=timeout_ms,
            socketTimeoutMS=timeout_ms,
            appname="pool5d-service",
        )
        self._db = self._client[database]
        self.server: str | None = None

    def close(self) -> None:
        self._client.close()

    def check(self) -> tuple[bool, str]:
        """(是否可用, 说明)。说明里不含凭据。"""
        try:
            res = self._client.admin.command("ping")
            self.server = str(res.get("ok", ""))
            return True, "ok"
        except PyMongoError as e:
            return False, scrub(f"{type(e).__name__}: {e}")

    def _find(self, coll: str, query: dict, proj: dict | None = None, sort: list | None = None) -> list[dict]:
        try:
            cur = self._db[coll].find(query, {"_id": 0, **(proj or {})})
            if sort:
                cur = cur.sort(sort)
            return list(cur)
        except PyMongoError as e:
            raise MongoUnavailable(scrub(f"读取 {coll} 失败：{type(e).__name__}: {e}")) from e

    # ------------------------------------------------------------------ 各集合
    def trading_days(self, start: str, end: str) -> list[str]:
        """[start, end] 内的开市日（YYYY-MM-DD），来自 trade_calendar（is_open 为真）。"""
        docs = self._find("trade_calendar", {"cal_date": {"$gte": start, "$lte": end}}, {"cal_date": 1, "is_open": 1})
        if not docs:
            # cal_date 可能是日期类型，字符串比较匹配不到：换成日期范围再试一次
            lo = datetime.strptime(start, "%Y-%m-%d")
            hi = datetime.strptime(end, "%Y-%m-%d")
            docs = self._find("trade_calendar", {"cal_date": {"$gte": lo, "$lte": hi}}, {"cal_date": 1, "is_open": 1})
        days: dict[str, bool] = {}
        for d in docs:
            iso = _iso(d.get("cal_date"))
            if iso:
                days[iso] = days.get(iso, False) or bool(d.get("is_open"))
        return sorted(k for k, v in days.items() if v)

    def index_bars(self, code: str, start: str, end: str) -> pd.DataFrame:
        """指数日K（index_daily_quotes，code 是不带后缀的 6 位代码）。列为 date/open/high/low/close/volume/amount。"""
        docs = self._find("index_daily_quotes", {"code": code, "trade_date": {"$gte": start, "$lte": end}},
                          {"trade_date": 1, "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1, "amount": 1},
                          sort=[("trade_date", 1)])
        df = pd.DataFrame([{
            "date": _iso(d.get("trade_date")),
            **{k: pd.to_numeric(d.get(k), errors="coerce") for k in ("open", "high", "low", "close", "volume", "amount")},
        } for d in docs])
        return df

    def stock_basic(self) -> pd.DataFrame:
        """股票基础信息：inst（SH600519）/ name / list_date（YYYYMMDD，可能为空）。"""
        docs = self._find("stock_basic_info", {}, {"code": 1, "symbol": 1, "full_symbol": 1, "name": 1, "list_date": 1})
        rows = []
        for d in docs:
            code6 = str(d.get("code") or d.get("symbol") or "").strip()
            if len(code6) != 6 or not code6.isdigit():
                continue
            fs = str(d.get("full_symbol") or "")
            mkt = fs.split(".")[-1].upper() if "." in fs else ("SH" if code6.startswith(("6",)) else "BJ" if code6.startswith(("4", "8", "92")) else "SZ")
            rows.append({"inst": f"{mkt}{code6}", "name": str(d.get("name") or ""), "list_date": str(d.get("list_date") or "").replace("-", "")[:8]})
        return pd.DataFrame(rows, columns=["inst", "name", "list_date"])

    def stock_closes(self, day: str) -> pd.Series:
        """某日全部个股的未复权收盘价（stock_daily_quotes，adjust == "none"），index 是 inst。"""
        docs = self._find("stock_daily_quotes", {"trade_date": day, "adjust": "none"}, {"symbol": 1, "code": 1, "close": 1})
        out: dict[str, float] = {}
        for d in docs:
            code6 = str(d.get("symbol") or d.get("code") or "").strip()
            if len(code6) != 6 or not code6.isdigit():
                continue
            mkt = "SH" if code6.startswith("6") else "BJ" if code6.startswith(("4", "8", "92")) else "SZ"
            v = pd.to_numeric(d.get("close"), errors="coerce")
            out[f"{mkt}{code6}"] = float(v)
        return pd.Series(out, dtype=float)
