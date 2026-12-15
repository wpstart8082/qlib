"""Tushare 官方 HTTP 接口的最小客户端。

沿用 scripts/mongo_to_qlib/fetch_daily_raw.py 的调用方式（requests 直连、限频重试、
token 读自 TradingAgents-CN/.env）。token 只在内存里使用，任何日志都不输出它。
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Callable, Optional, Sequence

import pandas as pd
import requests

_RATE_KEYS = ("每分钟", "频率", "太快", "throttle", "too fast")
_PERM_KEYS = ("权限", "积分不足", "没有访问", "permission", "not allowed")


class TushareError(RuntimeError):
    def __init__(self, msg: str, code: Optional[int] = None):
        super().__init__(msg)
        self.msg = msg
        self.code = code


class TusharePermissionError(TushareError):
    """没有接口权限或积分不足 —— 不可重试。"""


class TushareRateLimitError(TushareError):
    """触发限频 —— 等待后可重试。"""


def load_token(env_file: Path | str, key: str = "TUSHARE_TOKEN") -> Optional[str]:
    """从 .env 读取 token；读不到返回 None（不抛异常，便于探测时友好提示）。"""
    env_file = Path(env_file)
    if not env_file.exists():
        return None
    text = env_file.read_text(encoding="utf-8")
    m = re.search(rf"^{re.escape(key)}=(\S+)\s*$", text, re.M)
    return m.group(1) if m else None


def classify_error(msg: str, code: Optional[int]) -> TushareError:
    if any(k in msg for k in _RATE_KEYS):
        return TushareRateLimitError(msg, code)
    if any(k in msg for k in _PERM_KEYS):
        return TusharePermissionError(msg, code)
    return TushareError(msg, code)


class TushareClient:
    """单线程、限频的 Tushare 客户端。query() 返回 DataFrame。"""

    def __init__(
        self,
        token: str,
        api_url: str = "http://api.tushare.pro",
        pace: float = 0.3,
        timeout: float = 60.0,
        max_retries: int = 6,
        log: Optional[Callable[[str], None]] = print,
    ):
        self._token = token
        self.api_url = api_url
        self.pace = max(pace, 0.05)
        self.timeout = timeout
        self.max_retries = max_retries
        self._last_call = 0.0
        self._log = log
        self.n_calls = 0

    def _scrub(self, msg: str) -> str:
        return msg.replace(self._token, "***") if self._token else msg

    def _throttle(self) -> None:
        wait = self._last_call + self.pace - time.time()
        if wait > 0:
            time.sleep(wait)

    def query(
        self,
        api_name: str,
        fields: Sequence[str] | str,
        max_retries: Optional[int] = None,
        **params,
    ) -> pd.DataFrame:
        """调用接口。fields 为空串时由服务端返回默认字段。

        限频时指数退避重试；无权限直接抛 TusharePermissionError。
        """
        if isinstance(fields, str):
            field_list = [f for f in fields.split(",") if f]
        else:
            field_list = list(fields)
        retries = self.max_retries if max_retries is None else max_retries
        last_err: Optional[TushareError] = None
        for attempt in range(retries):
            self._throttle()
            try:
                resp = requests.post(
                    self.api_url,
                    json={
                        "api_name": api_name,
                        "token": self._token,
                        "params": params,
                        "fields": ",".join(field_list),
                    },
                    timeout=self.timeout,
                )
                resp.raise_for_status()
                body = resp.json()
            except (requests.RequestException, ValueError) as e:  # 网络层错误
                last_err = TushareError(self._scrub(f"network error: {e!r}"))
                time.sleep(min(60, 5 * (attempt + 1)))
                continue
            self._last_call = time.time()
            self.n_calls += 1
            code = body.get("code", -1)
            if code == 0:
                data = body.get("data") or {}
                server_fields = data.get("fields") or field_list
                items = data.get("items") or []
                df = pd.DataFrame(items, columns=server_fields)
                # 统一成调用方要的字段顺序
                return df.reindex(columns=field_list) if field_list else df
            msg = self._scrub(str(body.get("msg", "")))
            err = classify_error(msg, code)
            if isinstance(err, TusharePermissionError):
                raise err
            if isinstance(err, TushareRateLimitError):
                # 限频：等一段时间再试，并把节奏放慢
                self.pace = min(self.pace * 1.5, 3.0)
                sleep_s = 30 * (attempt + 1)
                if self._log:
                    self._log(f"  rate limited on {api_name} ({msg[:60]}); sleep {sleep_s}s, pace -> {self.pace:.2f}s")
                time.sleep(sleep_s)
                last_err = err
                continue
            raise err
        raise last_err if last_err else TushareError("unknown tushare error")


def make_client(cfg: dict, log: Optional[Callable[[str], None]] = print) -> TushareClient:
    """按 base.yaml 的 tushare 段构造客户端；读不到 token 时抛 TusharePermissionError。"""
    t = cfg["tushare"]
    token = load_token(t["env_file"], t.get("token_key", "TUSHARE_TOKEN"))
    if not token:
        raise TusharePermissionError(f"未在 {t['env_file']} 找到 {t.get('token_key', 'TUSHARE_TOKEN')}")
    return TushareClient(token, api_url=t.get("api_url", "http://api.tushare.pro"), pace=float(t.get("pace", 0.3)), log=log)
