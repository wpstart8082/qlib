"""鉴权：API 密钥（哈希存储 + 限频 + 日配额）与后台管理员令牌（HS256 JWT，标准库实现）。"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import secrets
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any

from fastapi import HTTPException, Request
from sqlalchemy import func, select

from .db_models import ApiKey, RequestLog

KEY_PREFIX = "p5d-"
BJT = timezone(timedelta(hours=8))       # 日配额按北京时间的自然日计
logger = logging.getLogger("pool5d_service.auth")


def http_error(status_code: int, code: str, message: str, headers: dict[str, str] | None = None) -> HTTPException:
    """鉴权与后台接口的错误。本服务所有错误响应的形状统一是 ``{"detail": {"code": ..., "message": ...}}``，
    调用方按 code 分支即可（评分接口的业务错误见 score_api.ApiError）。"""
    return HTTPException(status_code=status_code, detail={"code": code, "message": message}, headers=headers)


# --------------------------------------------------------------------- keys
def generate_api_key() -> tuple[str, str, str]:
    """返回 (明文, sha256, 展示用前缀)。明文只在这一次出现，库里只存哈希。"""
    raw = f"{KEY_PREFIX}{secrets.token_hex(16)}"
    return raw, hash_key(raw), raw[:10]


def hash_key(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass
class KeyInfo:
    id: int
    key_hash: str
    key_prefix: str
    name: str
    enabled: bool
    rate_limit_per_min: int
    daily_quota: int
    expires_at: datetime | None


class KeyCache:
    """api_keys 的内存镜像，请求路径上 O(1) 查找。"""

    def __init__(self, session_factory):
        self._session_factory = session_factory
        self._lock = threading.Lock()
        self._by_hash: dict[str, KeyInfo] = {}

    @staticmethod
    def _info(r: ApiKey) -> KeyInfo:
        return KeyInfo(
            id=r.id, key_hash=r.key_hash, key_prefix=r.key_prefix, name=r.name,
            enabled=bool(r.enabled and r.revoked_at is None),
            rate_limit_per_min=r.rate_limit_per_min, daily_quota=r.daily_quota, expires_at=r.expires_at,
        )

    def reload(self) -> None:
        session = self._session_factory()
        try:
            mapping = {r.key_hash: self._info(r) for r in session.query(ApiKey).all()}
            with self._lock:
                self._by_hash = mapping
        finally:
            session.close()

    def refresh_key(self, key_id: int) -> None:
        session = self._session_factory()
        try:
            row = session.get(ApiKey, key_id)
            with self._lock:
                if row is None:
                    self._by_hash = {h: k for h, k in self._by_hash.items() if k.id != key_id}
                    return
                self._by_hash.pop(row.key_hash, None)
                self._by_hash[row.key_hash] = self._info(row)
        finally:
            session.close()

    def lookup(self, key_hash: str) -> KeyInfo | None:
        with self._lock:
            info = self._by_hash.get(key_hash)
        if info is not None:
            return info
        return self._load_missing(key_hash)

    def _load_missing(self, key_hash: str) -> KeyInfo | None:
        """镜像里没有时回库按哈希查一行（唯一索引）。

        镜像只在启动时整体读一次，之后靠后台接口增删改时同步；``create-key`` 命令行是另一个进程
        直接写库，服务收不到通知，不回库的话新签发的密钥要重启才认。查到的并入镜像；查不到的
        （无效密钥）不缓存，避免被刷接口时镜像越积越多。"""
        session = self._session_factory()
        try:
            row = session.query(ApiKey).filter(ApiKey.key_hash == key_hash).one_or_none()
        except Exception:  # noqa: BLE001
            logger.exception("按哈希回查 API 密钥失败，按无效密钥处理")
            return None
        finally:
            session.close()
        if row is None:
            return None
        # setdefault：如果后台接口恰好在这次查库期间改过这把密钥并已写入镜像，以它写入的为准
        with self._lock:
            return self._by_hash.setdefault(key_hash, self._info(row))


# --------------------------------------------------------------- rate limits
class RateLimiter:
    """每分钟滑动窗口限频（进程内，单 worker）。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._hits: dict[int, deque[float]] = defaultdict(deque)

    def allow(self, key_id: int, limit_per_min: int) -> bool:
        if limit_per_min <= 0:
            return True
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key_id]
            while hits and now - hits[0] > 60.0:
                hits.popleft()
            if len(hits) >= limit_per_min:
                return False
            hits.append(now)
            return True

    def reset(self, key_id: int | None = None) -> None:
        with self._lock:
            if key_id is None:
                self._hits.clear()
            else:
                self._hits.pop(key_id, None)


class DailyQuota:
    """每个密钥的日调用配额；计数从 request_logs 懒加载（服务重启不丢）。"""

    def __init__(self, session_factory):
        self._session_factory = session_factory
        self._lock = threading.Lock()
        self._counters: dict[tuple[int, date], int] = {}

    @staticmethod
    def _today() -> date:
        return datetime.now(BJT).date()

    def check(self, key_id: int, quota: int) -> bool:
        if quota <= 0:
            return True
        day = self._today()
        with self._lock:
            slot = (key_id, day)
            if slot not in self._counters:
                self._counters[slot] = self._seed(key_id, day)
            return self._counters[slot] < quota

    def record(self, key_id: int) -> None:
        day = self._today()
        with self._lock:
            self._counters[(key_id, day)] = self._counters.get((key_id, day), 0) + 1
            for s in [s for s in self._counters if s[1] != day]:
                del self._counters[s]

    def _seed(self, key_id: int, day: date) -> int:
        start = datetime(day.year, day.month, day.day, tzinfo=BJT).astimezone(timezone.utc)
        session = self._session_factory()
        try:
            count = session.execute(
                select(func.count(RequestLog.id)).where(
                    RequestLog.api_key_id == key_id,
                    RequestLog.ts >= start.replace(tzinfo=None),
                )
            ).scalar_one()
            return int(count or 0)
        finally:
            session.close()


# --------------------------------------------------------------- JWT (HS256)
class JwtError(ValueError):
    """令牌无效（格式、签名、算法）。"""


class JwtExpired(JwtError):
    """令牌已过期。"""


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def jwt_encode(payload: dict[str, Any], secret: str) -> str:
    header = _b64url(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
    body = _b64url(json.dumps(payload, separators=(",", ":")).encode())
    sig = hmac.new(secret.encode("utf-8"), f"{header}.{body}".encode("ascii"), hashlib.sha256).digest()
    return f"{header}.{body}.{_b64url(sig)}"


def jwt_decode(token: str, secret: str) -> dict[str, Any]:
    parts = token.split(".")
    if len(parts) != 3:
        raise JwtError("令牌格式错误")
    try:
        header = json.loads(_b64url_decode(parts[0]))
        sig = _b64url_decode(parts[2])
    except (ValueError, TypeError) as e:
        raise JwtError("令牌格式错误") from e
    if not isinstance(header, dict) or header.get("alg") != "HS256":
        raise JwtError("不支持的签名算法")
    expected = hmac.new(secret.encode("utf-8"), f"{parts[0]}.{parts[1]}".encode("ascii"), hashlib.sha256).digest()
    if not hmac.compare_digest(expected, sig):
        raise JwtError("签名不匹配")
    try:
        payload = json.loads(_b64url_decode(parts[1]))
    except (ValueError, TypeError) as e:
        raise JwtError("令牌内容无法解析") from e
    if not isinstance(payload, dict):
        raise JwtError("令牌内容无法解析")
    exp = payload.get("exp")
    if exp is not None and float(exp) < time.time():
        raise JwtExpired("登录已过期")
    return payload


# ------------------------------------------------------------------ admin
class AdminAuth:
    def __init__(self, username: str, password: str, secret: str, expire_hours: int):
        self.username = username
        self.password = password
        self.secret = secret
        self.expire_hours = expire_hours
        self._fails: dict[str, tuple[int, float]] = {}
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        """没有配置密码时后台登录整体禁用。"""
        return bool(self.password)

    @staticmethod
    def _guard_key(ip: str, username: str) -> str:
        return f"{ip}|{username}"

    def is_locked(self, ip: str, username: str) -> int:
        """被锁定时返回剩余秒数，否则 0。"""
        key = self._guard_key(ip, username)
        with self._lock:
            entry = self._fails.get(key)
            if entry and entry[0] >= 5:
                remaining = 900.0 - (time.monotonic() - entry[1])
                if remaining > 0:
                    return int(remaining) + 1
                del self._fails[key]
        return 0

    def check_credentials(self, ip: str, username: str, password: str) -> bool:
        """5 次失败锁 15 分钟（按 来源 IP + 用户名 计）。"""
        key = self._guard_key(ip, username)
        with self._lock:
            entry = self._fails.get(key)
            if entry and entry[0] >= 5 and time.monotonic() - entry[1] < 900:
                raise http_error(429, "too_many_attempts", "尝试次数过多，请 15 分钟后重试")
        ok = hmac.compare_digest(username.encode(), self.username.encode()) and hmac.compare_digest(
            password.encode(), self.password.encode())
        with self._lock:
            if ok:
                self._fails.pop(key, None)
            else:
                fails, _ = self._fails.get(key, (0, 0.0))
                self._fails[key] = (fails + 1, time.monotonic())
        return ok

    def issue_token(self) -> str:
        now = int(time.time())
        return jwt_encode({"sub": self.username, "role": "admin", "iat": now, "exp": now + self.expire_hours * 3600},
                          self.secret)

    def verify_token(self, token: str) -> dict[str, Any]:
        try:
            payload = jwt_decode(token, self.secret)
        except JwtExpired as e:
            raise http_error(401, "token_expired", "登录已过期，请重新登录") from e
        except JwtError as e:
            raise http_error(401, "invalid_token", "无效凭证") from e
        if payload.get("role") != "admin":
            raise http_error(401, "invalid_token", "无效凭证")
        return payload


# ------------------------------------------------------------------ fastapi deps
def _state(request: Request):
    return request.app.state


def extract_api_key(request: Request) -> str | None:
    header = request.headers.get("x-api-key")
    if header:
        return header.strip()
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith(f"bearer {KEY_PREFIX}"):
        return auth[7:].strip()
    return None


async def require_api_key(request: Request) -> KeyInfo:
    state = _state(request)
    raw = extract_api_key(request)
    if not raw:
        raise http_error(401, "missing_api_key", "缺少 X-API-Key 请求头")
    info = state.key_cache.lookup(hash_key(raw))
    if info is None:
        raise http_error(401, "invalid_api_key", "API 密钥无效")
    if not info.enabled:
        raise http_error(403, "key_disabled", "API 密钥已被禁用或吊销")
    if info.expires_at is not None:
        exp = info.expires_at
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=timezone.utc)
        if exp < datetime.now(timezone.utc):
            raise http_error(403, "key_expired", "API 密钥已过期")
    if not state.rate_limiter.allow(info.id, info.rate_limit_per_min):
        raise http_error(429, "rate_limited", "请求频率超出该密钥限制", headers={"Retry-After": "60"})
    if not state.daily_quota.check(info.id, info.daily_quota):
        raise http_error(429, "quota_exceeded", "已达到该密钥当日调用配额")
    return info


async def require_admin(request: Request) -> dict[str, Any]:
    state = _state(request)
    auth = request.headers.get("authorization", "")
    if not auth.lower().startswith("bearer "):
        raise http_error(401, "not_logged_in", "未登录")
    return state.admin_auth.verify_token(auth[7:].strip())
