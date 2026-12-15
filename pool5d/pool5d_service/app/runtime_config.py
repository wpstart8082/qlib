"""运行时配置：存在 SQLite 里，后台改完立即生效（不用重启）。

每一项带默认值、类型、取值范围和说明；非法的值在写入时就拒绝（``ConfigError.errors`` 是
{键: 原因}），库里已有的坏值在加载时回退到默认值并记一条告警。
"""
from __future__ import annotations

import json
import logging
import re
import threading
from datetime import datetime
from typing import Any

from .cron import parse_cron
from .db_models import RuntimeConfigRow, utcnow

log = logging.getLogger("pool5d_service.runtime_config")
_TIME_RE = re.compile(r"^(\d{1,2}):(\d{1,2})$")


def _check_time(v: str) -> str:
    """``9:05`` 和 ``09:05`` 都接受，统一存成 ``HH:MM``。"""
    m = _TIME_RE.match(v)
    if not m:
        raise ValueError("时间格式应为 HH:MM")
    hh, mm = int(m.group(1)), int(m.group(2))
    if hh > 23 or mm > 59:
        raise ValueError("时间格式应为 HH:MM（00:00~23:59）")
    return f"{hh:02d}:{mm:02d}"


def _check_cron(v: str) -> str:
    parse_cron(v)
    return v


# key: {default, type, desc, min, max, max_len}
SCHEMA: dict[str, dict[str, Any]] = {
    "pipeline_cron": {"default": "0 17 * * mon-fri", "type": "cron", "max_len": 64,
                      "desc": "每日流水线的触发时间（5 字段 cron：分 时 日 月 周）"},
    "data_expected_time": {"default": "18:00", "type": "time",
                           "desc": "交易日过了这个时刻就认为当日数据应当就绪；早于它时期望日是上一交易日"},
    "retry_interval_minutes": {"default": 10, "type": "int", "min": 1, "max": 120,
                               "desc": "数据未就绪时的重试间隔（分钟）"},
    "retry_until": {"default": "23:30", "type": "time",
                    "desc": "当天最晚重试到几点；过了就等下一个交易日"},
    "sync_timeout_minutes": {"default": 90, "type": "int", "min": 5, "max": 480,
                             "desc": "单次流水线超过这个时长即终止（分钟）"},
    "default_topk": {"default": 0, "type": "int", "min": 0, "max": 50,
                     "desc": "请求没传 topk 时用的建议持仓数；0 = 用模型包里的值"},
    "max_instruments": {"default": 2000, "type": "int", "min": 1, "max": 5000,
                        "desc": "单次评分最多接受多少只股票"},
    "wait_seconds_max": {"default": 120, "type": "int", "min": 0, "max": 600,
                         "desc": "on_stale=wait 时最长等待秒数的上限（wait_seconds 不能超过它）"},
    "request_log_days": {"default": 30, "type": "int", "min": 1, "max": 365, "desc": "请求日志保留天数"},
    "task_hours": {"default": 24, "type": "int", "min": 1, "max": 720, "desc": "异步任务记录保留小时数"},
    "model_pin": {"default": "", "type": "str", "max_len": 64,
                  "desc": "固定使用的模型版本目录名（如 2026-12-10）；留空 = 跟随 /models/CURRENT"},
    "reconcile_mongo": {"default": True, "type": "bool",
                        "desc": "流水线结束后拿当日收盘价与 Mongo stock_daily_quotes 对账（只读）"},
}


class ConfigError(ValueError):
    def __init__(self, errors: dict[str, str]):
        super().__init__(json.dumps(errors, ensure_ascii=False))
        self.errors = errors


def coerce(key: str, raw: Any) -> Any:
    """按 SCHEMA 把输入转成合法值；不合法抛 ValueError（带中文原因）。"""
    spec = SCHEMA[key]
    typ = spec["type"]
    if typ == "int":
        if isinstance(raw, bool):
            raise ValueError("必须是整数")
        if isinstance(raw, float) and raw.is_integer():
            raw = int(raw)            # JSON 里的 10.0 也是整数
        try:
            v = int(str(raw).strip())
        except ValueError as e:
            raise ValueError("必须是整数") from e
        if v < spec["min"] or v > spec["max"]:
            raise ValueError(f"必须在 {spec['min']}~{spec['max']} 之间")
        return v
    if typ == "bool":
        if isinstance(raw, bool):
            return raw
        s = str(raw).strip().lower()
        if s in ("true", "1", "yes", "on"):
            return True
        if s in ("false", "0", "no", "off", ""):
            return False
        raise ValueError("必须是 true / false")
    v = str(raw).strip()
    if len(v) > spec.get("max_len", 256):
        raise ValueError(f"长度不能超过 {spec['max_len']} 个字符")
    if typ == "time":
        return _check_time(v)
    if typ == "cron":
        try:
            return _check_cron(v)
        except ValueError as e:
            raise ValueError(str(e)) from e
    return v


class RuntimeConfig:
    def __init__(self, session_factory):
        self._session_factory = session_factory
        self._lock = threading.Lock()
        self._values: dict[str, Any] = {k: s["default"] for k, s in SCHEMA.items()}

    # ------------------------------------------------------------------ 读写
    def load(self, overrides: dict[str, Any] | None = None) -> None:
        """从库里读出全部配置；库里的坏值回退默认值。overrides 是启动参数里的强制值（不再允许热改）。"""
        session = self._session_factory()
        try:
            rows = {r.key: r.value for r in session.query(RuntimeConfigRow).all()}
        finally:
            session.close()
        values: dict[str, Any] = {}
        for key, spec in SCHEMA.items():
            v = spec["default"]
            if key in rows:
                try:
                    v = coerce(key, json.loads(rows[key]))
                except (ValueError, TypeError) as e:
                    log.warning("运行时配置 %s 的库内值无效，已回退默认：%s", key, e)
            values[key] = v
        for key, raw in (overrides or {}).items():
            if key in SCHEMA:
                values[key] = coerce(key, raw)
        with self._lock:
            self._values = values

    def get(self, key: str) -> Any:
        with self._lock:
            return self._values[key]

    def get_int(self, key: str) -> int:
        return int(self.get(key))

    def get_bool(self, key: str) -> bool:
        return bool(self.get(key))

    def set_many(self, values: dict[str, Any]) -> None:
        """批量更新：先整体校验，任一项不合法则一项都不写。需要重启的字段会出现在 ConfigError 里。"""
        errors: dict[str, str] = {}
        clean: dict[str, Any] = {}
        for key, raw in values.items():
            if key not in SCHEMA:
                errors[key] = "未知的配置项"
                continue
            try:
                clean[key] = coerce(key, raw)
            except ValueError as e:
                errors[key] = str(e)
        if errors:
            raise ConfigError(errors)
        now = utcnow().replace(tzinfo=None)
        session = self._session_factory()
        try:
            for key, v in clean.items():
                row = session.get(RuntimeConfigRow, key)
                if row is None:
                    session.add(RuntimeConfigRow(key=key, value=json.dumps(v, ensure_ascii=False), updated_at=now))
                else:
                    row.value = json.dumps(v, ensure_ascii=False)
                    row.updated_at = now
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
        with self._lock:
            self._values.update(clean)

    # ------------------------------------------------------------------ 展示
    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            values = dict(self._values)
        return {
            k: {"value": values[k], "default": s["default"], "type": s["type"], "desc": s["desc"],
                **{m: s[m] for m in ("min", "max", "max_len") if m in s}}
            for k, s in SCHEMA.items()
        }

    def as_dict(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._values)
