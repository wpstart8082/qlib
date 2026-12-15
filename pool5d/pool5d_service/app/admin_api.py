"""/api/admin 后台接口：登录、概览、数据与流水线、模型、密钥、请求日志、配置、自检。

除登录外全部要求管理员令牌（Authorization: Bearer <token>）。没有配置 POOL5D_ADMIN_PASSWORD 时登录整体禁用。
这里不记请求日志，也不占 /v1 的配额。
"""
from __future__ import annotations

import json
import logging
import shutil
import time
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from .. import __version__
from .auth import BJT, AdminAuth, generate_api_key, http_error, require_admin
from .db_models import ApiKey, RequestLog
from .runtime_config import ConfigError
from .score_api import ApiError, ScoreRequest, _sheet, _status_payload, execute, mongo_status

log = logging.getLogger("pool5d_service.api.admin")
router = APIRouter(prefix="/api/admin", tags=["admin"])


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")
    return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "unknown")


def _http(e: ApiError) -> HTTPException:
    return e.to_http()


# ---------------------------------------------------------------------- 登录
class LoginBody(BaseModel):
    username: str
    password: str


@router.post("/login")
async def login(body: LoginBody, request: Request):
    admin: AdminAuth = request.app.state.admin_auth
    if not admin.enabled:
        raise http_error(503, "admin_disabled", "后台未启用：请设置 POOL5D_ADMIN_PASSWORD 后重启服务")
    lock_left = admin.is_locked(_client_ip(request), body.username)
    if lock_left:
        raise http_error(429, "too_many_attempts", f"尝试次数过多，请 {lock_left} 秒后重试")
    if not admin.check_credentials(_client_ip(request), body.username, body.password):
        raise http_error(401, "bad_credentials", "用户名或密码错误")
    return {"token": admin.issue_token(), "expires_in": admin.expire_hours * 3600, "username": body.username}


# ---------------------------------------------------------------------- 概览
def _request_stats(session, start: datetime) -> dict[str, Any]:
    total = session.execute(select(func.count(RequestLog.id)).where(RequestLog.ts >= start)).scalar_one()
    ok = session.execute(select(func.count(RequestLog.id)).where(RequestLog.ts >= start, RequestLog.status_code < 400)).scalar_one()
    err4 = session.execute(
        select(func.count(RequestLog.id)).where(RequestLog.ts >= start, RequestLog.status_code.between(400, 499))).scalar_one()
    err5 = session.execute(select(func.count(RequestLog.id)).where(RequestLog.ts >= start, RequestLog.status_code >= 500)).scalar_one()
    lat = session.execute(
        select(RequestLog.latency_ms).where(RequestLog.ts >= start, RequestLog.status_code < 400)
        .order_by(RequestLog.latency_ms)).scalars().all()

    def pct(q: float) -> int:
        return int(lat[min(int(len(lat) * q), len(lat) - 1)]) if lat else 0

    return {"total": int(total or 0), "success": int(ok or 0), "client_errors": int(err4 or 0), "server_errors": int(err5 or 0),
            "success_rate": round((int(ok or 0) / int(total or 0)) * 100, 2) if total else None,
            "latency_avg_ms": int(sum(lat) / len(lat)) if lat else 0, "latency_p50_ms": pct(0.50), "latency_p95_ms": pct(0.95)}


@router.get("/overview")
async def overview(request: Request, _: dict = Depends(require_admin)) -> dict[str, Any]:
    state = request.app.state
    now = datetime.now(timezone.utc)
    session = state.session_factory()
    try:
        hour_ago, day_ago, since = now - timedelta(hours=1), now - timedelta(days=1), now - timedelta(hours=24)
        requests_1h, requests_24h = _request_stats(session, hour_ago), _request_stats(session, day_ago)
        logs = session.execute(
            select(RequestLog.ts, RequestLog.status_code, RequestLog.latency_ms).where(RequestLog.ts >= since)).all()
        buckets: dict[str, dict[str, list[int]]] = {}
        for ts, code, latency in logs:
            hour = ts.astimezone(BJT).strftime("%m-%d %H:00")
            b = buckets.setdefault(hour, {"total": [], "ok": [], "err": []})
            b["total"].append(latency or 0)
            (b["ok"] if (code or 0) < 400 else b["err"]).append(latency or 0)
        series = [{"hour": h, "count": len(v["total"]), "ok": len(v["ok"]), "error": len(v["err"]),
                   "latency_avg_ms": int(sum(v["total"]) / len(v["total"])) if v["total"] else 0} for h, v in sorted(buckets.items())]

        def _top(field, n: int = 8) -> list[dict]:
            rows = session.execute(
                select(field, func.count(RequestLog.id)).where(RequestLog.ts >= since).group_by(field)
                .order_by(func.count(RequestLog.id).desc()).limit(n)).all()
            return [{"name": r[0] or "-", "count": int(r[1])} for r in rows]

        top_keys, top_dates, top_errors = _top(RequestLog.api_key_name), _top(RequestLog.date), _top(RequestLog.error, 5)
    finally:
        session.close()

    disk = None
    try:
        d = shutil.disk_usage(str(state.settings.data_dir))
        disk = {"used_gb": round(d.used / 1024**3, 1), "total_gb": round(d.total / 1024**3, 1)}
    except OSError:
        pass
    mem = None
    try:
        import psutil

        vm = psutil.virtual_memory()
        mem = {"used_gb": round(vm.used / 1024**3, 1), "total_gb": round(vm.total / 1024**3, 1), "percent": vm.percent}
    except ImportError:
        pass
    data = _status_payload(state)
    return {
        "service": {"version": __version__, "env": state.settings.env,
                    "started_at": datetime.fromtimestamp(state.started_at, tz=BJT).isoformat(), "uptime_s": int(time.time() - state.started_at)},
        "requests_1h": requests_1h, "requests_24h": requests_24h, "hourly_series": series,
        "top_keys": top_keys, "top_dates": top_dates, "top_errors": top_errors,
        "data": {k: data[k] for k in ("ready_date", "expected_date", "stale", "pipeline", "snapshots", "mongo", "tushare")},
        "model": data["model"],
        "system": {"disk": disk, "memory": mem},
    }


# ------------------------------------------------------------------ 数据与流水线
@router.get("/data")
async def data_status(request: Request, _: dict = Depends(require_admin)) -> dict[str, Any]:
    state = request.app.state
    store = state.store
    store.refresh(force=True)
    dates = store.dates()
    recent = []
    for d in dates[-15:][::-1]:
        meta = store.meta(d)
        recent.append({"date": d, "n_rows": meta.get("n_rows"), "u2_size": meta.get("u2_size"), "pool_size": meta.get("pool_size"),
                       "built_at": meta.get("built_at"), "dataset": meta.get("dataset")})
    reconcile = {}
    try:
        reconcile = json.loads((state.settings.state_dir / "reconcile.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    pipe = state.runner.status()
    return {
        "ready_date": store.latest(), "state": store.state(), "calendar": store.calendar_info(),
        "snapshots": {"first": dates[0] if dates else None, "last": dates[-1] if dates else None, "count": len(dates), "recent": recent},
        "pipeline": {"running": pipe["running"], "current": pipe["current"], "last": pipe["last"], "history": pipe["history"],
                     "scheduler": state.scheduler.status() if getattr(state, "scheduler", None) is not None else None,
                     "runs": state.runner.runs(30)},
        "reconcile": reconcile,
    }


@router.get("/data/scores")
async def data_scores(request: Request, date: str | None = None, limit: int = 30, _: dict = Depends(require_admin)) -> dict[str, Any]:
    """某日默认打分表的前 N 行（后台预览用）。"""
    state = request.app.state
    store = state.store
    store.refresh(force=True)
    day = date or store.latest()
    if day is None or not store.has(day):
        raise http_error(404, "snapshot_missing", "这一天没有快照")
    try:
        body = _sheet(state, day, max(1, min(int(limit), 500)), True, None)
    except ApiError as e:
        raise _http(e) from e
    return body


class RunBody(BaseModel):
    force: bool = False


@router.post("/pipeline/run")
async def pipeline_run(body: RunBody, request: Request, _: dict = Depends(require_admin)) -> dict[str, Any]:
    state = request.app.state
    info = state.runner.start("manual", force=bool(body.force))
    if info is None:
        raise HTTPException(status_code=409, detail={"code": "busy", "message": "已有一次流水线在运行"})
    log.info("后台手动触发流水线（force=%s）", body.force)
    return {"started": True, "run": info}


@router.get("/pipeline/logs")
async def pipeline_logs(request: Request, lines: int = 200, _: dict = Depends(require_admin)) -> dict[str, Any]:
    n = max(1, min(int(lines), 2000))
    return {"lines": request.app.state.runner.tail(n)}


@router.get("/pipeline/runs")
async def pipeline_runs(request: Request, limit: int = 50, _: dict = Depends(require_admin)) -> dict[str, Any]:
    return {"runs": request.app.state.runner.runs(max(1, min(int(limit), 500)))}


# ---------------------------------------------------------------------- 密钥
class KeyCreateBody(BaseModel):
    name: str = Field(..., min_length=1, max_length=128)
    note: str = ""
    rate_limit_per_min: int = Field(60, ge=0, le=10000)
    daily_quota: int = Field(0, ge=0, le=10_000_000)
    expires_days: int | None = Field(None, ge=1, le=3650, description="有效天数，空=永久")


class KeyUpdateBody(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=128)
    note: str | None = None
    enabled: bool | None = None
    rate_limit_per_min: int | None = Field(None, ge=0, le=10000)
    daily_quota: int | None = Field(None, ge=0, le=10_000_000)
    expires_days: int | None = Field(None, ge=1, le=3650)


def _key_row(row: ApiKey) -> dict[str, Any]:
    return {
        "id": row.id, "key_prefix": row.key_prefix, "name": row.name, "note": row.note,
        "enabled": bool(row.enabled and row.revoked_at is None), "revoked": row.revoked_at is not None,
        "rate_limit_per_min": row.rate_limit_per_min, "daily_quota": row.daily_quota,
        "expires_at": row.expires_at.isoformat() if row.expires_at else None,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "last_used_at": row.last_used_at.isoformat() if row.last_used_at else None, "total_calls": row.total_calls,
    }


@router.get("/keys")
async def list_keys(request: Request, _: dict = Depends(require_admin)) -> dict[str, Any]:
    session = request.app.state.session_factory()
    try:
        rows = session.query(ApiKey).order_by(ApiKey.id.desc()).all()
        return {"keys": [_key_row(r) for r in rows]}
    finally:
        session.close()


@router.post("/keys")
async def create_key(body: KeyCreateBody, request: Request, _: dict = Depends(require_admin)) -> dict[str, Any]:
    state = request.app.state
    raw, key_hash, prefix = generate_api_key()
    expires = datetime.now(timezone.utc) + timedelta(days=body.expires_days) if body.expires_days else None
    session = state.session_factory()
    try:
        row = ApiKey(key_hash=key_hash, key_prefix=prefix, name=body.name, note=body.note, enabled=True,
                     rate_limit_per_min=body.rate_limit_per_min, daily_quota=body.daily_quota, expires_at=expires)
        session.add(row)
        session.commit()
        state.key_cache.refresh_key(row.id)
        log.info("签发 API 密钥：%s（%s）", prefix, body.name)
        return {"key": _key_row(row), "plaintext": raw}       # 明文只在这一次出现
    finally:
        session.close()


@router.patch("/keys/{key_id}")
async def update_key(key_id: int, body: KeyUpdateBody, request: Request, _: dict = Depends(require_admin)) -> dict[str, Any]:
    state = request.app.state
    session = state.session_factory()
    try:
        row = session.get(ApiKey, key_id)
        if row is None:
            raise http_error(404, "key_not_found", "密钥不存在")
        for k in ("name", "note", "rate_limit_per_min", "daily_quota"):
            if getattr(body, k) is not None:
                setattr(row, k, getattr(body, k))
        if body.enabled is not None:
            row.enabled = body.enabled
            if body.enabled:
                row.revoked_at = None
        if body.expires_days is not None:
            row.expires_at = datetime.now(timezone.utc) + timedelta(days=body.expires_days)
        session.commit()
        state.key_cache.refresh_key(row.id)
        return {"key": _key_row(row)}
    finally:
        session.close()


@router.delete("/keys/{key_id}")
async def revoke_key(key_id: int, request: Request, _: dict = Depends(require_admin)) -> dict[str, Any]:
    state = request.app.state
    session = state.session_factory()
    try:
        row = session.get(ApiKey, key_id)
        if row is None:
            raise http_error(404, "key_not_found", "密钥不存在")
        row.enabled = False
        row.revoked_at = datetime.now(timezone.utc)
        session.commit()
        state.key_cache.refresh_key(row.id)
        state.rate_limiter.reset(key_id)
        log.info("吊销 API 密钥：%s（%s）", row.key_prefix, row.name)
        return {"key": _key_row(row)}
    finally:
        session.close()


@router.get("/keys/{key_id}/usage")
async def key_usage(key_id: int, request: Request, limit: int = 50, _: dict = Depends(require_admin)) -> dict[str, Any]:
    session = request.app.state.session_factory()
    try:
        row = session.get(ApiKey, key_id)
        if row is None:
            raise http_error(404, "key_not_found", "密钥不存在")
        day_start = datetime.now(BJT).replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc)
        today = session.execute(
            select(func.count(RequestLog.id)).where(RequestLog.api_key_id == key_id, RequestLog.ts >= day_start)).scalar_one()
        logs = session.execute(
            select(RequestLog).where(RequestLog.api_key_id == key_id).order_by(RequestLog.ts.desc()).limit(min(int(limit), 200))
        ).scalars().all()
        return {"key": _key_row(row), "today_calls": int(today or 0), "recent_logs": [_log_row(l) for l in logs]}
    finally:
        session.close()


# ---------------------------------------------------------------------- 请求日志
def _log_row(r: RequestLog) -> dict[str, Any]:
    return {"ts": r.ts.isoformat(), "api_key_name": r.api_key_name, "endpoint": r.endpoint, "status_code": r.status_code,
            "latency_ms": r.latency_ms, "score_ms": r.score_ms, "model": r.model, "date": r.date, "n_instruments": r.n_instruments,
            "n_scored": r.n_scored, "task_id": r.task_id, "client_ip": r.client_ip, "error": r.error}


@router.get("/logs")
async def list_logs(request: Request, limit: int = 50, status: str | None = None, key_id: int | None = None,
                    date: str | None = None, _: dict = Depends(require_admin)) -> dict[str, Any]:
    session = request.app.state.session_factory()
    try:
        q = select(RequestLog).order_by(RequestLog.ts.desc()).limit(min(max(int(limit), 1), 500))
        if status == "error":
            q = q.where(RequestLog.status_code >= 400)
        elif status == "ok":
            q = q.where(RequestLog.status_code < 400)
        elif status and status.isdigit():
            q = q.where(RequestLog.status_code == int(status))
        if key_id:
            q = q.where(RequestLog.api_key_id == int(key_id))
        if date:
            q = q.where(RequestLog.date == date)
        rows = session.execute(q).scalars().all()
        return {"logs": [_log_row(r) for r in rows]}
    finally:
        session.close()


# ---------------------------------------------------------------------- 配置
@router.get("/config")
async def get_config(request: Request, _: dict = Depends(require_admin)) -> dict[str, Any]:
    state = request.app.state
    snap = state.cfg.snapshot()
    return {"config": [{"key": k, **v} for k, v in snap.items()], "env": state.settings.safe_summary(),
            "warnings": state.settings.warnings()}


@router.put("/config")
async def put_config(values: dict[str, Any], request: Request, _: dict = Depends(require_admin)) -> dict[str, Any]:
    state = request.app.state
    try:
        state.cfg.set_many(values)
    except ConfigError as e:
        raise HTTPException(status_code=422, detail={"code": "invalid_config", "message": "配置项不合法", "errors": e.errors}) from e
    pin = str(state.cfg.get("model_pin") or "")
    try:
        state.models.set_pin(pin)            # 空串 = 跟随 CURRENT
    except ValueError as e:
        state.cfg.set_many({"model_pin": state.models.pin})      # 版本不存在：配置退回原来的固定值
        raise HTTPException(status_code=422, detail={"code": "invalid_config", "message": str(e),
                                                     "errors": {"model_pin": str(e)}}) from e
    state.db_writer.set_retention(state.cfg.get_int("request_log_days"), state.cfg.get_int("task_hours"))
    return {"applied": sorted(values), "restart_required": []}


# ---------------------------------------------------------------------- 模型
@router.get("/models")
async def models_status(request: Request, _: dict = Depends(require_admin)) -> dict[str, Any]:
    state = request.app.state
    return {"status": state.models.status(), "versions": state.models.versions(), "pin": state.cfg.get("model_pin")}


class PinBody(BaseModel):
    version: str = Field("", max_length=64, description="要固定的模型包版本；空串 = 跟随 CURRENT")


@router.post("/models/pin")
async def model_pin(body: PinBody, request: Request, _: dict = Depends(require_admin)) -> dict[str, Any]:
    state = request.app.state
    version = body.version.strip()
    try:
        state.models.set_pin(version)
    except ValueError as e:
        raise http_error(422, "invalid_request", str(e)) from e
    state.cfg.set_many({"model_pin": version})
    return {"pin": version, "follow_current": not version, "status": state.models.status()}


# ---------------------------------------------------------------------- 自检
@router.post("/selftest")
async def selftest(request: Request, _: dict = Depends(require_admin)) -> dict[str, Any]:
    state = request.app.state
    t0 = time.perf_counter()
    checks = run_selftest(state)
    passed = sum(1 for c in checks if c["passed"])
    return {"passed": passed == len(checks), "summary": f"{passed}/{len(checks)} 项通过",
            "total_ms": int((time.perf_counter() - t0) * 1000), "checks": checks,
            "ran_at": datetime.now(BJT).isoformat()}


def run_selftest(state) -> list[dict[str, Any]]:
    """逐项检查：模型、快照、冒烟评分、Mongo、Tushare 配置、数据卷、数据库、流水线。"""
    checks: list[dict[str, Any]] = []

    def add(name: str, fn) -> None:
        t = time.perf_counter()
        try:
            detail = fn()
            checks.append({"name": name, "passed": True, "detail": str(detail), "latency_ms": int((time.perf_counter() - t) * 1000)})
        except Exception as e:  # noqa: BLE001
            checks.append({"name": name, "passed": False, "detail": f"{type(e).__name__}: {e}",
                           "latency_ms": int((time.perf_counter() - t) * 1000)})

    def _model():
        b = state.models.active()
        if b is None:
            raise RuntimeError(f"没有加载模型：{(state.models.status() or {}).get('error') or 'CURRENT 不存在'}")
        return f"{b['version']}，训练到 {b.get('train_end')}，{len(b['_models'])} 个模型，{len(b['cols'])} 个特征"
    add("模型包", _model)

    def _snapshot():
        state.store.refresh(force=True)
        dates = state.store.dates()
        if not dates:
            raise RuntimeError("没有任何交易日的快照（数据卷还没初始化，或流水线一直失败）")
        return f"{dates[0]} ~ {dates[-1]}，共 {len(dates)} 个交易日"
    add("特征快照", _snapshot)

    def _smoke():
        body = execute(state, ScoreRequest(on_stale="fallback", with_detail=False, topk=5))
        return f"打分日 {body['date']}，{len(body['scores'])} 只，评分 {body['timings']['score_ms']} ms"
    add("冒烟评分", _smoke)

    def _mongo():
        r = mongo_status(state.settings)
        if not r.get("ok"):
            raise RuntimeError(str(r.get("detail")))
        return str(r.get("detail"))
    add("Mongo 连接", _mongo)

    def _tushare():
        if not state.settings.resolve_tushare_token():
            raise RuntimeError("没有配置 Tushare token")
        return "已配置（未发请求验证额度）"
    add("Tushare 配置", _tushare)

    def _disk():
        probe = state.settings.data_dir / "tmp" / ".write_test"
        probe.parent.mkdir(parents=True, exist_ok=True)
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        d = shutil.disk_usage(str(state.settings.data_dir))
        return f"可写；剩余 {d.free / 1024**3:.1f} GB"
    add("数据卷", _disk)

    def _db():
        session = state.session_factory()
        try:
            n = session.execute(select(func.count(RequestLog.id))).scalar_one()
        finally:
            session.close()
        return f"正常；请求日志 {int(n or 0)} 条"
    add("数据库", _db)

    def _pipeline():
        st = state.runner.status()
        last = st.get("last") or {}
        if last.get("status") in ("failed", "timeout"):
            raise RuntimeError(f"最近一次 {last.get('status')}：{last.get('error')}")
        return (f"运行中：{st['current'].get('stage')} {st['current'].get('message')}" if st["running"]
                else f"最近一次 {last.get('status') or '还没跑过'} {last.get('ready_date') or ''} {last.get('message') or ''}").strip()
    add("流水线", _pipeline)
    return checks
