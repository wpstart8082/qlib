"""/v1 评分接口：状态、模型、同步评分、异步任务、某日打分表。

评分本身不到 1 秒，所以 /v1/score 是同步的；/v1/score/async + /v1/tasks/{id} 保留下来是为了和 Kronos 的调用方式对齐。
两个接口走同一个 execute()，结果形状完全一样。

日期语义：expected_date 是"今天应该有分数的那一天"（交易日且已过 data_expected_time 就是今天，否则是上一个交易日），
ready_date 是最新快照日。请求没指定日期时用 ready_date；它落后于 expected_date 就是 stale，
由 on_stale 决定报 409、等流水线、还是返回旧一天并在响应里标记。

所有错误响应都是 ``{"detail": {"code": ..., "message": ..., ...附加字段}}``。
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from .auth import BJT, KeyInfo, require_api_key
from .model_manager import bundle_summary
from .scoring import ScoreError, expected_date, pool_rows, resolve_instruments, score
from .snapshots import normalize_date

log = logging.getLogger("pool5d_service.api.score")
router = APIRouter(prefix="/v1", tags=["scoring"])

TASK_CACHE = 500                 # 内存里保留多少个任务结果（数据库里还有一份）
WAIT_POLL_SECONDS = 2.0
MONGO_CACHE_SECONDS = 60.0
DETAIL_OUT = ("close", "pct_chg", "ret5", "ret3", "amt20_yi", "circ_mv_yi")


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")      # 字段名写错直接 422，不静默忽略

    instruments: list[str] | None = Field(
        None, description="要评分的股票代码，接受 600519.SH / SH600519 / 600519 三种写法。省略 = 当日股票池全体")
    date: str | None = Field(None, description="打分日 YYYY-MM-DD。省略 = 最新可用的一天")
    topk: int | None = Field(None, ge=1, le=50, description="建议持仓只数。省略 = 后台配置的 default_topk，再省略 = 模型包里的")
    with_detail: bool = Field(True, description="是否带明细（收盘价、涨跌幅、20 日成交额、流通市值等）")
    with_domain_pct: bool = Field(True, description="是否带 domain_pct（在当日训练域内的分位，辅助字段，未经回测验证）")
    on_stale: Literal["error", "fallback", "wait"] = Field(
        "error", description="最新快照落后于期望就绪日时怎么办：error=返回 409；fallback=用旧一天并标记 stale；wait=等流水线")
    wait_seconds: float = Field(30.0, ge=0, le=3600, description="on_stale=wait 时最多等多少秒（受后台 wait_seconds_max 限制）")


class ApiError(Exception):
    """可预期的失败：带 HTTP 状态码和稳定的错误码。"""

    def __init__(self, status_code: int, code: str, message: str, **extra: Any):
        super().__init__(message)
        self.status_code = status_code
        self.detail: dict[str, Any] = {"code": code, "message": message, **extra}

    def to_http(self) -> HTTPException:
        return HTTPException(status_code=self.status_code, detail=self.detail)


def _now() -> str:
    return datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S")


def _dt(s: str) -> datetime:
    """北京时间字符串 -> 带 tz 的 datetime（数据库列是 DateTime(timezone=True)，只收 datetime 对象）。"""
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S").replace(tzinfo=BJT)


def _f(v: Any) -> float | None:
    """NaN / None -> null，其余转成 Python float。"""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


# ---------------------------------------------------------------------- 任务
class TaskStore:
    """异步任务：结果先放内存供轮询，同时经 DbWriter 落库留档（落库有 1 秒左右的延迟，不能当读路径）。"""

    def __init__(self, writer, session_factory, max_workers: int = 2):
        self._writer = writer
        self._session_factory = session_factory
        self._lock = threading.Lock()
        self._tasks: OrderedDict[str, dict] = OrderedDict()
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="score-task")

    def submit(self, state, req: ScoreRequest, key: KeyInfo, request: Request | None) -> dict:
        task_id = uuid.uuid4().hex
        task = {"task_id": task_id, "status": "queued", "api_key_id": key.id, "model": None, "params": req.model_dump(),
                "result": None, "error": None, "created_at": _now(), "started_at": None, "finished_at": None,
                "queue_ms": 0, "score_ms": 0}
        with self._lock:
            self._tasks[task_id] = task
            while len(self._tasks) > TASK_CACHE:
                self._tasks.popitem(last=False)
        self._writer.upsert_task(task_id, status="queued", api_key_id=key.id, params=task["params"], created_at=_dt(task["created_at"]))
        self._pool.submit(self._run, task_id, state, req, key, time.perf_counter(), request)
        return task

    def _run(self, task_id: str, state, req: ScoreRequest, key: KeyInfo, t_submit: float, request: Request | None) -> None:
        t0 = time.perf_counter()
        self._update(task_id, status="running", started_at=_now(), queue_ms=int((t0 - t_submit) * 1000))
        try:
            body = execute(state, req, key)
        except ApiError as e:
            self._update(task_id, status="failed", error={"status_code": e.status_code, **e.detail}, finished_at=_now())
            _log(state, request, key, "/v1/score/async", e.status_code, req, None, t_submit, error=e.detail["message"], task_id=task_id)
            return
        except Exception as e:  # noqa: BLE001
            log.exception("异步评分失败 task_id=%s", task_id)
            self._update(task_id, status="failed", error={"status_code": 500, "code": "internal_error", "message": f"{type(e).__name__}: {e}"},
                         finished_at=_now())
            _log(state, request, key, "/v1/score/async", 500, req, None, t_submit, error=str(e), task_id=task_id)
            return
        self._update(task_id, status="succeeded", model=body["model"]["version"], result=body,
                     score_ms=int(body["timings"]["score_ms"]), finished_at=_now())
        _log(state, request, key, "/v1/score/async", 200, req, body, t_submit, task_id=task_id)

    def _update(self, task_id: str, **fields: Any) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return
            task.update(fields)
        payload = dict(fields)
        for k in ("created_at", "started_at", "finished_at"):
            if isinstance(payload.get(k), str):
                payload[k] = _dt(payload[k])
        if "error" in payload:
            payload["error"] = json.dumps(payload["error"], ensure_ascii=False, default=str)[:2000]
        if "result" in payload:
            payload["result"] = json.dumps(payload["result"], ensure_ascii=False, default=str)
        self._writer.upsert_task(task_id, **payload)

    def get(self, task_id: str, key_id: int) -> dict | None:
        """给调用方看的任务状态；不是这个密钥的任务返回 None。"""
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or task["api_key_id"] != key_id:
                return None
            out = dict(task)
        out.pop("api_key_id", None)
        out.pop("params", None)
        return out

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


# ---------------------------------------------------------------------- 主流程
def _resolve_day(state, req: ScoreRequest) -> tuple[str, bool, str | None]:
    """决定用哪一天打分。返回 (日期, 是否 stale, expected_date)。"""
    store, cfg = state.store, state.cfg
    wait = min(float(req.wait_seconds), float(cfg.get_int("wait_seconds_max"))) if req.on_stale == "wait" else 0.0
    deadline = time.monotonic() + wait
    while True:
        store.refresh(force=True)
        latest = store.latest()
        exp = expected_date(store.trading_days(), datetime.now(BJT), str(cfg.get("data_expected_time")))
        if req.date is not None:
            day = req.date
            if store.has(day):
                return day, bool(exp and day < exp), exp
            # 指定的正是今天在等的那一天：等流水线把它写出来；否则就是这一天真的没有
            if wait and exp and day == exp and time.monotonic() < deadline:
                time.sleep(WAIT_POLL_SECONDS)
                continue
            raise ApiError(404, "snapshot_missing", f"{day} 没有特征快照（不是交易日，或数据还没更新到这一天）",
                           date=day, ready_date=latest, expected_date=exp)
        if latest is None:
            raise ApiError(503, "data_not_ready", "数据还没有初始化完成，没有任何交易日的快照", expected_date=exp)
        if not exp or latest >= exp:
            return latest, False, exp
        if req.on_stale == "fallback":
            return latest, True, exp
        if req.on_stale == "wait" and time.monotonic() < deadline:
            time.sleep(WAIT_POLL_SECONDS)
            continue
        pipe: dict[str, Any] = {}
        if getattr(state, "runner", None):
            st_ = state.runner.status()
            pipe = st_.get("current") or st_.get("last") or {}      # 正在跑的那一次优先：调用方据此决定要不要 wait
        waited = f"等待 {max(1, round(wait))} 秒后数据仍未更新" if wait else "当天的数据还没更新"
        if pipe and state.runner.is_running():
            detail = " ".join(x for x in (pipe.get("stage"), pipe.get("message")) if x)
            waited += f"；流水线正在运行（{detail}）" if detail else "；流水线正在运行"
        failed = pipe.get("status") in ("failed", "not_ready", "timeout", "busy")
        raise ApiError(409, "stale", f"最新快照是 {latest}，期望 {exp}：{waited}", ready_date=latest, expected_date=exp,
                       pipeline={"status": pipe.get("status"), "trigger": pipe.get("trigger"), "stage": pipe.get("stage"),
                                 "message": (pipe.get("error") or pipe.get("message")) if failed else pipe.get("message")})


def _preflight(state, req: ScoreRequest) -> None:
    """不读快照就能发现的错误：模型没加载、日期格式不对、清单超限或代码不合法。"""
    if state.models.active() is None:
        raise ApiError(503, "model_not_loaded", "模型尚未加载完成或加载失败，请稍后重试",
                       model_error=(state.models.status() or {}).get("error"))
    try:
        normalize_date(req.date) if req.date is not None else None
        resolve_instruments(req.instruments, state.cfg.get_int("max_instruments"))
    except (ValueError, ScoreError) as e:
        raise ApiError(422, getattr(e, "code", "bad_date"), str(e)) from e


def execute(state, req: ScoreRequest, key: KeyInfo | None = None) -> dict[str, Any]:
    """评分主流程（同步、异步共用）。可预期的失败抛 ApiError。"""
    t0 = time.perf_counter()
    _preflight(state, req)
    bundle = state.models.active()
    typed = req.model_copy(update={"date": normalize_date(req.date)}) if req.date is not None else req
    day, stale, exp = _resolve_day(state, typed)
    insts = resolve_instruments(req.instruments, state.cfg.get_int("max_instruments"))
    topk = req.topk or state.cfg.get_int("default_topk") or int(bundle["topk"])
    snap, meta = state.store.load(day)
    try:
        res = score(bundle, snap, meta, insts, topk, day, pool_rows(state.settings.pool_dir, day), req.with_domain_pct)
    except ScoreError as e:
        raise ApiError(422, e.code, e.message) from e
    return {
        "date": day, "stale": stale, "expected_date": exp, "ready_date": state.store.latest(),
        "model": {**bundle_summary(bundle, True), "loaded_at": bundle.get("_loaded_at")},
        "request": {"date": typed.date, "instruments": len(insts) if insts is not None else "pool",
                    "n_instruments": len(insts) if insts is not None else res.pool_size, "topk": topk},
        "context": {"universe": bundle["experiment"].get("universe"), "u2_size": res.u2_size, "pool_size": res.pool_size,
                    "n_ranked": res.n_context},
        "scores": _rows(res, state.store.names(), req.with_detail, req.with_domain_pct),
        "skipped": res.skipped,
        "timings": {"score_ms": round(res.score_ms, 1), "total_ms": round((time.perf_counter() - t0) * 1000, 1)},
    }


def _rows(res, names: dict[str, str], with_detail: bool, with_domain_pct: bool) -> list[dict[str, Any]]:
    rows = []
    for r in res.out.itertuples(index=False):
        item: dict[str, Any] = {"rank": int(r.rank), "ts_code": r.ts_code, "inst": r.inst, "name": names.get(r.inst, ""),
                                "score": _f(r.score), "pool_pct": _f(r.pool_pct), "suggest_hold": bool(r.suggest_hold),
                                "in_pool": bool(r.in_pool), "in_u2": bool(r.in_u2)}
        if with_domain_pct:
            item["domain_pct"] = _f(res.domain_pct.get(r.inst))
        if with_detail:
            item["detail"] = {c: _f(getattr(r, c, None)) for c in DETAIL_OUT}
        rows.append(item)
    return rows


def _sheet(state, day: str, limit: int, with_detail: bool, topk: int | None) -> dict[str, Any]:
    """某日默认打分表（股票池全体）。按 (日期, 模型版本) 缓存排名表，改 limit / topk 只是重新裁剪。"""
    bundle = state.models.active()
    cached = state.store.default_sheet(day, bundle["version"])
    if cached is None:
        body = execute(state, ScoreRequest(date=day, on_stale="fallback"))
        rows, ctx = body["scores"], {k: body[k] for k in ("skipped", "context", "expected_date", "ready_date")}
        state.store.put_default_sheet(day, bundle["version"], rows, ctx)
    else:
        rows, ctx = cached
    topk = topk or state.cfg.get_int("default_topk") or int(bundle["topk"])
    rows = [{**{k: v for k, v in r.items() if with_detail or k != "detail"}, "suggest_hold": r["rank"] <= topk} for r in rows]
    return {"date": day, "model": bundle_summary(bundle, True), "context": ctx["context"], "skipped": ctx["skipped"],
            "expected_date": ctx["expected_date"], "ready_date": ctx["ready_date"],
            "request": {"instruments": "pool", "topk": topk, "limit": limit}, "total": len(rows), "scores": rows[:limit],
            "cached": cached is not None}


# ---------------------------------------------------------------------- 记账
def _client_ip(request: Request | None) -> str:
    if request is None:
        return "unknown"
    fwd = request.headers.get("x-forwarded-for")
    return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "unknown")


def _log(state, request: Request | None, key: KeyInfo, endpoint: str, status_code: int, req, body, t0: float,
         error: str | None = None, task_id: str | None = None) -> None:
    """写请求日志。body 是评分结果、某日打分表或 None（失败时）；这里出任何错都不能影响响应。"""
    try:
        info: dict[str, Any] = dict(body or {})
        req_info = info.get("request") or {}
        n_instruments = req_info.get("n_instruments")
        if n_instruments is None:
            n_instruments = info.get("total")                           # 某日打分表：打分表的总行数
        if n_instruments is None and req is not None and getattr(req, "instruments", None):
            n_instruments = len(req.instruments)
        timings = info.get("timings") or {}
        state.db_writer.log_request(
            api_key_id=key.id, api_key_name=key.name, endpoint=endpoint, method=request.method if request is not None else "POST",
            status_code=status_code, latency_ms=int((time.perf_counter() - t0) * 1000),
            score_ms=int(timings["score_ms"]) if timings.get("score_ms") is not None else 0,
            model=(info.get("model") or {}).get("version"),
            date=info.get("date") or (req.date if req is not None else None),
            n_instruments=n_instruments,
            n_scored=info["total"] if "total" in info else (len(info["scores"]) if "scores" in info else None),
            task_id=task_id, client_ip=_client_ip(request),
            error=(error or "")[:500] or None,
        )
    except Exception:  # noqa: BLE001
        log.exception("写请求日志失败")


def _account(state, request: Request | None, key: KeyInfo, endpoint: str, status_code: int, req, body, t0: float,
             error: str | None = None, task_id: str | None = None) -> None:
    """记账：配额、密钥最近使用时间、请求日志。通过了鉴权的请求无论成败都记。"""
    state.daily_quota.record(key.id)
    state.db_writer.touch_key(key.id)
    _log(state, request, key, endpoint, status_code, req, body, t0, error=error, task_id=task_id)


def _handle(state, request: Request, key: KeyInfo, endpoint: str, body: ScoreRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        out = execute(state, body, key)
    except ApiError as e:
        _account(state, request, key, endpoint, e.status_code, body, None, t0, error=e.detail["message"])
        raise e.to_http() from e
    except Exception as e:  # noqa: BLE001
        log.exception("评分失败")
        _account(state, request, key, endpoint, 500, body, None, t0, error=f"{type(e).__name__}: {e}")
        raise
    _account(state, request, key, endpoint, 200, body, out, t0)
    return out


def _status_payload(state) -> dict[str, Any]:
    now = datetime.now(BJT)
    store = state.store
    store.refresh(force=True)
    ready = store.latest()
    exp = expected_date(store.trading_days(), now, str(state.cfg.get("data_expected_time")))
    dates = store.dates()
    model = state.models.status()
    cal = store.calendar_info()
    has_pipe = getattr(state, "runner", None) is not None
    enabled = bool(getattr(state, "pipeline_enabled", False)) and has_pipe
    sched = state.scheduler.status() if has_pipe else {}
    pipe = state.runner.status() if has_pipe else {}
    last = pipe.get("last") or {}
    return {
        "server_time": now.strftime("%Y-%m-%d %H:%M:%S"), "ready_date": ready, "expected_date": exp,
        "stale": bool(exp and (ready is None or ready < exp)),
        "model": model.get("active") or {"loaded": False, "error": model.get("error")},
        "pipeline": {"enabled": enabled, "running": bool(pipe.get("running")), "current": pipe.get("current"),
                     "last": {k: last.get(k) for k in ("status", "trigger", "ready_date", "target_date", "error", "message",
                                                       "finished_at", "duration_s")} if last else None,
                     "cron": sched.get("cron"), "next_run": sched.get("next_run"), "next_retry": sched.get("next_retry")},
        "snapshots": {"first": dates[0] if dates else None, "last": dates[-1] if dates else None, "count": len(dates)},
        "calendar": {"first": cal["calendar"][0] if cal["calendar"] else None, "last": cal["calendar"][-1] if cal["calendar"] else None,
                     "n_days": len(cal["calendar"]), "forward_last": cal["forward"][-1] if cal["forward"] else None,
                     "source": cal["source"]},
        "mongo": mongo_status(state.settings),
        "tushare": {"configured": bool(state.settings.resolve_tushare_token())},
        "limits": {"max_instruments": state.cfg.get_int("max_instruments"), "default_topk": state.cfg.get_int("default_topk"),
                   "wait_seconds_max": state.cfg.get_int("wait_seconds_max")},
    }


_MONGO_CACHE: dict[str, Any] = {"uri": "", "at": 0.0, "result": None}


def mongo_status(settings) -> dict[str, Any]:
    """Mongo 连通性，60 秒内不重复探测。失败信息经过 scrub，不带凭据。"""
    uri = settings.resolve_mongo_uri()
    if _MONGO_CACHE["result"] is not None and _MONGO_CACHE["uri"] == uri and time.monotonic() - _MONGO_CACHE["at"] < MONGO_CACHE_SECONDS:
        return dict(_MONGO_CACHE["result"])
    if not uri:
        result = {"ok": False, "detail": "未配置 Mongo（POOL5D_MONGO_*）"}
    else:
        try:
            from ..pipeline.mongo_source import MongoReader

            reader = MongoReader(uri, settings.mongo_database, timeout_ms=min(settings.mongo_timeout_ms, 5000))
            try:
                ok, detail = reader.check()
            finally:
                reader.close()
            result = {"ok": ok, "detail": detail}
        except Exception as e:  # noqa: BLE001
            result = {"ok": False, "detail": f"{type(e).__name__}: {e}"}
    result["checked_at"] = datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S")
    _MONGO_CACHE.update(uri=uri, at=time.monotonic(), result=result)
    return dict(result)


# ---------------------------------------------------------------------- 接口
@router.get("/status")
def get_status(request: Request, _: KeyInfo = Depends(require_api_key)) -> dict[str, Any]:
    return _status_payload(request.app.state)


@router.get("/model")
def get_model(request: Request, _: KeyInfo = Depends(require_api_key)) -> dict[str, Any]:
    state = request.app.state
    st = state.models.status()
    return {"active": st["active"], "current": st["current"], "pin": st["pin"], "follow_current": st["follow_current"],
            "error": st["error"], "versions": state.models.versions()}


@router.post("/score")
def score_sync(body: ScoreRequest, request: Request, response: Response, key: KeyInfo = Depends(require_api_key)) -> dict[str, Any]:
    out = _handle(request.app.state, request, key, "/v1/score", body)
    response.headers["X-Data-Date"] = out["date"]
    response.headers["X-Stale"] = "true" if out["stale"] else "false"
    if out["expected_date"]:
        response.headers["X-Expected-Date"] = out["expected_date"]
    return out


@router.post("/score/async", status_code=202)
def score_async(body: ScoreRequest, request: Request, key: KeyInfo = Depends(require_api_key)) -> dict[str, Any]:
    state = request.app.state
    t0 = time.perf_counter()
    try:
        _preflight(state, body)          # 明显的错误立即返回，不进任务队列
    except ApiError as e:
        _account(state, request, key, "/v1/score/async", e.status_code, body, None, t0, error=e.detail["message"])
        raise e.to_http() from e
    task = state.tasks.submit(state, body, key, request)
    state.daily_quota.record(key.id)       # 异步任务提交时记配额；请求日志等任务结束时由工作线程写
    state.db_writer.touch_key(key.id)
    return {"task_id": task["task_id"], "status": "queued", "status_url": f"/v1/tasks/{task['task_id']}"}


@router.get("/tasks/{task_id}")
def get_task(task_id: str, request: Request, key: KeyInfo = Depends(require_api_key)) -> dict[str, Any]:
    task = request.app.state.tasks.get(task_id, key.id)
    if task is None:
        raise HTTPException(status_code=404, detail={"code": "task_not_found", "message": "任务不存在"})
    return task


@router.get("/scores/{date}")
def get_scores(date: str, request: Request, limit: int = 50, with_detail: bool = True, topk: int | None = None,
               key: KeyInfo = Depends(require_api_key)) -> dict[str, Any]:
    state = request.app.state
    t0 = time.perf_counter()
    try:
        day = normalize_date(date)
    except ValueError as e:
        raise ApiError(422, "bad_date", str(e)).to_http() from e
    state.store.refresh(force=True)
    if not state.store.has(day):
        err = ApiError(404, "snapshot_missing", f"{day} 没有特征快照", date=day, ready_date=state.store.latest())
        _account(state, request, key, "/v1/scores/{date}", 404, None, None, t0, error=err.detail["message"])
        raise err.to_http() from err
    try:
        body = _sheet(state, day, max(1, min(int(limit), 5000)), with_detail, topk)
    except ApiError as e:
        _account(state, request, key, "/v1/scores/{date}", e.status_code, None, None, t0, error=e.detail["message"])
        raise e.to_http() from e
    _account(state, request, key, "/v1/scores/{date}", 200, None, body, t0)
    return body
