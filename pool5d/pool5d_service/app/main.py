"""FastAPI 应用工厂与生命周期。

这个进程不导入 qlib：取数、建数据集、算特征都在子进程里（pool5d_service.pipeline），
这里只负责加载模型包、读特征快照、打分、调度和后台。
"""
from __future__ import annotations

import asyncio
import logging
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from .. import __version__
from .admin_api import router as admin_router
from .auth import AdminAuth, DailyQuota, KeyCache, RateLimiter
from .db import init_db, make_engine, make_session_factory
from .db_writer import DbWriter
from .logging_setup import setup_logging
from .model_manager import ModelManager
from .pipeline_runner import PipelineRunner
from .runtime_config import RuntimeConfig
from .scheduler import Scheduler
from .score_api import TaskStore, router as score_router
from .settings import PROJECT_ROOT, REPO_ROOT, Settings, StartupConfigError, get_settings
from .snapshots import SnapshotStore

logger = logging.getLogger("pool5d_service.main")
MAINTAIN_SECONDS = 5.0
SHUTDOWN_GRACE_SECONDS = 100


def _ensure_import_path() -> None:
    """把 pool5d/ 和仓库根目录放进 sys.path：pool5d、pool5d_service 可导入，qlib 用仓库源码。"""
    for p in (str(PROJECT_ROOT), str(REPO_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)


_ensure_import_path()


def _bootstrap(state: Any) -> None:
    """启动时做一次：应用后台保存的模型固定版本、加载模型、读快照目录。失败不阻止启动，/readyz 会是 503。"""
    pin = str(state.cfg.get("model_pin") or "")
    if pin:
        try:
            state.models.set_pin(pin)
        except ValueError as e:
            logger.error("保存的模型固定版本 %s 不可用，改为跟随 CURRENT：%s", pin, e)
    state.models.check(force=True)
    if state.models.active() is None:
        logger.error("启动时没有加载到模型：%s", (state.models.status() or {}).get("error"))
    state.store.refresh(force=True)
    logger.info("当前模型：%s；最新快照：%s", (state.models.active() or {}).get("version"), state.store.latest())


def _maintain(state: Any, stop: threading.Event) -> None:
    """后台巡检线程：跟随 CURRENT 换模型包（ModelManager 内部按 poll_seconds 节流）、同步保留期配置。"""
    while not stop.is_set():
        try:
            state.models.check()
            state.db_writer.set_retention(state.cfg.get_int("request_log_days"), state.cfg.get_int("task_hours"))
        except Exception:  # noqa: BLE001
            logger.exception("后台巡检失败")
        stop.wait(MAINTAIN_SECONDS)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    settings.ensure_dirs()
    setup_logging(settings.log_dir, settings.log_level)
    for w in settings.warnings():
        logger.warning("%s", w)
    # 缺了数据源就起不来：与其容器里反复重试、接口一直 503，不如启动时就报清楚缺什么
    problems = settings.required_problems()
    if problems:
        raise StartupConfigError("配置不完整，无法启动：\n  - " + "\n  - ".join(problems)
                                 + "\n参考 pool5d/pool5d_service/.env.example；只做评分不跑流水线可设 POOL5D_PIPELINE_ENABLED=false")

    engine = make_engine(settings.db_path)
    init_db(engine)
    session_factory = make_session_factory(engine)

    cfg = RuntimeConfig(session_factory)
    cfg.load()
    writer = DbWriter(session_factory, retention={"request_log_days": cfg.get_int("request_log_days"),
                                                  "task_hours": cfg.get_int("task_hours")})
    models = ModelManager(settings.models_dir)
    store = SnapshotStore(settings.snapshots_dir, settings.state_dir)
    admin_auth = AdminAuth(settings.admin_username, settings.admin_password, settings.jwt_secret, settings.jwt_expire_hours)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        state = app.state
        state.key_cache = KeyCache(session_factory)
        state.key_cache.reload()
        state.rate_limiter = RateLimiter()
        state.daily_quota = DailyQuota(session_factory)
        writer.start()
        await asyncio.get_running_loop().run_in_executor(None, _bootstrap, state)

        stop = threading.Event()
        maintainer = threading.Thread(target=_maintain, args=(state, stop), name="maintain", daemon=True)
        maintainer.start()
        if state.pipeline_enabled:
            state.scheduler.start()
        logger.info("pool5d 评分服务 v%s 已启动（模型 %s，快照 %s，流水线%s）", __version__,
                    (models.active() or {}).get("version") or "未加载", store.latest() or "无",
                    "已启用" if state.pipeline_enabled else "未启用")
        try:
            yield
        finally:
            logger.info("正在停止：调度器不再触发新的流水线，等待正在跑的那一次结束……")
            state.scheduler.stop()
            state.runner.shutdown(SHUTDOWN_GRACE_SECONDS)
            stop.set()
            state.tasks.shutdown()
            writer.stop()
            engine.dispose()
            logger.info("已停止")

    # Swagger 资源放在 static/vendor（国内网络访问不了 jsdelivr 时页面会空白）；没有就用 FastAPI 默认的 CDN
    static_dir = Path(__file__).resolve().parent.parent / "static"
    vendor_dir = static_dir / "vendor"
    local_docs = (vendor_dir / "swagger-ui-bundle.js").is_file() and (vendor_dir / "swagger-ui.css").is_file()

    app = FastAPI(
        title="pool5d 评分服务",
        version=__version__,
        description="pool5d 模型评分 REST API：传入一批 A 股代码，返回它们在未来 5 日的相对强弱排名"
                    "（分数是本批内的相对秩分位，不跨批次可比）。鉴权用请求头 X-API-Key。",
        lifespan=lifespan,
        docs_url=None if local_docs else "/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    state = app.state
    state.settings = settings
    state.session_factory = session_factory
    state.cfg = cfg
    state.db_writer = writer
    state.models = models
    state.store = store
    state.admin_auth = admin_auth
    state.runner = PipelineRunner(settings, cfg, session_factory, on_finished=lambda rec: store.refresh(force=True))
    state.runner.load_history()
    state.scheduler = Scheduler(state.runner, cfg, store)
    state.tasks = TaskStore(writer, session_factory)
    state.pipeline_enabled = bool(settings.pipeline_enabled)
    state.started_at = time.time()

    origins = settings.cors_origin_list
    if origins:
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])

    @app.middleware("http")
    async def body_size_and_rejection_log(request: Request, call_next):
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > settings.max_request_body_mb * 1024 * 1024:
            return JSONResponse(status_code=413, content={"detail": {"code": "too_large", "message": f"请求体超过上限 {settings.max_request_body_mb}MB"}})
        response = await call_next(request)
        if request.url.path.startswith("/v1/") and response.status_code in (401, 403, 429):
            fwd = request.headers.get("x-forwarded-for", "")
            writer.log_request(
                endpoint=str(request.url.path), method=request.method, status_code=response.status_code, latency_ms=0,
                client_ip=fwd.split(",")[0].strip() or (request.client.host if request.client else "unknown"),
                error="auth/rate-limit rejected",
            )
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_handler(_: Request, exc: RequestValidationError):
        return JSONResponse(status_code=422, content={
            "detail": {"code": "invalid_request", "message": "请求参数不合法", "errors": jsonable_encoder(exc.errors()[:10])}})

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(_: Request, exc: StarletteHTTPException):
        # 框架自己抛的 404 / 405 的 detail 是一个字符串；统一成与业务错误相同的形状，调用方只需要一种解析方式
        detail = exc.detail if isinstance(exc.detail, dict) else {
            "code": {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error"), "message": str(exc.detail)}
        return JSONResponse(status_code=exc.status_code, content={"detail": detail}, headers=exc.headers)

    app.include_router(score_router)
    app.include_router(admin_router)

    @app.get("/healthz", tags=["health"], summary="存活探针")
    async def healthz() -> dict[str, Any]:
        return {"status": "ok", "version": __version__, "uptime_s": int(time.time() - state.started_at)}

    @app.get("/readyz", tags=["health"], summary="就绪探针（模型已加载且有特征快照）")
    async def readyz() -> JSONResponse:
        store.refresh(force=True)         # 调用不频繁（健康检查 30 秒一次），每次都重新列目录，保证不报过期状态
        model = models.active()
        ready_date = store.latest()
        ready = model is not None and ready_date is not None
        body: dict[str, Any] = {"ready": ready, "model": (model or {}).get("version"), "ready_date": ready_date}
        if not ready:
            reasons = []
            if model is None:
                reasons.append("模型未加载：" + str((models.status() or {}).get("error") or "模型目录里没有 CURRENT"))
            if ready_date is None:
                reasons.append("没有任何交易日的特征快照（数据卷还在初始化，或流水线失败）")
            body["reasons"] = reasons
            body["pipeline"] = state.runner.status().get("current")
        return JSONResponse(status_code=200 if ready else 503, content=body)

    if (static_dir / "admin").is_dir():
        app.mount("/admin", StaticFiles(directory=str(static_dir / "admin"), html=True), name="admin")
    if local_docs:
        app.mount("/static/vendor", StaticFiles(directory=str(vendor_dir)), name="vendor")

        @app.get("/api/docs", include_in_schema=False)
        async def swagger_ui():
            return get_swagger_ui_html(openapi_url=app.openapi_url, title=f"{app.title} - Swagger UI",
                                       swagger_js_url="/static/vendor/swagger-ui-bundle.js",
                                       swagger_css_url="/static/vendor/swagger-ui.css")

    return app


def __getattr__(name: str) -> Any:
    # ``uvicorn pool5d_service.app.main:app`` 第一次取 app 时才创建（import 本身没有副作用）
    if name == "app":
        app = create_app()
        globals()["app"] = app
        return app
    raise AttributeError(name)
