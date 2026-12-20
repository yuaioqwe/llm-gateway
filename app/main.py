"""应用装配：FastAPI + 异常处理 + 生命周期。

启动：uvicorn app.main:app --reload
"""

from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .api.routes import router
from .config import get_settings
from .core.errors import GatewayError, error_payload, gateway_error_handler
from .core.rate_limit import ConcurrencyLimiter
from .core.security import mask_text
from .services.gateway import get_service

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("llm_gateway")


_concurrency: ConcurrencyLimiter | None = None


def get_concurrency_limiter() -> ConcurrencyLimiter:
    global _concurrency
    if _concurrency is None:
        limits = get_settings().limits
        _concurrency = ConcurrencyLimiter(limits.max_concurrency, limits.queue_timeout_seconds)
    return _concurrency


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    get_service()  # 初始化 SQLite 账本（建表）
    logger.info(
        "gateway_start aliases=%s providers=%s max_concurrency=%s",
        list(settings.routes),
        list(settings.providers),
        settings.limits.max_concurrency,
    )
    yield
    await get_service().upstream.aclose()
    logger.info("gateway_stop")


app = FastAPI(
    title="LLM Gateway",
    version="1.0.0",
    description="统一模型调用入口与出口：路由 / 重试 / 降级 / 结构化输出 / 用量账本",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    """统一 request_id：客户端传了就沿用，保证一次调用可按 id 串起来。"""
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
    response = await call_next(request)
    response.headers.setdefault("x-request-id", request_id)
    return response


@app.middleware("http")
async def limit_concurrency(request: Request, call_next):
    """在途并发上限：满了直接 429，而不是把请求堆在进程里等到超时。"""
    if not request.url.path.startswith("/v1/"):
        return await call_next(request)
    try:
        async with get_concurrency_limiter():
            return await call_next(request)
    except GatewayError as exc:
        headers = {"Retry-After": str(int(exc.retry_after or 1))} if exc.status_code == 429 else None
        return JSONResponse(error_payload(exc), status_code=exc.status_code, headers=headers)


app.add_exception_handler(GatewayError, gateway_error_handler)  # type: ignore[arg-type]


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    """请求体不合法 → 400（OpenAI 语义），字段定位放在 param。"""
    errors = exc.errors()
    first = errors[0] if errors else {}
    location = [str(part) for part in first.get("loc", []) if part != "body"]
    payload = {
        "error": {
            "message": mask_text(first.get("msg", "请求不合法")),
            "type": "invalid_request_error",
            "param": ".".join(location) or None,
            "code": "invalid_request",
            "details": [
                {"loc": [str(part) for part in error.get("loc", [])], "msg": error.get("msg", "")}
                for error in errors
            ],
        }
    }
    return JSONResponse(payload, status_code=400)


@app.exception_handler(Exception)
async def unhandled_error_handler(_: Request, exc: Exception) -> JSONResponse:
    """兜底：不把堆栈和上游细节暴露给调用方。"""
    logger.exception("unhandled error: %s", exc)
    payload = error_payload(GatewayError("网关内部错误", code="internal_error", status_code=500))
    return JSONResponse(payload, status_code=500)


app.include_router(router)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)

