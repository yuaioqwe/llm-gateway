"""统一异常与错误响应：OpenAI 兼容的 {"error": {...}} 结构。

设计要点：
* 每个错误都带 ``error_type``（OpenAI 语义）、``code``（稳定机器码）、``param``（哪个字段错）
* ``gateway_error_handler`` 是唯一出口：HTTP  статус + Retry-After 都在这里决定
* 错误信息对外前一律脱敏（见 core.security.mask_text）
"""

from __future__ import annotations

from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse


class GatewayError(Exception):
    """所有对外错误都走这个类型。"""

    def __init__(
        self,
        message: str,
        *,
        error_type: str = "invalid_request_error",
        code: str | None = None,
        param: str | None = None,
        status_code: int = 400,
        details: Any = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.error_type = error_type
        self.code = code
        self.param = param
        self.status_code = status_code
        self.details = details
        self.retry_after = retry_after


class StructuredOutputError(GatewayError):
    """模型返回了，但内容不符合 response_schema。"""

    def __init__(self, message: str, *, details: Any = None) -> None:
        super().__init__(
            message,
            error_type="invalid_response_error",
            code="structured_output_invalid",
            status_code=502,
            details=details,
        )


class UpstreamError(GatewayError):
    """上游调用失败（可重试与不可重试都在这里，用 retryable 区分）。"""

    def __init__(
        self,
        message: str,
        *,
        code: str = "upstream_error",
        status_code: int = 502,
        retryable: bool = False,
        retry_after: float | None = None,
        details: Any = None,
        kind: str = "status",
    ) -> None:
        super().__init__(
            message,
            error_type="upstream_error",
            code=code,
            status_code=status_code,
            details=details,
            retry_after=retry_after,
        )
        self.retryable = retryable
        # connect / timeout / status —— 决定"先重试还是先换模型"
        self.kind = kind


class RateLimitExceeded(GatewayError):
    def __init__(self, message: str = "请求过于频繁，请稍后再试", *, retry_after: float = 1.0) -> None:
        super().__init__(
            message,
            error_type="rate_limit_error",
            code="rate_limit_exceeded",
            status_code=429,
            retry_after=retry_after,
        )


class AuthenticationError(GatewayError):
    def __init__(self, message: str = "缺少或无效的 API Key") -> None:
        super().__init__(
            message,
            error_type="authentication_error",
            code="invalid_api_key",
            status_code=401,
        )


class NotFoundError(GatewayError):
    def __init__(self, message: str, *, param: str = "model") -> None:
        super().__init__(
            message,
            error_type="invalid_request_error",
            code="model_not_found",
            param=param,
            status_code=404,
        )


def error_payload(error: GatewayError) -> dict[str, Any]:
    """OpenAI 兼容错误体。"""
    from .security import mask_text

    payload: dict[str, Any] = {
        "error": {
            "message": mask_text(error.message, limit=None),
            "type": error.error_type,
            "param": error.param,
            "code": error.code,
        }
    }
    if error.details is not None:
        payload["error"]["details"] = error.details
    return payload


async def gateway_error_handler(_: Request, error: GatewayError) -> JSONResponse:
    headers = None
    if error.status_code == 429:
        # 默认 1 秒；上游给了 Retry-After 就按上游的来
        headers = {"Retry-After": str(int(error.retry_after or 1))}
    return JSONResponse(error_payload(error), status_code=error.status_code, headers=headers)
