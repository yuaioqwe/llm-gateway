"""上游客户端：唯一直接发 HTTP 的地方。

职责边界：
* 拼 URL / Headers（含上游密钥）/ 超时
* 把 HTTP 失败翻译成 UpstreamError（可重试与否、Retry-After、错误类别）
* **不做**重试、不做降级、不选模型 —— 那是 services.gateway 的事
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ..config import ProviderConfig
from ..core.errors import UpstreamError
from ..core.security import mask_text

logger = logging.getLogger("llm_gateway.upstream")

CHAT_PATH = "/v1/chat/completions"
RESPONSES_PATH = "/v1/responses"


def path_for(api: str) -> str:
    return CHAT_PATH if api == "chat" else RESPONSES_PATH


class UpstreamClient:
    def __init__(self, client: httpx.AsyncClient | None = None, *, timeout_seconds: float = 60.0) -> None:
        # 默认客户端不设全局超时，每次请求用 _timeout() 传入
        self._client = client or httpx.AsyncClient(timeout=timeout_seconds)

    async def aclose(self) -> None:
        await self._client.aclose()

    def _headers(self, provider: ProviderConfig, request_id: str) -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "X-Request-ID": request_id,
            **provider.extra_headers,
        }
        api_key = provider.api_key.get_secret_value()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _timeout(self, provider: ProviderConfig) -> httpx.Timeout:
        return httpx.Timeout(
            timeout=provider.timeout_seconds,
            connect=provider.connect_timeout_seconds,
        )

    def _url(self, provider: ProviderConfig, path: str) -> str:
        return provider.base_url.rstrip("/") + path

    @staticmethod
    def _retry_after(response: httpx.Response) -> float | None:
        raw = response.headers.get("retry-after")
        if raw is None:
            return None
        try:
            return max(0.0, float(raw))
        except ValueError:
            return None

    def _map_http_error(self, response: httpx.Response, provider: ProviderConfig) -> UpstreamError:
        """HTTP 状态 → 统一错误（决定重试、状态码、Retry-After）。"""
        status = response.status_code
        body_preview = mask_text(response.text[:400], limit=None)
        if status == 429:
            return UpstreamError(
                f"上游限流（{provider.name}）",
                code="upstream_rate_limited",
                status_code=429,
                retryable=True,
                retry_after=self._retry_after(response),
                details={"provider": provider.name, "body": body_preview},
            )
        if status >= 500:
            return UpstreamError(
                f"上游服务异常 {status}（{provider.name}）",
                code="upstream_server_error",
                status_code=502,
                retryable=True,
                details={"provider": provider.name, "body": body_preview},
            )
        code = "upstream_bad_request"
        if status in (401, 403):
            code = "upstream_auth_failed"
        elif status == 404:
            code = "upstream_model_not_found"
        return UpstreamError(
            f"上游拒绝请求 {status}（{provider.name}）",
            code=code,
            status_code=502,
            retryable=False,
            details={"provider": provider.name, "body": body_preview},
        )

    async def request_json(
        self,
        provider: ProviderConfig,
        path: str,
        body: dict[str, Any],
        request_id: str,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """非流式调用，返回上游 JSON；meta 回填供应商请求 ID 与 HTTP 状态。"""
        url = self._url(provider, path)
        try:
            response = await self._client.post(
                url,
                json=body,
                headers=self._headers(provider, request_id),
                timeout=self._timeout(provider),
            )
        except httpx.TimeoutException as exc:
            raise UpstreamError(
                f"上游超时（{provider.name}）",
                code="upstream_timeout",
                status_code=504,
                retryable=True,
                kind="timeout",
                details={"provider": provider.name},
            ) from exc
        except httpx.HTTPError as exc:  # 连接被拒 / DNS 解析失败 / 代理失败
            raise UpstreamError(
                f"上游连接失败（{provider.name}）",
                code="upstream_connection_failed",
                status_code=502,
                retryable=True,
                kind="connect",
                details={"provider": provider.name, "error": type(exc).__name__},
            ) from exc

        if meta is not None:
            meta["http_status"] = response.status_code
            meta["provider_request_id"] = response.headers.get("x-request-id") or response.headers.get(
                "x-ds-request-id"
            )

        if response.status_code >= 400:
            raise self._map_http_error(response, provider)

        try:
            return response.json()
        except json.JSONDecodeError as exc:
            raise UpstreamError(
                f"上游返回非 JSON（{provider.name}）",
                code="upstream_invalid_json",
                status_code=502,
                retryable=False,
                details={"provider": provider.name, "body": mask_text(response.text[:400], limit=None)},
            ) from exc

    async def open_stream(
        self,
        provider: ProviderConfig,
        path: str,
        body: dict[str, Any],
        request_id: str,
        meta: dict[str, Any] | None = None,
    ) -> AsyncIterator[str]:
        """流式调用：原样转发上游 SSE 文本（含 `data: ...\\n\\n` 帧）。"""
        url = self._url(provider, path)
        try:
            async with self._client.stream(
                "POST",
                url,
                json=body,
                headers=self._headers(provider, request_id),
                timeout=self._timeout(provider),
            ) as response:
                if meta is not None:
                    meta["http_status"] = response.status_code
                    meta["provider_request_id"] = response.headers.get(
                        "x-request-id"
                    ) or response.headers.get("x-ds-request-id")
                if response.status_code >= 400:
                    await response.aread()
                    raise self._map_http_error(response, provider)
                async for chunk in response.aiter_text():
                    if chunk:
                        yield chunk
        except httpx.TimeoutException as exc:
            raise UpstreamError(
                f"上游流式超时（{provider.name}）",
                code="upstream_timeout",
                status_code=504,
                retryable=True,
                kind="timeout",
                details={"provider": provider.name},
            ) from exc
        except httpx.HTTPError as exc:
            raise UpstreamError(
                f"上游连接失败（{provider.name}）",
                code="upstream_connection_failed",
                status_code=502,
                retryable=True,
                kind="connect",
                details={"provider": provider.name, "error": type(exc).__name__},
            ) from exc

