"""HTTP 入口：协议适配 + 鉴权 + 限流 + 幂等 + 运维接口。

OpenAI Compatible 只在这一层终止；内部一律使用领域模型。
"""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ..config import get_settings
from ..core.errors import GatewayError
from ..core.rate_limit import RateLimitGuard, TokenBucketLimiter
from ..core.security import ApiKeyGuard
from ..schemas import ChatCompletionRequest, ResponsesRequest
from ..services.gateway import get_service
from ..services.sse_replay import SseFramer, attach_event_id, last_seq_from_event_id

router = APIRouter()

_settings = get_settings()
_guard = ApiKeyGuard(
    [key.get_secret_value() for key in _settings.security.api_keys],
    require=_settings.security.require_auth,
)
_limiter = RateLimitGuard(
    TokenBucketLimiter(
        requests_per_minute=_settings.rate_limit.requests_per_minute,
        burst=_settings.rate_limit.burst,
        enabled=_settings.rate_limit.enabled,
        state_path=f"{_settings.data_dir}/gateway.db",
    )
)


def _ids(request: Request) -> dict[str, str | None]:
    """一次调用的关联 ID：request / run / step（PDF §十）。"""
    return {
        "request_id": request.headers.get("x-request-id") or uuid.uuid4().hex[:16],
        "run_id": request.headers.get("x-run-id"),
        "step_id": request.headers.get("x-step-id"),
    }


def _gateway_headers(result: dict[str, Any], request_id: str) -> dict[str, str]:
    meta = result.get("gateway") or {}
    headers = {"x-request-id": request_id, "x-gateway-model": str(meta.get("resolved_model") or "")}
    if meta.get("ttft_ms") is not None:
        headers["x-gateway-ttft-ms"] = str(meta["ttft_ms"])
    if meta.get("cost_usd") is not None:
        headers["x-gateway-cost-usd"] = f"{meta['cost_usd']:.8f}"
    if meta.get("provider"):
        headers["x-gateway-provider"] = str(meta["provider"])
    return headers




async def _claim_idempotency(service, key: str, ttl: float):
    """返回 (状态, 缓存响应, owner)；in_progress 时短暂等待，避免并发重复调用上游。"""
    owner = uuid.uuid4().hex
    deadline = time.monotonic() + 10.0
    while True:
        state, cached = service.store.idempotency_claim(key, owner, ttl)
        if state == "cached":
            return "cached", cached, owner
        if state == "acquired":
            return "acquired", None, owner
        if time.monotonic() > deadline:
            raise GatewayError("相同 Idempotency-Key 的请求仍在处理中", error_type="invalid_request_error", code="idempotency_in_progress", status_code=409)
        await asyncio.sleep(0.05)


def _cached_stream_response(cached: dict[str, Any], request_id: str) -> StreamingResponse:
    async def gen():
        for event in cached.get("events") or []:
            yield attach_event_id(event["frame"], event["event_id"])

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "x-request-id": request_id,
            "x-stream-id": str(cached.get("stream_id") or ""),
            "x-idempotent-replay": "1",
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


def _stream_with_replay(service, payload, api: str, ids: dict[str, Any], fingerprint: str | None, stream_id: str, *, idempotency_key: str | None = None) -> StreamingResponse:
    store = service.store
    store.stream_start(stream_id, ids["request_id"])

    async def gen():
        framer = SseFramer()
        seq = 0
        status = "completed"
        cached_events: list[dict[str, str]] = []
        try:
            async for chunk in service.stream(
                payload,
                api,
                ids["request_id"],
                run_id=ids["run_id"],
                step_id=ids["step_id"],
                client_fingerprint=fingerprint,
            ):
                for frame in framer.feed(chunk):
                    seq += 1
                    event_id = f"{stream_id}:{seq}"
                    store.stream_append(stream_id, seq, event_id, frame)
                    cached_events.append({"event_id": event_id, "frame": frame})
                    yield attach_event_id(frame, event_id)
            for frame in framer.flush():
                seq += 1
                event_id = f"{stream_id}:{seq}"
                store.stream_append(stream_id, seq, event_id, frame)
                cached_events.append({"event_id": event_id, "frame": frame})
                yield attach_event_id(frame, event_id)
        except BaseException:
            status = "interrupted"
            raise
        finally:
            store.stream_finish(stream_id, status)
            if idempotency_key:
                if status == "completed":
                    store.idempotency_put(idempotency_key, {"stream": True, "stream_id": stream_id, "events": cached_events})
                else:
                    store.idempotency_release(idempotency_key)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "x-request-id": ids["request_id"],
            "x-stream-id": stream_id,
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )

async def _run(payload, request: Request, api: str, *, identity: str = "anonymous"):
    service = get_service()
    ids = _ids(request)
    fingerprint = identity if identity.startswith("key:") else None
    key = request.headers.get("idempotency-key")
    ttl = service.config.limits.idempotency_ttl_seconds

    if payload.stream:
        if key:
            state, cached, _owner = await _claim_idempotency(service, key, ttl)
            if state == "cached" and cached is not None:
                return _cached_stream_response(cached, ids["request_id"])
        try:
            service.check_budget()
        except GatewayError:
            if key:
                service.store.idempotency_release(key)
            raise
        stream_id = request.headers.get("x-stream-id") or uuid.uuid4().hex[:16]
        return _stream_with_replay(service, payload, api, ids, fingerprint, stream_id, idempotency_key=key if key else None)

    # 幂等：同一个 Idempotency-Key 在 TTL 内直接回放，避免重复计费
    if key:
        state, cached, _owner = await _claim_idempotency(service, key, ttl)
        if state == "cached" and cached is not None:
            headers = _gateway_headers(cached, ids["request_id"])
            headers["x-idempotent-replay"] = "1"
            return JSONResponse(cached, headers=headers)

    try:
        result = await service.call_json(
            payload,
            api,
            ids["request_id"],
            run_id=ids["run_id"],
            step_id=ids["step_id"],
            client_fingerprint=fingerprint,
        )
    except BaseException:
        if key:
            service.store.idempotency_release(key)
        raise
    if key:
        service.store.idempotency_put(key, result)
    return JSONResponse(result, headers=_gateway_headers(result, ids["request_id"]))


@router.post("/v1/chat/completions", summary="统一模型调用（非流式 / 流式）")
async def chat_completions(
    payload: ChatCompletionRequest,
    request: Request,
    identity: str = Depends(_guard),
    __: None = Depends(_limiter),
) -> Any:
    return await _run(payload, request, "chat", identity=identity)


@router.post("/v1/responses", summary="Responses API 语义（最小子集）")
async def responses(
    payload: ResponsesRequest,
    request: Request,
    identity: str = Depends(_guard),
    __: None = Depends(_limiter),
) -> Any:
    return await _run(payload, request, "responses", identity=identity)


@router.get("/v1/streams/{stream_id}", summary="按 Last-Event-ID 补发已落库的 SSE 事件")
async def replay_stream(stream_id: str, request: Request):
    service = get_service()
    if service.store.stream_get(stream_id) is None:
        raise GatewayError("流不存在", error_type="invalid_request_error", code="stream_not_found", param="stream_id", status_code=404)
    after = last_seq_from_event_id(request.headers.get("last-event-id") or request.query_params.get("last_event_id"))

    async def gen():
        cursor = after
        deadline = time.monotonic() + 30.0
        while True:
            for event in service.store.stream_events_after(stream_id, cursor):
                cursor = event["seq"]
                yield attach_event_id(event["frame"], event["event_id"])
            current = service.store.stream_get(stream_id)
            if not current or current.get("finished_at") or time.monotonic() > deadline:
                break
            await asyncio.sleep(0.1)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"x-stream-id": stream_id, "Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/v1/models", summary="网关路由与能力（不含密钥）")
async def list_models() -> dict[str, Any]:
    settings = get_settings()
    data = []
    for alias, route in settings.routes.items():
        entries = []
        for entry in route.entries:
            provider = settings.provider(entry.provider)
            entries.append(
                {
                    "provider": entry.provider,
                    "model": entry.model,
                    "priority": entry.priority,
                    "weight": entry.weight,
                    "capabilities": {
                        "streaming": provider.supports_streaming,
                        "structured_output": provider.supports_structured_output,
                        "tool_calling": provider.supports_tool_calling,
                    },
                }
            )
        data.append({"id": alias, "object": "model", "owned_by": "llm-gateway", "routes": entries})
    return {"data": data, "gateway": settings.safe_dump()}


@router.get("/v1/usage", summary="用量账本（SQLite）")
async def usage(limit: int = 50) -> dict[str, Any]:
    service = get_service()
    return {"totals": service.store.totals(), "recent": service.store.recent_calls(limit)}


@router.get("/v1/route-decisions", summary="路由决策（含候选拒绝原因）")
async def route_decisions(limit: int = 20) -> dict[str, Any]:
    service = get_service()
    return {"decisions": service.store.recent_decisions(limit)}


@router.get("/metrics", summary="聚合指标：错误率、P50/P95/P99、TTFT")
async def metrics() -> dict[str, Any]:
    return get_service().store.metrics()


@router.get("/healthz", summary="健康检查（含熔断状态）")
async def healthz() -> dict[str, Any]:
    service = get_service()
    return {
        "status": "ok",
        "routes": len(service.config.routes),
        "providers": len(service.config.providers),
        "circuits": service.router.snapshot(),
        "limits": service.config.limits.model_dump(),
    }


@router.get("/", include_in_schema=False)
async def root() -> dict[str, str]:
    return {"service": "llm-gateway", "docs": "/docs", "chat": "/v1/chat/completions"}
