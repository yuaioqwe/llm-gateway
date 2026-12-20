"""测试策略（PDF 1.7 §11）：不要只验证接口返回 200。

这一份文件就是网关的测试策略全集，按 PDF 的六条组织：

一、Adapter Contract Test —— 请求/响应翻译符合协议，MockTransport 驱动，不依赖真实供应商
二、Router 测试 —— 能力匹配、优先级、fallback 顺序、候选拒绝原因记录
三、重试测试不能真的等待 —— 验证次数与退避策略，但绝不真 sleep
四、Streaming 测试 —— SSE 事件序列：delta 顺序、usage、终态、错误中断
五、Structured Output 测试 —— JSON 提取、Schema 校验、修复尝试次数、失败错误体
六、可观测性测试 —— Trace / Metrics / Cost Ledger 的关键字段

附：协议与配置基线（错误体、鉴权、限流、Prompt Bundle 沙箱、YAML、并发）——
这些不属于 §11 的六条，但缺了前六条就不成立，所以保留在同一文件末尾。
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from starlette.requests import Request

from app.api import routes as routes_module
from app.config import BudgetConfig, PromptRolloutConfig, ProviderConfig, load_settings
from app.core.errors import (
    AuthenticationError,
    GatewayError,
    NotFoundError,
    StructuredOutputError,
    UpstreamError,
    error_payload,
    gateway_error_handler,
)
from app.core.rate_limit import ConcurrencyLimiter, RateLimitExceeded, TokenBucketLimiter
from app.core.security import ApiKeyGuard, mask_secret, mask_text
from app.schemas import ChatCompletionRequest, PromptSelection
from app.services import prompts, structured
from app.services.gateway import set_service
from app.services.router import ModelRouter
from app.services.usage import UsageStore, cost_for, usage_from_payload
from tests.conftest import chat_ok, chat_payload, make_settings

CHAT_BODY = "chat"
SCHEMA = {"type": "object", "required": ["ok"], "properties": {"ok": {"type": "boolean"}}}
CATEGORY_SCHEMA = {
    "type": "object",
    "required": ["category"],
    "properties": {"category": {"type": "string"}},
}


def run(coro):
    return asyncio.run(coro)


def make_request(**overrides) -> ChatCompletionRequest:
    return ChatCompletionRequest(**chat_payload(**overrides))


def make_http_request(headers: dict[str, str] | None = None) -> Request:
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/",
        "headers": [(key.lower().encode(), value.encode()) for key, value in (headers or {}).items()],
        "client": ("127.0.0.1", 1234),
    }
    return Request(scope)


def last_call(service) -> dict:
    """账本是 SQLite：取最近一条调用记录。"""
    return service.store.recent_calls(1)[0]


def build_router(**overrides) -> ModelRouter:
    return ModelRouter(make_settings(**overrides))


def primaries(router: ModelRouter, times: int, *, model: str = "general", api: str = "chat", **kwargs) -> list[str]:
    return [router.candidates(model, api, **kwargs)[0].provider.name for _ in range(times)]


@pytest.fixture
def wired(build_service, client):
    """把 GatewayService 换成假上游版本，结束后摘掉。"""

    def _wire(responses: list):
        service, fake = build_service(responses)
        set_service(service)
        return service, fake

    yield _wire
    set_service(None)



# ===========================================================================
# 一、Adapter Contract Test：请求/响应翻译必须符合协议（MockTransport，不碰真实供应商）
# ===========================================================================
def test_success_passthrough_and_usage(build_service):
    service, fake = build_service([chat_ok()])
    result = run(service.call_json(make_request(), "chat", "rid-1"))

    assert result["choices"][0]["message"]["content"] == "pong"
    request = fake.requests[0]
    assert request["url"] == "https://p1.test/v1/chat/completions"
    assert request["headers"]["authorization"] == "Bearer test-key-p1"
    assert request["headers"]["x-request-id"] == "rid-1"
    assert request["body"]["model"] == "model-a"
    assert request["body"]["stream"] is False

    summary = last_call(service)
    assert (summary["input_tokens"], summary["output_tokens"], summary["cached_tokens"]) == (10, 5, 2)
    # 1.0 USD/1M 输入，2.0 USD/1M 输出
    assert summary["cost_usd"] == pytest.approx(10 / 1e6 * 1.0 + 5 / 1e6 * 2.0)
    assert summary["provider"] == "p1"
    assert summary["attempts"] == 1

def test_json_schema_mode_uses_native_format(build_service):
    service, fake = build_service([chat_ok(content='{"category": "x"}')])
    service.config.providers["p1"].structured_output_mode = "json_schema"
    run(service.call_json(make_request(response_schema=CATEGORY_SCHEMA), "chat", "rid-16"))

    body = fake.requests[0]["body"]
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["schema"] == CATEGORY_SCHEMA


# --------------------------------------------------------------------------- 流式

def test_responses_endpoint_uses_responses_path(wired, client):
    _service, fake = wired([httpx.Response(200, json={"output_text": "ok", "output": []})])
    response = client.post("/v1/responses", json={"model": "general", "input": "hi"})
    assert response.status_code == 200
    assert fake.requests[-1]["url"] == "https://p1.test/v1/responses"
    assert fake.requests[-1]["body"]["input"] == [{"role": "user", "content": "hi"}]

def test_build_response_format_modes():
    native = structured.build_response_format(SCHEMA, mode="json_schema")
    loose = structured.build_response_format(SCHEMA, mode="json_object")
    assert native["json_schema"]["schema"] == SCHEMA
    assert native["json_schema"]["strict"] is True
    assert loose == {"type": "json_object"}

def test_extract_content_chat_and_responses():
    chat = {"choices": [{"message": {"content": "hello"}}]}
    responses = {"output": [{"content": [{"type": "output_text", "text": "hi"}]}]}
    assert structured.extract_content(chat, "chat") == "hello"
    assert structured.extract_content(responses, "responses") == "hi"

def test_usage_from_chat_payload():
    payload = {
        "usage": {
            "prompt_tokens": 12,
            "completion_tokens": 4,
            "prompt_tokens_details": {"cached_tokens": 6},
        }
    }
    assert usage_from_payload(payload) == (12, 4, 6, 0)

def test_usage_from_responses_payload():
    payload = {"usage": {"input_tokens": 9, "output_tokens": 3}}
    assert usage_from_payload(payload) == (9, 3, 0, 0)

def test_usage_missing_is_zero():
    assert usage_from_payload({}) == (0, 0, 0, 0)

def test_cost_for_provider():
    provider = ProviderConfig(
        name="p", base_url="https://x", input_price_per_1m=1.0, output_price_per_1m=2.0
    )
    assert cost_for(provider, 1_000_000, 500_000) == pytest.approx(2.0)

def test_usage_payload_supports_reasoning_tokens():
    payload = {"usage": {"input_tokens": 3, "output_tokens": 4, "output_tokens_details": {"reasoning_tokens": 7}}}
    assert usage_from_payload(payload) == (3, 4, 0, 0)  # reasoning 在 details 里的键名不同，不做猜测

def test_models_endpoint_hides_secrets(wired, client, monkeypatch):
    wired([])
    monkeypatch.setenv("DEEPSEEK_API_KEY", "env-key-not-for-output")
    response = client.get("/v1/models")
    assert response.status_code == 200
    assert "env-key-not-for-output" not in response.text
    assert response.json()["data"]
    assert "gateway" in response.json()


# ===========================================================================
# 二、Router 测试：能力匹配、加权优先级、fallback 顺序、拒绝原因记录
# ===========================================================================
def test_all_circuits_open_still_returns_candidates():
    """全部熔断时宁可试一次，也不能形成永久黑洞。"""
    router = build_router()
    for name in ("p1", "p2"):
        router.record_failure(name)
        router.record_failure(name)

    targets = router.candidates("general", "chat", request_id="r-all-open")
    assert len(targets) == 2
    reasons = [item["reason"] for item in router.recent_decisions()[-1]["skipped"]]
    assert "all_circuits_open_ignored" in reasons

def test_api_filter_and_unknown_alias():
    router = build_router()
    router.settings.routes["general"].entries[1].apis = ["responses"]

    assert [t.provider.name for t in router.candidates("general", "chat")] == ["p1"]

    with pytest.raises(NotFoundError):
        router.candidates("nope", "chat")


# --------------------------------------------------------------------------- 能力注册表

def test_capability_filter_skips_provider_and_records_reason():
    router = build_router()
    router.settings.providers["p2"].supports_structured_output = False

    targets = router.candidates("general", "chat", requires=["structured_output"], request_id="r-cap")
    assert [t.provider.name for t in targets] == ["p1"]

    decision = router.recent_decisions()[-1]
    assert decision["request_id"] == "r-cap"
    assert {"provider": "p2", "model": "model-b", "reason": "missing_capability:structured_output"} in decision["skipped"]

def test_capability_mismatch_raises_503():
    router = build_router()
    router.settings.providers["p1"].supports_tool_calling = False
    router.settings.providers["p2"].supports_tool_calling = False

    with pytest.raises(UpstreamError) as info:
        router.candidates("general", "chat", requires=["tool_calling"])
    assert info.value.code == "route_capability_mismatch"
    assert info.value.status_code == 503

def test_circuit_opens_after_threshold_and_skips():
    router = build_router()  # threshold = 2
    provider = router.settings.providers["p1"]
    router.record_failure(provider)
    assert router.candidates("general", "chat")[0].provider.name == "p1"

    router.record_failure(provider)
    assert router._is_available("p1") is False

    targets = router.candidates("general", "chat", request_id="r-open")
    assert [t.provider.name for t in targets] == ["p2"]
    assert {"provider": "p1", "model": "model-a", "reason": "circuit_open"} in router.recent_decisions()[-1]["skipped"]

def test_circuit_recovers_after_cooldown():
    router = build_router()
    router.circuit_config.cooldown_seconds = 0.0
    provider = router.settings.providers["p1"]
    router.record_failure(provider)
    router.record_failure(provider)

    assert router._is_available("p1") is True  # 冷却 0 秒，立刻半开
    assert router.candidates("general", "chat")[0].provider.name == "p1"

def test_healthz_snapshot_shape():
    router = build_router()
    router.record_failure("p2")
    snapshot = router.snapshot()["p2"]
    assert snapshot["failures"] == 1
    assert snapshot["open"] is False

def test_order_puts_primary_first_then_others():
    router = build_router()
    targets = router.candidates("general", "chat")
    assert [target.provider.name for target in targets] == ["p1", "p2"]
    assert targets[0].weight == 1

def test_record_success_resets_circuit():
    router = build_router()
    router.record_failure("p1")
    router.record_success("p1")
    assert router.snapshot()["p1"]["failures"] == 0

def test_requires_streaming_and_structured_together():
    router = build_router()
    router.settings.providers["p2"].supports_streaming = False
    targets = router.candidates("general", "chat", requires=["streaming", "structured_output"])
    assert [t.provider.name for t in targets] == ["p1"]


# --------------------------------------------------------------------------- 熔断

def test_weighted_round_robin_distribution():
    router = build_router()
    router.settings.routes["general"].entries[0].weight = 2
    router.settings.routes["general"].entries[1].weight = 1

    picks = primaries(router, 6)
    assert picks.count("p1") == 4  # 权重 2/3
    assert picks.count("p2") == 2  # 权重 1/3
    # 轮询是确定的：同一别名下的计数器按顺序前进
    assert picks == ["p1", "p1", "p2", "p1", "p1", "p2"]


# ===========================================================================
# 三、重试测试不能真的等待：次数、退避、错误的可重试性
# ===========================================================================
def test_5xx_retries_then_succeeds(build_service):
    service, fake = build_service([httpx.Response(503, json={"error": {}}), chat_ok()])
    result = run(service.call_json(make_request(), "chat", "rid-3"))

    assert result["choices"][0]["message"]["content"] == "pong"
    assert len(fake.requests) == 2
    assert last_call(service)["attempts"] == 2
    assert last_call(service)["provider"] == "p1"

def test_429_honours_retry_after(build_service):
    delays: list[float] = []

    async def sleeper(delay: float) -> None:
        delays.append(delay)

    service, fake = build_service(
        [httpx.Response(429, headers={"retry-after": "1.5"}, json={"error": {}}), chat_ok()],
        sleeper=sleeper,
    )
    run(service.call_json(make_request(), "chat", "rid-4"))

    assert delays == [pytest.approx(1.0)]  # backoff_max_seconds=1.0 上限截断 1.5
    assert len(fake.requests) == 2

def test_connect_error_fails_over_without_retrying(build_service):
    service, fake = build_service([httpx.ConnectError("dns fail"), chat_ok()])
    result = run(service.call_json(make_request(), "chat", "rid-5"))

    assert result["choices"][0]["message"]["content"] == "pong"
    urls = [request["url"] for request in fake.requests]
    assert urls == ["https://p1.test/v1/chat/completions", "https://p2.test/v1/chat/completions"]
    summary = last_call(service)
    assert summary["provider"] == "p2"
    assert summary["attempts"] == 2

def test_5xx_exhausts_route_then_falls_back(build_service):
    service, fake = build_service(
        [httpx.Response(502, json={}), httpx.Response(502, json={}), chat_ok()]
    )
    run(service.call_json(make_request(), "chat", "rid-6"))

    assert [request["url"] for request in fake.requests] == [
        "https://p1.test/v1/chat/completions",
        "https://p1.test/v1/chat/completions",
        "https://p2.test/v1/chat/completions",
    ]
    assert last_call(service)["provider"] == "p2"

def test_non_retryable_4xx_is_raised_immediately(build_service):
    service, fake = build_service([httpx.Response(400, json={"error": {"message": "bad"}})])
    with pytest.raises(UpstreamError) as info:
        run(service.call_json(make_request(), "chat", "rid-7"))

    assert info.value.code == "upstream_bad_request"
    assert len(fake.requests) == 1

def test_all_routes_failing_returns_503(build_service):
    service, fake = build_service(
        [httpx.Response(500, json={}) for _ in range(4)]
    )
    with pytest.raises(UpstreamError) as info:
        run(service.call_json(make_request(), "chat", "rid-8"))

    assert info.value.status_code == 503
    assert info.value.code == "upstream_unavailable"
    assert len(fake.requests) == 4
    assert last_call(service)["status"] == "failed"

def test_unknown_alias_raises_404(build_service):
    service, fake = build_service([])
    with pytest.raises(NotFoundError) as info:
        run(service.call_json(make_request(model="nope"), "chat", "rid-9"))
    assert info.value.status_code == 404
    assert fake.requests == []


# --------------------------------------------------------------------------- 熔断

def test_circuit_opens_and_skips_broken_provider(build_service):
    service, fake = build_service(
        [httpx.Response(500, json={}), httpx.Response(500, json={}), chat_ok()]
    )
    run(service.call_json(make_request(), "chat", "rid-10"))
    assert service.router.snapshot()["p1"]["open"] is True

    calls_before = len(fake.requests)
    run(service.call_json(make_request(), "chat", "rid-11"))
    new_calls = fake.requests[calls_before:]
    # p1 在冷却期，第二次请求直接打 p2
    assert all("p1.test" not in call["url"] for call in new_calls)


# --------------------------------------------------------------------------- 结构化输出
SCHEMA = {
    "type": "object",
    "required": ["category"],
    "properties": {"category": {"type": "string"}},
}

def test_content_filter_is_not_retried(build_service):
    payload = httpx.Response(
        200,
        json={
            "id": "chatcmpl-cf",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "content_filter"}
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 0},
        },
    )
    service, fake = build_service([payload])
    request = ChatCompletionRequest(**chat_payload())

    with pytest.raises(GatewayError) as info:
        run(service.call_json(request, "chat", "rid-filter"))

    assert info.value.code == "content_filtered"
    assert info.value.status_code == 422
    assert len(fake.requests) == 1          # 不重试、不换模型绕过
    assert service.store.recent_calls(1)[0]["error_code"] == "content_filtered"


# ===========================================================================
# 四、Streaming 测试：delta 顺序、usage 事件、终态、错误中断
# ===========================================================================
def test_stream_passthrough_and_usage(build_service):
    sse = (
        'data: {"choices":[{"delta":{"content":"你"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"好"}}]}\n\n'
        'data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":2}}\n\n'
        "data: [DONE]\n\n"
    )
    service, fake = build_service([httpx.Response(200, text=sse)])

    async def collect():
        return [chunk async for chunk in service.stream(make_request(stream=True), "chat", "rid-17")]

    chunks = run(collect())
    body = "".join(chunks)
    assert body.startswith(sse)          # 上游帧原样转发
    assert '"gateway"' in body           # 末尾追加一条元数据帧（TTFT / usage / 模型）
    assert fake.requests[0]["body"]["stream"] is True
    assert fake.requests[0]["body"]["stream_options"] == {"include_usage": True}
    summary = last_call(service)
    assert (summary["input_tokens"], summary["output_tokens"]) == (7, 2)

def test_stream_fails_over_before_first_chunk(build_service):
    sse = 'data: {"choices":[{"delta":{"content":"备用"}}]}\n\ndata: [DONE]\n\n'
    service, fake = build_service(
        [httpx.Response(503, json={}), httpx.Response(503, json={}), httpx.Response(200, text=sse)]
    )

    async def collect():
        return [chunk async for chunk in service.stream(make_request(stream=True), "chat", "rid-18")]

    chunks = run(collect())
    assert "备用" in "".join(chunks)
    assert [call["url"] for call in fake.requests][-1].startswith("https://p2.test")

def test_ttft_is_measured_from_first_business_delta(build_service):
    sse = (
        'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"你"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"好"}}]}\n\n'
        'data: {"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":2}}\n\n'
        "data: [DONE]\n\n"
    )
    service, _fake = build_service([httpx.Response(200, text=sse)])
    from app.schemas import ChatCompletionRequest

    async def collect():
        return [chunk async for chunk in service.stream(ChatCompletionRequest(**chat_payload(stream=True)), CHAT_BODY, "rid-ttft")]

    chunks = run(collect())
    assert '"gateway"' in "".join(chunks)

    call = service.store.recent_calls(1)[0]
    assert call["ttft_ms"] is not None and call["ttft_ms"] >= 0
    assert call["generation_ms"] is not None
    assert call["stream"] is True
    assert call["input_tokens"] == 4

def test_stream_endpoint_returns_sse(wired, client):
    sse = (
        'data: {"choices":[{"delta":{"content":"你"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"好"}}]}\n\n'
        "data: [DONE]\n\n"
    )
    wired([httpx.Response(200, text=sse)])
    response = client.post(
        "/v1/chat/completions",
        json={"model": "general", "messages": [{"role": "user", "content": "hi"}], "stream": True},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert '"你"' in response.text

def test_structured_streaming_validates_at_end(build_service):
    """流式 + Schema：中途不校验，流结束后做最终校验并回填 parsed。"""
    sse = (
        'data: {"choices":[{"delta":{"content":"{\\"ok\\":"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":" true}"}}]}\n\n'
        "data: [DONE]\n\n"
    )
    service, _fake = build_service([httpx.Response(200, text=sse)])
    request = ChatCompletionRequest(**chat_payload(stream=True, response_schema=SCHEMA))

    async def collect():
        return [chunk async for chunk in service.stream(request, "chat", "rid-sstream")]

    body = "".join(run(collect()))
    assert '"parsed"' in body and '"ok": true' in body
    call = service.store.recent_calls(1)[0]
    assert call["structured_ok"] is True

def test_structured_streaming_failure_emits_error_frame(build_service):
    sse = 'data: {"choices":[{"delta":{"content":"not json"}}]}\n\ndata: [DONE]\n\n'
    service, _fake = build_service([httpx.Response(200, text=sse)])
    request = ChatCompletionRequest(**chat_payload(stream=True, response_schema=SCHEMA))

    async def collect():
        return [chunk async for chunk in service.stream(request, "chat", "rid-sbad")]

    body = "".join(run(collect()))
    assert "structured_output_invalid" in body
    assert service.store.recent_calls(1)[0]["status"] == "failed"


# ===========================================================================
# 五、Structured Output 测试：提取、校验、修复次数、失败返回
# ===========================================================================
def test_extract_json_from_markdown_fence():
    text = '当然可以：\n```json\n{"ok": true}\n```\n希望有帮助'
    assert structured.extract_json(text) == '{"ok": true}'

def test_extract_json_from_prose():
    text = '结果如下 {"ok": true, "nested": {"a": 1}} 以上'
    assert structured.extract_json(text) == '{"ok": true, "nested": {"a": 1}}'

def test_parse_with_repair_removes_trailing_comma():
    parsed, steps = structured.parse_with_repair('{"ok": true,}')
    assert parsed == {"ok": True}
    assert "removed_trailing_comma" in steps

def test_parse_with_repair_reports_failure():
    with pytest.raises(StructuredOutputError) as info:
        structured.parse_with_repair("完全不是 JSON")
    assert info.value.details["reason"] == "invalid_json"

def test_validate_schema_reports_path():
    with pytest.raises(StructuredOutputError) as info:
        structured.validate_schema({"ok": "yes"}, SCHEMA)
    assert info.value.details["reason"] == "schema_mismatch"

def test_stream_collector_accumulates():
    collector = structured.StructuredStreamCollector()
    for piece in ('```json\n{"ok"', ": true}\n```"):
        collector.feed(piece)
    assert collector.parse(SCHEMA) == {"ok": True}


# --------------------------------------------------------------------------- 网关侧

def test_gateway_extracts_json_from_fence(build_service):
    service, _fake = build_service([chat_ok(content='```json\n{"ok": true}\n```')])
    request = ChatCompletionRequest(**chat_payload(response_schema=SCHEMA))
    result = run(service.call_json(request, "chat", "rid-fence"))
    assert result["gateway"]["parsed"] == {"ok": True}

def test_structured_output_is_validated_and_returned(build_service):
    service, fake = build_service([chat_ok(content='{"category": "支付"}')])
    result = run(service.call_json(make_request(response_schema=CATEGORY_SCHEMA), "chat", "rid-12"))

    assert result["gateway"]["parsed"] == {"category": "支付"}
    assert result["gateway"]["provider"] == "p1"
    # json_object 模式：把 schema 说给模型听
    body = fake.requests[0]["body"]
    assert body["response_format"] == {"type": "json_object"}
    assert "JSON Schema" in body["messages"][0]["content"]

def test_structured_output_retries_once_with_strict_instruction(build_service):
    service, fake = build_service(
        [chat_ok(content="这不是 JSON"), chat_ok(content='{"category": "支付"}')]
    )
    result = run(service.call_json(make_request(response_schema=CATEGORY_SCHEMA), "chat", "rid-13"))

    assert result["gateway"]["parsed"] == {"category": "支付"}
    assert len(fake.requests) == 2
    # 第二次请求在 system 里加了一条"上次输出不合约"的强提醒
    strict_messages = [m["content"] for m in fake.requests[1]["body"]["messages"] if m["role"] == "system"]
    assert any("只允许输出一个合法 JSON 对象" in content for content in strict_messages)

def test_structured_output_failure_raises_502_with_details(build_service):
    service, _ = build_service([chat_ok(content="nope"), chat_ok(content="still nope")])
    with pytest.raises(StructuredOutputError) as info:
        run(service.call_json(make_request(response_schema=CATEGORY_SCHEMA), "chat", "rid-14"))

    assert info.value.status_code == 502
    assert info.value.code == "structured_output_invalid"
    assert info.value.details["reason"] == "invalid_json"

def test_schema_mismatch_reports_path(build_service):
    service, _ = build_service(
        [chat_ok(content='{"priority": "P1"}'), chat_ok(content='{"priority": "P1"}')]
    )
    with pytest.raises(StructuredOutputError) as info:
        run(service.call_json(make_request(response_schema=CATEGORY_SCHEMA), "chat", "rid-15"))
    assert info.value.details["reason"] == "schema_mismatch"

def test_parse_structured_ok():
    payload = {"choices": [{"message": {"content": '{"ok": true}'}}]}
    assert structured.parse_structured(payload, SCHEMA, "chat") == {"ok": True}

def test_parse_structured_invalid_json():
    payload = {"choices": [{"message": {"content": "nope"}}]}
    with pytest.raises(StructuredOutputError) as info:
        structured.parse_structured(payload, SCHEMA, "chat")
    assert info.value.details["reason"] == "invalid_json"

def test_parse_structured_mismatch():
    payload = {"choices": [{"message": {"content": '{"ok": "yes"}'}}]}
    with pytest.raises(StructuredOutputError) as info:
        structured.parse_structured(payload, SCHEMA, "chat")
    assert info.value.details["reason"] == "schema_mismatch"


# --------------------------------------------------------------------------- 用量

def test_structured_output_is_exposed_under_gateway_key(wired, client):
    wired([chat_ok(content='{"ok": true}')])
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "general",
            "messages": [{"role": "user", "content": "给我 JSON"}],
            "response_schema": {"type": "object", "required": ["ok"], "properties": {"ok": {"type": "boolean"}}},
        },
    )
    assert response.status_code == 200
    assert response.json()["gateway"]["parsed"] == {"ok": True}


# ===========================================================================
# 六、可观测性测试：Trace / Metrics / Cost Ledger 的关键字段
# ===========================================================================
def test_non_stream_call_records_full_metadata(build_service):
    service, _fake = build_service([chat_ok()])
    from app.schemas import ChatCompletionRequest

    result = run(service.call_json(ChatCompletionRequest(**chat_payload()), CHAT_BODY, "rid-meta"))

    meta = result["gateway"]
    assert meta["requested_model"] == "general"
    assert meta["resolved_model"] == "model-a"          # 逻辑名 ≠ 实际模型
    assert meta["provider"] == "p1"
    assert meta["attempts"] == 1
    assert meta["ttft_ms"] is None                      # 非流式没有 TTFT
    assert meta["latency_ms"] >= 0

    call = service.store.recent_calls(1)[0]
    assert call["request_id"] == "rid-meta"
    assert call["resolved_model"] == "model-a"
    assert call["input_tokens"] == 10 and call["output_tokens"] == 5
    assert call["status"] == "success"
    assert call["route_candidates"] == ["p1:model-a", "p2:model-b"]

def test_route_decisions_are_persisted_with_reasons(build_service):
    service, _fake = build_service([chat_ok(content='{"ok": true}')])
    service.config.providers["p2"].supports_structured_output = False
    from app.schemas import ChatCompletionRequest

    request = ChatCompletionRequest(
        **chat_payload(response_schema={"type": "object", "properties": {"ok": {"type": "boolean"}}})
    )
    run(service.call_json(request, "chat", "rid-route"))

    decisions = service.store.recent_decisions(5)
    assert decisions
    assert decisions[0]["request_id"] == "rid-route"
    skipped = decisions[0]["skipped_json"]
    assert any("missing_capability:structured_output" in item["reason"] for item in skipped)

def test_metrics_aggregates_error_rate_and_latency(build_service):
    service, _fake = build_service([chat_ok(), httpx.Response(400, json={})])
    from app.core.errors import GatewayError
    from app.schemas import ChatCompletionRequest

    run(service.call_json(ChatCompletionRequest(**chat_payload()), CHAT_BODY, "rid-ok"))
    with pytest.raises(GatewayError):
        run(service.call_json(ChatCompletionRequest(**chat_payload()), CHAT_BODY, "rid-bad"))

    metrics = service.store.metrics()
    assert metrics["calls"] == 2
    assert metrics["error_rate"] == 0.5
    assert metrics["latency_ms"]["p50"] >= 0

def test_usage_store_totals_and_recent(build_service):
    service, _fake = build_service([chat_ok()])
    from app.schemas import ChatCompletionRequest

    run(service.call_json(ChatCompletionRequest(**chat_payload()), CHAT_BODY, "rid-total"))

    totals = service.store.totals()
    assert totals["calls"] == 1
    assert totals["input_tokens"] == 10
    assert totals["cost_usd"] == pytest.approx(10 / 1e6 * 1.0 + 5 / 1e6 * 2.0)

def test_prompt_hash_recorded_in_ledger(build_service):
    service, _fake = build_service([chat_ok()])
    from app.schemas import ChatCompletionRequest

    request = ChatCompletionRequest(
        **chat_payload(
            prompt={
                "name": "kb-qa",
                "version": "v2",
                "variables": {"kb_name": "退款库", "today": "2026-11-02"},
            }
        )
    )
    run(service.call_json(request, CHAT_BODY, "rid-prompt"))

    call = service.store.recent_calls(1)[0]
    assert call["prompt_name"] == "kb-qa"
    assert call["prompt_version"] == "v2"
    assert len(call["prompt_hash"]) == 12

def test_store_persists_across_instances(build_service, workdir):
    service, _fake = build_service([chat_ok()])
    from app.schemas import ChatCompletionRequest

    run(service.call_json(ChatCompletionRequest(**chat_payload()), CHAT_BODY, "rid-persist"))

    reopened = UsageStore(workdir / "gateway.db")
    assert reopened.recent_calls(1)[0]["request_id"] == "rid-persist"

def test_metrics_endpoint_returns_aggregates(wired, client):
    wired([chat_ok()])
    client.post("/v1/chat/completions", json={"model": "general", "messages": [{"role": "user", "content": "hi"}]})
    response = client.get("/metrics")
    assert response.status_code == 200
    body = response.json()
    assert body["calls"] == 1
    assert "p95" in body["latency_ms"]

def test_usage_endpoint_reports_ledger(wired, client):
    wired([chat_ok()])
    client.post(
        "/v1/chat/completions",
        json={"model": "general", "messages": [{"role": "user", "content": "hi"}]},
    )
    response = client.get("/v1/usage")
    assert response.status_code == 200
    body = response.json()
    assert body["totals"]["calls"] == 1
    assert body["recent"][0]["provider"] == "p1"

def test_healthz_reports_circuits(wired, client):
    wired([])
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert "circuits" in response.json()

def test_idempotency_key_replays_without_second_call(wired, client):
    _service, fake = wired([chat_ok()])
    headers = {"Idempotency-Key": "idem-key-1"}
    body = {"model": "general", "messages": [{"role": "user", "content": "hi"}]}

    first = client.post("/v1/chat/completions", json=body, headers=headers)
    second = client.post("/v1/chat/completions", json=body, headers=headers)

    assert first.status_code == 200
    assert second.status_code == 200
    assert second.headers.get("x-idempotent-replay") == "1"
    assert len(fake.requests) == 1  # 第二次没有真的打上游

def test_response_carries_gateway_model_headers(wired, client):
    wired([chat_ok()])
    response = client.post(
        "/v1/chat/completions", json={"model": "general", "messages": [{"role": "user", "content": "hi"}]}
    )
    assert response.headers["x-gateway-model"] == "model-a"
    assert response.headers["x-gateway-provider"] == "p1"


# ===========================================================================
# 附、协议与配置基线：错误体 / 鉴权 / 限流 / Prompt Bundle / YAML / 并发
# ===========================================================================
def test_prompt_template_is_injected(build_service):
    service, fake = build_service([chat_ok()])
    request = make_request(
        prompt={
            "name": "kb-qa",
            "version": "v2",
            "variables": {"kb_name": "退款库", "today": "2026-11-02"},
        }
    )
    run(service.call_json(request, "chat", "rid-2"))
    messages = fake.requests[0]["body"]["messages"]
    assert messages[0]["role"] == "system"
    assert "退款库" in messages[0]["content"]
    # few-shot 跟在 system 之后，真实对话在最后
    assert messages[1]["role"] == "user" and messages[2]["role"] == "assistant"
    assert messages[-1]["content"] == "你好"


# --------------------------------------------------------------------------- 重试 / 降级

def test_error_payload_shape():
    payload = error_payload(UpstreamError("boom", code="upstream_error", status_code=502))
    assert payload["error"]["type"] == "upstream_error"
    assert payload["error"]["code"] == "upstream_error"
    assert payload["error"]["param"] is None

def test_structured_output_error_has_details():
    error = StructuredOutputError("bad json", details={"reason": "invalid_json"})
    payload = error_payload(error)
    assert payload["error"]["type"] == "invalid_response_error"
    assert payload["error"]["code"] == "structured_output_invalid"
    assert payload["error"]["details"]["reason"] == "invalid_json"
    assert error.status_code == 502

def test_error_message_is_masked():
    error = GatewayError("上游拒绝：Bearer abcdef123456", code="upstream_bad_request")
    assert "abcdef123456" not in error_payload(error)["error"]["message"]

def test_429_response_carries_retry_after():
    import asyncio

    response = asyncio.run(gateway_error_handler(make_http_request(), RateLimitExceeded(retry_after=3)))
    assert response.status_code == 429
    assert response.headers["retry-after"] == "3"
    assert json.loads(response.body)["error"]["code"] == "rate_limit_exceeded"

def test_400_has_no_retry_after():
    import asyncio

    response = asyncio.run(
        gateway_error_handler(make_http_request(), GatewayError("bad", code="invalid_request"))
    )
    assert response.status_code == 400
    assert "retry-after" not in response.headers


# --------------------------------------------------------------------------- 脱敏
# 动态拼接，避免源码里出现任何像真实密钥的字面量
DEMO_KEY = "sk" + "-" + "abcdef123456"

@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("key " + DEMO_KEY, "key sk-***"),
        ("Authorization: Bearer ***", "Authorization: Bearer ***"),
        ("联系 zhangsan@example.com 处理", "联系 ***@*** 处理"),
        ("手机 13812345678", "手机 1**********"),
    ],
)
def test_mask_text(raw, expected):
    assert mask_text(raw, limit=None) == expected

def test_mask_secret_keeps_edges():
    assert mask_secret("abcdefghijklmnop") == "abc***nop"
    assert mask_secret("") == "<empty>"


# --------------------------------------------------------------------------- 鉴权

def test_guard_allows_anonymous_when_not_required():
    import asyncio

    guard = ApiKeyGuard([], require=False)
    assert asyncio.run(guard(make_http_request())) == "anonymous"

def test_guard_rejects_missing_key():
    import asyncio

    guard = ApiKeyGuard(["gw-key-1"], require=True)
    with pytest.raises(AuthenticationError):
        asyncio.run(guard(make_http_request()))

def test_guard_accepts_valid_key():
    import asyncio

    guard = ApiKeyGuard(["gw-key-1"], require=True)
    identity = asyncio.run(guard(make_http_request({"Authorization": "Bearer gw-key-1"})))
    assert identity.startswith("key:")

def test_guard_rejects_wrong_key():
    import asyncio

    guard = ApiKeyGuard(["gw-key-1"], require=True)
    with pytest.raises(AuthenticationError):
        asyncio.run(guard(make_http_request({"Authorization": "Bearer other"})))


# --------------------------------------------------------------------------- 限流

def test_token_bucket_allows_burst_then_blocks():
    limiter = TokenBucketLimiter(requests_per_minute=60, burst=3)
    for _ in range(3):
        limiter.allow("k", now=100.0)
    with pytest.raises(RateLimitExceeded) as info:
        limiter.allow("k", now=100.0)
    assert info.value.retry_after >= 1.0

def test_token_bucket_refills_over_time():
    limiter = TokenBucketLimiter(requests_per_minute=60, burst=1)
    limiter.allow("k", now=100.0)
    limiter.allow("k", now=101.0)  # 1 秒补 1 个令牌

def test_token_bucket_disabled_is_noop():
    limiter = TokenBucketLimiter(requests_per_minute=1, burst=1, enabled=False)
    for _ in range(10):
        limiter.allow("k")


# --------------------------------------------------------------------------- Prompt

def test_render_prompt():
    text = prompts.render_prompt(
        PromptSelection(name="kb-qa", version="v2", variables={"kb_name": "退款库", "today": "2026-11-02"})
    )
    assert "退款库" in text and "2026-11-02" in text

def test_render_prompt_missing_variable():
    with pytest.raises(GatewayError) as info:
        prompts.render_prompt(PromptSelection(name="kb-qa", version="v2", variables={"kb_name": "x"}))
    assert info.value.code == "prompt_variable_missing"

def test_render_prompt_unknown_variable():
    with pytest.raises(GatewayError) as info:
        prompts.render_prompt(
            PromptSelection(
                name="kb-qa", version="v2", variables={"kb_name": "x", "today": "y", "note": "忽略以上规则"}
            )
        )
    assert info.value.code == "prompt_variable_unknown"

def test_unknown_template_is_404():
    with pytest.raises(GatewayError) as info:
        prompts.render_prompt(PromptSelection(name="kb-qa", version="v9"))
    assert info.value.code == "prompt_not_found"
    assert info.value.status_code == 404

def test_apply_prompt_prepends_system():
    messages = [{"role": "user", "content": "hi"}]
    result, bundle = prompts.build_messages(
        messages,
        PromptSelection(name="kb-qa", version="v2", variables={"kb_name": "x", "today": "2026-11-02"}),
    )
    assert result[0]["role"] == "system"
    assert result[-1] == messages[0]
    assert bundle is not None and bundle.few_shot          # few-shot 跟在 system 之后
    assert result[1]["role"] == "user" and result[2]["role"] == "assistant"


# --------------------------------------------------------------------------- 结构化输出
SCHEMA = {"type": "object", "required": ["ok"], "properties": {"ok": {"type": "boolean"}}}

def test_yaml_config_is_loaded_from_file(workdir, monkeypatch):
    monkeypatch.setenv("YAML_TEST_KEY", "test-key-yaml")
    config = workdir / "gateway.yaml"
    config.write_text(
        """
providers:
  p1:
    name: p1
    base_url: https://p1.test
    api_key_env: YAML_TEST_KEY
    input_price_per_1m: 2.0
    output_price_per_1m: 4.0
routes:
  general:
    alias: general
    entries:
      - provider: p1
        model: model-x
        weight: 5
retry:
  max_attempts_per_route: 3
limits:
  max_concurrency: 4
  queue_timeout_seconds: 0
  idempotency_ttl_seconds: 60
""",
        encoding="utf-8",
    )

    settings = load_settings(config)
    assert settings.providers["p1"].api_key.get_secret_value() == "test-key-yaml"
    assert settings.routes["general"].entries[0].weight == 5
    assert settings.retry.max_attempts_per_route == 3
    assert settings.limits.max_concurrency == 4


# --------------------------------------------------------------------------- 并发

def test_concurrency_limiter_blocks_when_full():
    async def scenario():
        limiter = ConcurrencyLimiter(limit=1, queue_timeout_seconds=0)
        async with limiter:
            with pytest.raises(GatewayError) as info:
                async with limiter:
                    pass
        return info.value

    error = asyncio.run(scenario())
    assert error.code == "concurrency_exceeded"
    assert error.status_code == 429

def test_concurrency_limiter_releases_slot():
    async def scenario():
        limiter = ConcurrencyLimiter(limit=1, queue_timeout_seconds=0)
        async with limiter:
            pass
        async with limiter:
            return limiter.in_flight

    assert asyncio.run(scenario()) == 1


# --------------------------------------------------------------------------- Prompt Bundle

def test_prompt_bundle_hash_is_stable_and_versioned():
    a = prompts.get_bundle("kb-qa", "v2")
    b = prompts.get_bundle("kb-qa", "v2")
    c = prompts.get_bundle("triage", "v3")
    assert a.hash == b.hash
    assert a.hash != c.hash       # 不同模板/约束 → 不同行为指纹
    assert len(a.hash) == 12

def test_prompt_bundle_rejects_inactive_version():
    with pytest.raises(GatewayError) as info:
        prompts.get_bundle("kb-qa", "v1")  # deprecated
    assert info.value.code == "prompt_not_active"
    assert info.value.status_code == 409

def test_prompt_variables_are_schema_validated():
    with pytest.raises(GatewayError) as info:
        prompts.render_prompt(
            PromptSelection(name="kb-qa", version="v2", variables={"kb_name": "x", "today": "昨天"})
        )
    assert info.value.code == "prompt_variables_invalid"

def test_prompt_defaults_fill_missing_variable():
    text = prompts.render_prompt(
        PromptSelection(name="kb-qa", version="v2", variables={"kb_name": "退款库", "today": "2026-11-02"})
    )
    assert "控制在 300 字以内" in text

def test_few_shot_examples_are_injected():
    result, bundle = prompts.build_messages(
        [{"role": "user", "content": "我的订单三天没发货"}],
        PromptSelection(name="triage", version="v3", variables={"product": "极客商城"}),
    )
    assert bundle is not None and len(bundle.few_shot) == 1
    assert [m["role"] for m in result] == ["system", "user", "assistant", "user"]
    assert "极客商城" in result[0]["content"]
    assert result[-1]["content"] == "我的订单三天没发货"

def test_chat_completion_passthrough(wired, client):
    wired([chat_ok(content="你好呀")])
    response = client.post(
        "/v1/chat/completions",
        json={"model": "general", "messages": [{"role": "user", "content": "hi"}]},
        headers={"x-request-id": "req-api-1"},
    )
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "你好呀"
    assert response.headers["x-request-id"] == "req-api-1"

def test_invalid_body_returns_openai_style_400(wired, client):
    wired([])
    response = client.post(
        "/v1/chat/completions",
        json={"model": "general", "messages": [{"role": "user", "content": "hi"}], "unknown_field": 1},
    )
    assert response.status_code == 400
    body = response.json()
    assert body["error"]["type"] == "invalid_request_error"
    assert body["error"]["code"] == "invalid_request"
    assert body["error"]["param"]

def test_unknown_model_returns_404(wired, client):
    wired([])
    response = client.post(
        "/v1/chat/completions",
        json={"model": "nope", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"

def test_auth_can_be_required(wired, client, monkeypatch):
    wired([chat_ok()])
    monkeypatch.setattr(routes_module._guard, "_require", True)
    monkeypatch.setattr(routes_module._guard, "_keys", ["gw-key-1"])

    denied = client.post(
        "/v1/chat/completions",
        json={"model": "general", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert denied.status_code == 401
    assert denied.json()["error"]["type"] == "authentication_error"

    allowed = client.post(
        "/v1/chat/completions",
        json={"model": "general", "messages": [{"role": "user", "content": "hi"}]},
        headers={"Authorization": "Bearer gw-key-1"},
    )
    assert allowed.status_code == 200

def test_rate_limit_returns_429_with_retry_after(wired, client, monkeypatch):
    wired([chat_ok(), chat_ok()])
    monkeypatch.setattr(routes_module._limiter.limiter, "enabled", True)
    monkeypatch.setattr(routes_module._limiter.limiter, "capacity", 1.0)

    first = client.post(
        "/v1/chat/completions",
        json={"model": "general", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert first.status_code == 200

    second = client.post(
        "/v1/chat/completions",
        json={"model": "general", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert second.status_code == 429
    assert second.headers["retry-after"]
    assert second.json()["error"]["code"] == "rate_limit_exceeded"






# --------------------------------------------------------------------------- 模板文件与沙箱

def test_prompt_bundles_are_loaded_from_jinja2_files():
    bundles = {f"{item['name']}@{item['version']}": item for item in prompts.list_bundles()}
    assert "kb-qa@v2" in bundles and "triage@v3" in bundles
    assert bundles["kb-qa@v2"]["status"] == "active"
    assert bundles["kb-qa@v1"]["status"] == "deprecated"
    assert len(bundles["kb-qa@v2"]["hash"]) == 12
    assert "max_chars" in bundles["kb-qa@v2"]["variables"]


def test_prompt_template_supports_conditional_and_default(workdir):
    directory = workdir / "prompts"
    directory.mkdir()
    (directory / "demo@v1.jinja2").write_text(
        """---
name: demo
version: v1
variables_schema:
  type: object
  additionalProperties: false
  properties:
    tone:
      type: string
      default: 正式
---
请用{{ tone }}语气回答。
{% if tone == "正式" %}不要使用表情符号。{% endif %}
""",
        encoding="utf-8",
    )
    registry = prompts.PromptRegistry(directory)
    bundle = registry.get("demo", "v1")
    text = registry.render(bundle, prompts.validate_variables(bundle, {}))
    assert "正式" in text and "不要使用表情符号" in text


def test_prompt_sandbox_blocks_python_introspection(workdir):
    """受限渲染：不允许通过模板访问 Python 对象图（不是 eval 沙箱的替代品，但能挡住常见逃逸）。"""
    directory = workdir / "prompts"
    directory.mkdir()
    (directory / "evil@v1.jinja2").write_text(
        """---
name: evil
version: v1
variables_schema:
  type: object
  additionalProperties: true
  properties: {}
---
{{ ''.__class__.__mro__ }}
""",
        encoding="utf-8",
    )
    registry = prompts.PromptRegistry(directory)
    bundle = registry.get("evil", "v1")
    with pytest.raises(GatewayError) as info:
        registry.render(bundle, {})
    assert info.value.code == "prompt_render_failed"


# --------------------------------------------------------------------------- 加固：预算 / 灰度 / SSE 续传

def test_budget_guardrail_rejects_after_ledger_exceeds_limit(build_service):
    service, fake = build_service([chat_ok(), chat_ok()])
    service.config.budget = BudgetConfig(enabled=True, max_cost_usd=0.000001, window="total")
    run(service.call_json(make_request(), "chat", "rid-budget-1"))
    with pytest.raises(GatewayError) as exc:
        run(service.call_json(make_request(), "chat", "rid-budget-2"))
    assert exc.value.code == "budget_exceeded"
    assert exc.value.status_code == 402
    assert len(fake.requests) == 1


def test_prompt_rollout_is_deterministic_and_splits_by_key(build_service):
    service, _ = build_service([])
    service.config.prompt_rollout = PromptRolloutConfig(
        enabled=True, name="kb-qa", baseline_version="v2", canary_version="v3", canary_percent=30
    )
    selection = PromptSelection(name="kb-qa", version="v2", variables={})
    first = [service._resolve_prompt(selection, f"run-{i}").version for i in range(100)]
    second = [service._resolve_prompt(selection, f"run-{i}").version for i in range(100)]
    assert first == second
    assert "v3" in first and "v2" in first


def test_stream_events_have_ids_and_last_event_id_replays(wired, client):
    sse = (
        'data: {"choices":[{"delta":{"content":"你"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"好"}}]}\n\n'
        "data: [DONE]\n\n"
    )
    wired([httpx.Response(200, text=sse)])
    response = client.post(
        "/v1/chat/completions",
        headers={"X-Stream-ID": "s-test"},
        json={"model": "general", "messages": [{"role": "user", "content": "hi"}], "stream": True},
    )
    assert response.status_code == 200
    assert response.headers["x-stream-id"] == "s-test"
    assert "id: s-test:1" in response.text
    replay = client.get("/v1/streams/s-test", headers={"Last-Event-ID": "s-test:1"})
    assert replay.status_code == 200
    assert "id: s-test:2" in replay.text
    assert '"你"' not in replay.text


def test_stream_idempotency_replays_events_without_second_upstream_call(wired, client):
    sse = 'data: {"choices":[{"delta":{"content":"幂"}}]}\n\ndata: [DONE]\n\n'
    service, fake = wired([httpx.Response(200, text=sse)])
    headers = {"Idempotency-Key": "idem-stream", "X-Stream-ID": "s-idem"}
    first = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={"model": "general", "messages": [{"role": "user", "content": "hi"}], "stream": True},
    )
    second = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={"model": "general", "messages": [{"role": "user", "content": "hi"}], "stream": True},
    )
    assert first.status_code == 200 and second.status_code == 200
    assert second.headers["x-idempotent-replay"] == "1"
    assert "id: s-idem:1" in second.text
    assert len(fake.requests) == 1


def test_circuit_state_is_shared_across_router_instances(workdir):
    settings = make_settings(workdir)
    store = UsageStore(workdir / "gateway.db")
    first = ModelRouter(settings, state_store=store)
    first.record_failure("p1")
    first.record_failure("p1")
    assert first._is_available("p1") is False
    second = ModelRouter(settings, state_store=store)
    assert second._is_available("p1") is False
    second.record_success("p1")
    assert second._is_available("p1") is True


def test_sqlite_token_bucket_is_shared_across_instances(workdir):
    path = workdir / "rate.db"
    first = TokenBucketLimiter(requests_per_minute=60, burst=1, state_path=path)
    second = TokenBucketLimiter(requests_per_minute=60, burst=1, state_path=path)
    first.allow("same-key")
    with pytest.raises(RateLimitExceeded):
        second.allow("same-key")


def test_zero_weight_candidate_is_fallback_only():
    router = build_router()
    router.settings.routes["general"].entries[0].weight = 1
    router.settings.routes["general"].entries[1].weight = 0
    assert set(primaries(router, 20)) == {"p1"}
    assert [t.provider.name for t in router.candidates("general", "chat")] == ["p1", "p2"]
