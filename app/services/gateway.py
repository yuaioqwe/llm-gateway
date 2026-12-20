"""GatewayService：一次模型调用的全部策略。

主流程（对应 PDF 1.7 §六/§八/§九）：
    body 规范化 → 选路（能力/权重/熔断）→ 逐候选 × 逐 attempt → 出口校验 → 记账

三类终态必须清楚：
* 普通调用：拿到完整响应 → 校验结构化 → 返回 payload + gateway 元数据
* 流式：首 delta 前可重试/降级；首 delta 后只报错，绝不换模型拼接
* 内容拒答：不重试、不绕模型，直接 422
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from ..config import Settings, get_settings
from ..core.errors import GatewayError, StructuredOutputError, UpstreamError
from ..schemas import ChatCompletionRequest, PromptSelection, ResponsesRequest
from . import prompts, structured
from .router import ModelRouter, RouteTarget
from .upstream import UpstreamClient, path_for
from .usage import UsageEvent, UsageStore

logger = logging.getLogger("llm_gateway.gateway")

RequestModel = ChatCompletionRequest | ResponsesRequest
Sleeper = Callable[[float], Awaitable[Any]]
CONTENT_FILTER_REASONS = {"content_filter", "safety"}


class GatewayService:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        upstream: UpstreamClient | None = None,
        store: UsageStore | None = None,
        sleeper: Sleeper | None = None,
    ) -> None:
        self.config = settings or get_settings()
        self.store = store or UsageStore(f"{self.config.data_dir}/gateway.db")
        self.router = ModelRouter(self.config, state_store=self.store)
        self.upstream = upstream or UpstreamClient()
        self._sleep: Sleeper = sleeper or asyncio.sleep

    # ------------------------------------------------------------------ body
    def _resolve_prompt(self, selection: PromptSelection | None, rollout_key: str | None) -> PromptSelection | None:
        """按 run_id / request_id 的稳定哈希做 Prompt 金丝雀分流；显式指定的其他版本不覆盖。"""
        cfg = self.config.prompt_rollout
        if (
            selection is None
            or not cfg.enabled
            or not cfg.name
            or selection.name != cfg.name
            or not cfg.canary_version
            or cfg.canary_percent <= 0
            or selection.version != cfg.baseline_version
        ):
            return selection
        bucket = int(hashlib.sha256((rollout_key or selection.name).encode("utf-8")).hexdigest()[:8], 16) % 100
        version = cfg.canary_version if bucket < cfg.canary_percent else cfg.baseline_version
        return selection.model_copy(update={"version": version})

    def check_budget(self) -> None:
        """平台级硬预算：按账本窗口检查已花费金额；Agent 侧仍负责单任务软预算。"""
        budget = self.config.budget
        if not budget.enabled or budget.max_cost_usd is None:
            return
        spent = self.store.spend_usd(budget.window)
        if spent >= budget.max_cost_usd:
            raise GatewayError(
                f"网关预算已用尽：已用 ${spent:.4f} / 上限 ${budget.max_cost_usd:.4f}",
                error_type="budget_error",
                code="budget_exceeded",
                status_code=402,
                details={
                    "window": budget.window,
                    "spent_usd": round(spent, 6),
                    "max_cost_usd": budget.max_cost_usd,
                },
            )

    def _prepare(self, request: RequestModel, api: str, *, stream: bool, strict: bool = False, rollout_key: str | None = None):
        """渲染 Prompt（带 few-shot）并返回 (body, prompt_bundle)。"""
        output_schema = request.response_schema
        selection = self._resolve_prompt(request.prompt, rollout_key)
        if api == "chat":
            assert isinstance(request, ChatCompletionRequest)
            messages = [message.model_dump(exclude_none=True) for message in request.messages]
            prepared, bundle = prompts.build_messages(messages, selection, output_schema=output_schema)
            body: dict[str, Any] = {"messages": prepared, "stream": stream}
            for field in ("temperature", "top_p", "max_tokens", "tools", "tool_choice"):
                value = getattr(request, field)
                if value is not None:
                    body[field] = value
            # Prompt Bundle 自带的默认参数，请求显式给了就听请求的
            if bundle:
                for key, value in bundle.default_params.items():
                    body.setdefault(key, value)
            if strict:
                body["messages"] = [
                    {
                        "role": "system",
                        "content": (
                            "上一轮输出不符合 Schema。这一次只允许输出一个合法 JSON 对象，"
                            "不要解释、不要 Markdown。"
                        ),
                    },
                    *body["messages"],
                ]
            return body, bundle

        assert isinstance(request, ResponsesRequest)
        input_items: list[dict[str, Any]] = (
            [{"role": "user", "content": request.input}]
            if isinstance(request.input, str)
            else list(request.input)
        )
        bundle = None
        if selection is not None:
            system_text, bundle = prompts.render_with_bundle(selection, output_schema=output_schema)
            input_items = [{"role": "system", "content": system_text}, *input_items]
        body = {"input": input_items, "stream": stream}
        if request.instructions:
            body["instructions"] = request.instructions
        if request.max_output_tokens:
            body["max_output_tokens"] = request.max_output_tokens
        if bundle:
            for key, value in bundle.default_params.items():
                if key in ("temperature", "top_p", "max_output_tokens"):
                    body.setdefault(key, value)
        return body, bundle

    def _apply_structured(
        self, body: dict[str, Any], request: RequestModel, provider, api: str
    ) -> dict[str, Any]:
        """按供应商能力插入结构化参数；json_object 模式补一条 system 指令。"""
        schema = request.response_schema
        if not schema:
            return body
        mode = provider.structured_output_mode
        if api == "chat":
            body["response_format"] = structured.build_response_format(schema, mode=mode)
            if mode == "json_object":
                body["messages"] = [structured.schema_instruction(schema), *body.get("messages", [])]
            return body
        if mode == "json_schema":
            body["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": "gateway_response",
                    "strict": True,
                    "schema": schema,
                }
            }
        else:
            body["text"] = {"format": {"type": "json_object"}}
            body["instructions"] = (
                (body.get("instructions") or "") + "\n只返回一个合法 JSON 对象，必须符合给定 Schema。"
            ).strip()
        return body

    # ------------------------------------------------------------------ 工具
    def _required_capabilities(self, request: RequestModel, *, stream: bool) -> list[str]:
        capabilities: list[str] = []
        if stream:
            capabilities.append("streaming")
        if getattr(request, "response_schema", None):
            capabilities.append("structured_output")
        if getattr(request, "tools", None):
            capabilities.append("tool_calling")
        return capabilities

    def _backoff(self, attempt: int, retry_after: float | None = None) -> float:
        """有边界的指数退避 + 抖动（PDF §九：退避要有 jitter）。"""
        retry = self.config.retry
        if retry_after is not None:
            return min(retry_after, retry.backoff_max_seconds)
        base = min(retry.backoff_base_seconds * (2**attempt), retry.backoff_max_seconds)
        if retry.jitter_ratio <= 0:
            return base
        import random

        return max(0.0, base * (1 + random.uniform(-retry.jitter_ratio, retry.jitter_ratio)))

    def _exhausted(self, last_error: GatewayError | None) -> UpstreamError:
        if isinstance(last_error, UpstreamError) and last_error.status_code == 429:
            return UpstreamError(
                "上游持续限流，请稍后重试",
                code="upstream_rate_limited",
                status_code=429,
                retryable=False,
                retry_after=last_error.retry_after or 1.0,
            )
        return UpstreamError(
            f"主备模型均不可用: {last_error.message if last_error else 'no route'}",
            code="upstream_unavailable",
            status_code=503,
            retryable=False,
            details={"last_error": last_error.code if last_error else None},
        )

    def _start_event(self, request: RequestModel, api: str, ids: dict[str, str], bundle) -> UsageEvent:
        event = UsageEvent(
            request_id=ids["request_id"],
            alias=request.model,
            api=api,
            run_id=ids.get("run_id"),
            step_id=ids.get("step_id"),
            call_id=ids.get("call_id"),
            client_fingerprint=ids.get("client_fingerprint"),
        )
        if bundle is not None:
            event.prompt_name = bundle.name
            event.prompt_version = bundle.version
            event.prompt_hash = bundle.hash
        return event

    def _attach_route(self, event: UsageEvent, candidates: list[RouteTarget]) -> None:
        event.route_candidates = [target.describe() for target in candidates]
        if self.router.decisions:
            decision = self.router.decisions[-1]
            event.route_skipped = list(decision.get("skipped", []))
            # 拒绝原因必须持久化（PDF §五：路由要能被 Eval 回放和解释）
            self.store.record_decision(decision)

    @staticmethod
    def _check_content_filter(finish_reason: str | None) -> None:
        """内容拒答：不重试、不换模型绕过（PDF §九）。"""
        if finish_reason in CONTENT_FILTER_REASONS:
            raise GatewayError(
                "模型因安全策略拒绝回答",
                error_type="content_filter_error",
                code="content_filtered",
                status_code=422,
            )

    def _headers_for_meta(self, payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
        parsed = payload.get("gateway", {})
        return {"gateway": parsed} if parsed else {}

    # ------------------------------------------------------------------ 非流式
    async def call_json(
        self,
        request: RequestModel,
        api: str,
        request_id: str,
        *,
        run_id: str | None = None,
        step_id: str | None = None,
        client_fingerprint: str | None = None,
    ) -> dict[str, Any]:
        call_id = uuid.uuid4().hex[:12]
        ids = {
            "request_id": request_id,
            "run_id": run_id,
            "step_id": step_id,
            "call_id": call_id,
            "client_fingerprint": client_fingerprint,
        }
        body, bundle = self._prepare(request, api, stream=False, rollout_key=run_id or request_id)
        event = self._start_event(request, api, ids, bundle)

        try:
            self.check_budget()
            strict_retries = 1 if request.response_schema else 0
            while True:
                try:
                    payload, parsed = await self._call_candidates(request, api, request_id, body, event)
                    event.finish()
                    meta = event.to_meta().model_dump()
                    if parsed is not None:
                        meta["parsed"] = parsed
                    return {**payload, "gateway": meta}
                except StructuredOutputError:
                    if strict_retries <= 0:
                        raise
                    strict_retries -= 1
                    logger.warning(
                        "structured output invalid, retry with strict hint request_id=%s", request_id
                    )
                    body, _ = self._prepare(request, api, stream=False, strict=True, rollout_key=run_id or request_id)
        except GatewayError as exc:
            event.status = "failed"
            event.error_code = exc.code
            event.http_status = exc.status_code
            raise
        finally:
            event.finish()
            self.store.record_call(event.to_record())

    async def _call_candidates(
        self,
        request: RequestModel,
        api: str,
        request_id: str,
        body: dict[str, Any],
        event: UsageEvent,
    ) -> tuple[dict[str, Any], Any]:
        last_error: GatewayError | None = None
        candidates = self.router.candidates(
            request.model,
            api,
            requires=self._required_capabilities(request, stream=False),
            request_id=request_id,
        )
        self._attach_route(event, candidates)
        retry = self.config.retry

        for route_index, target in enumerate(candidates):
            has_next = route_index + 1 < len(candidates)
            upstream_body = self._apply_structured(
                {**body, "model": target.model, "stream": False}, request, target.provider, api
            )
            for attempt in range(retry.max_attempts_per_route):
                event.attempts += 1
                meta: dict[str, Any] = {}
                try:
                    result = await self.upstream.request_json(
                        target.provider, path_for(api), upstream_body, request_id, meta=meta
                    )
                except UpstreamError as exc:
                    last_error = exc
                    self.router.record_failure(target.provider)
                    logger.warning(
                        "upstream error provider=%s model=%s attempt=%s/%s code=%s retryable=%s",
                        target.provider.name,
                        target.model,
                        attempt + 1,
                        retry.max_attempts_per_route,
                        exc.code,
                        exc.retryable,
                    )
                    if not exc.retryable:
                        raise
                    if exc.kind == "connect" and has_next and retry.failover_on_connect_error:
                        break
                    if attempt + 1 < retry.max_attempts_per_route:
                        await self._sleep(self._backoff(attempt, exc.retry_after))
                        continue
                    break
                else:
                    self.router.record_success(target.provider)
                    event.provider = target.provider.name
                    event.provider_model = target.model
                    event.resolved_model = target.model
                    event.provider_request_id = meta.get("provider_request_id")
                    event.http_status = meta.get("http_status", 200)
                    self._add_usage(event, target.provider, result)
                    event.finish_reason = _finish_reason(result, api)
                    self._check_content_filter(event.finish_reason)
                    event.fallback = route_index > 0

                    if request.response_schema:
                        parsed = structured.parse_structured(result, request.response_schema, api)
                        event.structured_ok = True
                        return result, parsed
                    return result, None

        raise self._exhausted(last_error)

    # ------------------------------------------------------------------ 流式
    async def stream(
        self,
        request: RequestModel,
        api: str,
        request_id: str,
        *,
        run_id: str | None = None,
        step_id: str | None = None,
        client_fingerprint: str | None = None,
    ) -> AsyncIterator[str]:
        call_id = uuid.uuid4().hex[:12]
        ids = {
            "request_id": request_id,
            "run_id": run_id,
            "step_id": step_id,
            "call_id": call_id,
            "client_fingerprint": client_fingerprint,
        }
        body, bundle = self._prepare(request, api, stream=True, rollout_key=run_id or request_id)
        event = self._start_event(request, api, ids, bundle)
        event.stream = True
        collector = structured.StructuredStreamCollector() if request.response_schema else None

        try:
            self.check_budget()
            candidates = self.router.candidates(
                request.model,
                api,
                requires=self._required_capabilities(request, stream=True),
                request_id=request_id,
            )
            self._attach_route(event, candidates)
            retry = self.config.retry
            last_error: GatewayError | None = None

            for route_index, target in enumerate(candidates):
                has_next = route_index + 1 < len(candidates)
                upstream_body = self._apply_structured(
                    {**body, "model": target.model, "stream": True}, request, target.provider, api
                )
                if api == "chat" and target.provider.supports_stream_usage:
                    upstream_body["stream_options"] = {"include_usage": True}

                for attempt in range(retry.max_attempts_per_route):
                    event.attempts += 1
                    produced = False
                    meta: dict[str, Any] = {}
                    try:
                        async for chunk in self.upstream.open_stream(
                            target.provider, path_for(api), upstream_body, request_id, meta=meta
                        ):
                            produced = True
                            self._inspect_chunk(chunk, event, collector, target)
                            yield chunk
                    except UpstreamError as exc:
                        last_error = exc
                        self.router.record_failure(target.provider)
                        if produced:
                            logger.warning(
                                "stream interrupted provider=%s code=%s",
                                target.provider.name,
                                exc.code,
                            )
                            event.status = "failed"
                            event.error_code = "stream_interrupted"
                            yield _sse_error(exc)
                            return
                        if not exc.retryable:
                            raise
                        if exc.kind == "connect" and has_next and retry.failover_on_connect_error:
                            break
                        if attempt + 1 < retry.max_attempts_per_route:
                            await self._sleep(self._backoff(attempt, exc.retry_after))
                            continue
                        break
                    else:
                        self.router.record_success(target.provider)
                        event.provider = target.provider.name
                        event.provider_model = target.model
                        event.resolved_model = target.model
                        event.provider_request_id = meta.get("provider_request_id")
                        event.fallback = route_index > 0
                        self._check_content_filter(event.finish_reason)

                        if collector is not None and request.response_schema:
                            # 流结束后做最终校验：中途的 JSON 片段无法校验
                            try:
                                parsed = collector.parse(request.response_schema)
                            except StructuredOutputError as exc:
                                event.structured_ok = False
                                event.status = "failed"
                                event.error_code = exc.code
                                yield _sse_error(exc)
                                return
                            event.structured_ok = True
                            yield _sse_meta(event, parsed=parsed)
                        else:
                            yield _sse_meta(event)
                        return

            raise self._exhausted(last_error)
        except GatewayError as exc:
            event.status = "failed"
            event.error_code = exc.code
            event.http_status = exc.status_code
            raise
        finally:
            event.finish()
            self.store.record_call(event.to_record())

    def _inspect_chunk(
        self,
        chunk: str,
        event: UsageEvent,
        collector: structured.StructuredStreamCollector | None,
        target: RouteTarget,
    ) -> None:
        """从 SSE 文本里捡：首个业务 delta（TTFT）、usage、finish_reason。"""
        for line in chunk.splitlines():
            if not line.startswith("data: "):
                continue
            payload = line[6:].strip()
            if payload == "[DONE]":
                continue
            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                continue

            if data.get("usage"):
                event.provider = event.provider or target.provider.name
                event.provider_model = event.provider_model or target.model
                self._add_usage(event, target.provider, data)

            delta = _delta_text(data)
            if delta:
                event.mark_first_token()
                if collector is not None:
                    collector.feed(delta)

            reason = _finish_reason(data, "chat")
            if reason:
                event.finish_reason = reason

    def _add_usage(self, event: UsageEvent, provider, payload: dict[str, Any]) -> None:
        from .usage import usage_from_payload

        input_tokens, output_tokens, cached_tokens, reasoning_tokens = usage_from_payload(payload)
        event.usage.input_tokens += input_tokens
        event.usage.output_tokens += output_tokens
        event.usage.cached_tokens += cached_tokens
        event.usage.reasoning_tokens += reasoning_tokens
        event.cost_usd += (
            input_tokens / 1_000_000 * provider.input_price_per_1m
            + output_tokens / 1_000_000 * provider.output_price_per_1m
        )


# ---------------------------------------------------------------------- helpers
def _finish_reason(payload: dict[str, Any], api: str) -> str | None:
    if api == "chat":
        choices = payload.get("choices") or []
        if choices:
            return choices[0].get("finish_reason")
        return None
    if payload.get("status") in ("completed", "incomplete"):
        details = payload.get("incomplete_details") or {}
        return details.get("reason") or payload.get("status")
    return payload.get("status")


def _delta_text(payload: dict[str, Any]) -> str | None:
    """兼容 chat.completions 的 delta 与 responses 的 output_text.delta。"""
    if payload.get("type") == "response.output_text.delta":
        return payload.get("delta")
    choices = payload.get("choices") or []
    if choices:
        delta = choices[0].get("delta") or {}
        return delta.get("content")
    return None


def _sse_error(error: GatewayError) -> str:
    from ..core.errors import error_payload

    return f"data: {json.dumps(error_payload(error), ensure_ascii=False)}\n\n"


def _sse_meta(event: UsageEvent, *, parsed: Any = None) -> str:
    meta = event.to_meta().model_dump()
    if parsed is not None:
        meta["parsed"] = parsed
    return f"data: {json.dumps({'gateway': meta}, ensure_ascii=False)}\n\n"


# 单例：api 层依赖它，测试可替换
_service: GatewayService | None = None


def get_service() -> GatewayService:
    global _service
    if _service is None:
        _service = GatewayService()
    return _service


def set_service(service: GatewayService | None) -> None:
    global _service
    _service = service








