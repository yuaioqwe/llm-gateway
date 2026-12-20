"""入口/出口协议。返回体 = 上游 OpenAI 兼容 payload + `gateway` 元数据。

PDF 1.7 §三/§四要求：requested_model 与 resolved_model 必须同时保留，
且 OpenAI 兼容只是外部接口，内部用领域模型。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_MESSAGES = 200
MAX_CONTENT_CHARS = 60_000
MAX_VARIABLES = 32


class PromptSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=64)
    version: str = Field(min_length=1, max_length=32)
    variables: dict[str, Any] = Field(default_factory=dict, max_length=MAX_VARIABLES)


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = Field(default=None, max_length=MAX_CONTENT_CHARS)
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None

    @model_validator(mode="after")
    def check_content(self) -> ChatMessage:
        if not self.content and not self.tool_calls:
            raise ValueError(f"role={self.role} 的消息需要非空 content")
        return self


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1, max_length=64)
    messages: list[ChatMessage] = Field(min_length=1, max_length=MAX_MESSAGES)
    stream: bool = False
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    max_tokens: int | None = Field(default=None, gt=0)
    response_format: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    # --- OpenAI 兼容字段：显式声明「接受但不转发给上游」 ---
    # 设计取舍：仍然 extra="forbid"（保留拒绝权），但把 pi / Codex / OpenAI SDK
    # 这类客户端会带的字段逐个列出；上游 body 由 _prepare 显式构造，不会透传。
    stream_options: dict[str, Any] | None = None
    thinking: dict[str, Any] | None = None
    parallel_tool_calls: bool | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    stop: str | list[str] | None = None
    user: str | None = None
    store: bool | None = None
    metadata: dict[str, Any] | None = None
    max_completion_tokens: int | None = None
    prompt_cache_key: str | None = None
    reasoning_effort: str | None = None
    service_tier: str | None = None
    logprobs: bool | None = None
    top_logprobs: int | None = None
    logit_bias: dict[str, float] | None = None
    n: int | None = None
    seed: int | None = None
    verbosity: str | None = None
    modalities: list[str] | None = None
    prediction: dict[str, Any] | None = None
    web_search_options: dict[str, Any] | None = None
    # --- 平台扩展 ---
    prompt: PromptSelection | None = None
    response_schema: dict[str, Any] | None = None
    # 请求发出去之前就回放的灰度标签（只进账本，不影响路由）
    labels: dict[str, str] | None = None

    @model_validator(mode="after")
    def check_stream_schema(self) -> ChatCompletionRequest:
        return self


class ResponsesRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1, max_length=64)
    input: str | list[dict[str, Any]]
    instructions: str | None = None
    stream: bool = False
    max_output_tokens: int | None = Field(default=None, gt=0)
    prompt: PromptSelection | None = None
    response_schema: dict[str, Any] | None = None
    labels: dict[str, str] | None = None


class UsageNumbers(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


class GatewayMeta(BaseModel):
    """一次调用的可解释元数据：谁被请求、谁真的执行、花了多少、慢在哪。"""

    request_id: str
    run_id: str | None = None
    step_id: str | None = None
    call_id: str | None = None

    requested_model: str
    resolved_model: str
    provider: str
    provider_model: str
    provider_request_id: str | None = None

    prompt_name: str | None = None
    prompt_version: str | None = None
    prompt_hash: str | None = None

    attempts: int = 1
    fallback: bool = False
    finish_reason: str | None = None
    content_filtered: bool = False

    usage: UsageNumbers = Field(default_factory=UsageNumbers)
    cost_usd: float = 0.0
    ttft_ms: int | None = None
    generation_ms: int | None = None
    latency_ms: int = 0

    route_candidates: list[str] = Field(default_factory=list)
    route_skipped: list[dict[str, str]] = Field(default_factory=list)


class CallRecord(BaseModel):
    """账本一行（SQLite `calls` 表）。不含任何 Prompt / 消息正文。"""

    request_id: str
    created_at: str
    api: str
    status: Literal["success", "failed"] = "success"

    run_id: str | None = None
    step_id: str | None = None
    call_id: str | None = None
    client_fingerprint: str | None = None

    requested_model: str
    resolved_model: str | None = None
    provider: str | None = None
    provider_model: str | None = None
    provider_request_id: str | None = None

    prompt_name: str | None = None
    prompt_version: str | None = None
    prompt_hash: str | None = None

    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0

    ttft_ms: int | None = None
    generation_ms: int | None = None
    latency_ms: int = 0

    attempts: int = 0
    fallback: bool = False
    stream: bool = False
    finish_reason: str | None = None
    structured_ok: bool | None = None

    error_code: str | None = None
    http_status: int | None = None
    route_candidates: list[str] = Field(default_factory=list)
    route_skipped: list[dict[str, str]] = Field(default_factory=list)
