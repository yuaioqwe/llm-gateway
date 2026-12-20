"""配置：provider、路由、重试、限流、鉴权。

优先级：环境变量 < GATEWAY_CONFIG 指定的 JSON 文件 < 调用方显式传入。
Provider 只保存 **api_key_env（变量名）**，真正的密钥在加载时读进 SecretStr，
既不会出现在日志里，也不会出现在 /v1/models 之类的运维接口里。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr

ApiName = Literal["chat", "responses"]


class ProviderConfig(BaseModel):
    """一个上游供应商（一个 base_url + 一把 key + 一套超时/价格）。"""

    model_config = ConfigDict(extra="forbid")

    name: str
    base_url: str
    api_key_env: str = ""
    api_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    extra_headers: dict[str, str] = Field(default_factory=dict)
    timeout_seconds: float = 60.0
    connect_timeout_seconds: float = 5.0
    input_price_per_1m: float = 0.0
    output_price_per_1m: float = 0.0
    supports_stream_usage: bool = True
    # 结构化输出能力：json_schema（原生严格模式）或 json_object（只保证是 JSON）
    structured_output_mode: Literal["json_schema", "json_object"] = "json_object"
    # --- 能力注册表：Router 按能力匹配，而不是按模型名猜 ---
    supports_streaming: bool = True
    supports_structured_output: bool = True
    supports_tool_calling: bool = True

    def supports(self, capability: str) -> bool:
        return bool(getattr(self, f"supports_{capability}", False))

    def resolve_secret(self) -> ProviderConfig:
        """从环境变量里取密钥（只存 SecretStr，不落日志）。"""
        if self.api_key_env and not self.api_key.get_secret_value():
            object.__setattr__(self, "api_key", SecretStr(os.getenv(self.api_key_env, "")))
        return self

    @property
    def host(self) -> str:
        return self.base_url.split("://", 1)[-1].split("/", 1)[0]


class RouteEntry(BaseModel):
    """一条可被选中的路径：某供应商的某个模型，支持哪些 API。"""

    model_config = ConfigDict(extra="forbid")

    provider: str
    model: str
    apis: list[ApiName] = Field(default_factory=lambda: ["chat", "responses"])
    priority: int = 0
    # 加权轮询权重：同一别名下按权重分配主路径；0 表示只做降级候选
    weight: int = Field(default=1, ge=0, le=100)


class RouteConfig(BaseModel):
    """平台别名 → 候选路径（按 priority 从小到大尝试）。"""

    model_config = ConfigDict(extra="forbid")

    alias: str
    entries: list[RouteEntry]

    def for_api(self, api: ApiName) -> list[RouteEntry]:
        entries = [entry for entry in self.entries if api in entry.apis]
        return sorted(entries, key=lambda entry: entry.priority)


class RetryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_attempts_per_route: int = 2
    backoff_base_seconds: float = 0.2
    backoff_max_seconds: float = 2.0
    jitter_ratio: float = 0.1
    failover_on_connect_error: bool = True


class LimitsConfig(BaseModel):
    """资源边界：并发比 QPS 更重要（PDF §九）。"""

    model_config = ConfigDict(extra="forbid")

    max_concurrency: int = Field(default=16, ge=1)
    queue_timeout_seconds: float = Field(default=5.0, ge=0)
    idempotency_ttl_seconds: float = Field(default=600.0, ge=0)


class CircuitConfig(BaseModel):
    """熔断参数：连续失败达到阈值后打开，冷却期结束自动半开。"""

    model_config = ConfigDict(extra="forbid")

    failure_threshold: int = Field(default=3, ge=1)
    cooldown_seconds: float = Field(default=15.0, gt=0)


class RateLimitConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    requests_per_minute: int = 60
    burst: int = 10


class SecurityConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    require_auth: bool = False
    api_keys: list[SecretStr] = Field(default_factory=list)




class PromptRolloutConfig(BaseModel):
    """Prompt 灰度：调用方请求基线版本时，按 run_id/request_id 稳定分流到金丝雀版本。"""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    name: str | None = None
    baseline_version: str = "v1"
    canary_version: str | None = None
    canary_percent: int = Field(default=0, ge=0, le=100)


class BudgetConfig(BaseModel):
    """网关侧平台级预算上限：跨 Agent、跨模型统一口径的硬护栏。"""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    max_cost_usd: float | None = Field(default=None, gt=0)
    window: Literal["total", "day"] = "total"

class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    providers: dict[str, ProviderConfig]
    routes: dict[str, RouteConfig]
    retry: RetryConfig = Field(default_factory=RetryConfig)
    circuit: CircuitConfig = Field(default_factory=CircuitConfig)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    rate_limit: RateLimitConfig = Field(default_factory=RateLimitConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    prompt_rollout: PromptRolloutConfig = Field(default_factory=PromptRolloutConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    default_alias: str = "general"
    data_dir: str = "data"

    def provider(self, name: str) -> ProviderConfig:
        provider = self.providers.get(name)
        if provider is None:  # 配置错误要在启动期就暴露
            raise KeyError(f"provider 未配置: {name}")
        return provider

    def resolve_secrets(self) -> Settings:
        for provider in self.providers.values():
            provider.resolve_secret()
        return self

    def safe_dump(self) -> dict:
        """给 /v1/models 与日志用：只暴露域名与变量名。"""
        return {
            "providers": {
                name: {
                    "base_url": provider.base_url,
                    "host": provider.host,
                    "api_key_env": provider.api_key_env,
                    "has_key": bool(provider.api_key.get_secret_value()),
                }
                for name, provider in self.providers.items()
            },
            "routes": {
                alias: [
                    {
                        "provider": entry.provider,
                        "model": entry.model,
                        "priority": entry.priority,
                        "weight": entry.weight,
                    }
                    for entry in route.entries
                ]
                for alias, route in self.routes.items()
            },
            "retry": self.retry.model_dump(),
            "rate_limit": self.rate_limit.model_dump(),
            "security": {"require_auth": self.security.require_auth, "keys": len(self.security.api_keys)},
            "prompt_rollout": self.prompt_rollout.model_dump(),
            "budget": self.budget.model_dump(),
            "circuit": self.circuit.model_dump(),
            "limits": self.limits.model_dump(),
        }


def _default_settings() -> Settings:
    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    primary_model = os.getenv("PRIMARY_MODEL", "deepseek-chat")
    backup_model = os.getenv("BACKUP_MODEL", primary_model)
    return Settings(
        providers={
            "deepseek": ProviderConfig(
                name="deepseek",
                base_url=base_url,
                api_key_env="DEEPSEEK_API_KEY",
                input_price_per_1m=0.27,
                output_price_per_1m=1.10,
                structured_output_mode="json_object",
            ),
            "deepseek-backup": ProviderConfig(
                name="deepseek-backup",
                base_url=os.getenv("BACKUP_BASE_URL", base_url),
                api_key_env="DEEPSEEK_BACKUP_API_KEY",
                input_price_per_1m=0.27,
                output_price_per_1m=1.10,
                structured_output_mode="json_object",
            ),
        },
        routes={
            "general": RouteConfig(
                alias="general",
                entries=[
                    RouteEntry(provider="deepseek", model=primary_model, priority=0, weight=3),
                    RouteEntry(provider="deepseek-backup", model=backup_model, priority=1, weight=1),
                ],
            ),
            "cheap": RouteConfig(
                alias="cheap",
                entries=[RouteEntry(provider="deepseek", model=backup_model, priority=0)],
            ),
        },
        retry=RetryConfig(
            max_attempts_per_route=int(os.getenv("GATEWAY_MAX_ATTEMPTS", "2")),
        ),
        circuit=CircuitConfig(
            failure_threshold=int(os.getenv("GATEWAY_CIRCUIT_THRESHOLD", "3")),
            cooldown_seconds=float(os.getenv("GATEWAY_CIRCUIT_COOLDOWN", "15")),
        ),
        limits=LimitsConfig(
            max_concurrency=int(os.getenv("GATEWAY_MAX_CONCURRENCY", "16")),
            queue_timeout_seconds=float(os.getenv("GATEWAY_QUEUE_TIMEOUT", "5")),
            idempotency_ttl_seconds=float(os.getenv("GATEWAY_IDEMPOTENCY_TTL", "600")),
        ),
        rate_limit=RateLimitConfig(
            enabled=os.getenv("GATEWAY_RATE_LIMIT_ENABLED", "0") == "1",
            requests_per_minute=int(os.getenv("GATEWAY_RATE_LIMIT_RPM", "60")),
            burst=int(os.getenv("GATEWAY_RATE_LIMIT_BURST", "10")),
        ),
        security=SecurityConfig(
            require_auth=bool(os.getenv("GATEWAY_API_KEYS")),
            api_keys=[
                SecretStr(value.strip())
                for value in os.getenv("GATEWAY_API_KEYS", "").split(",")
                if value.strip()
            ],
        ),
        prompt_rollout=PromptRolloutConfig(
            enabled=os.getenv("GATEWAY_PROMPT_ROLLOUT", "0") == "1",
            name=os.getenv("GATEWAY_PROMPT_ROLLOUT_NAME") or None,
            baseline_version=os.getenv("GATEWAY_PROMPT_BASELINE", "v1"),
            canary_version=os.getenv("GATEWAY_PROMPT_CANARY") or None,
            canary_percent=int(os.getenv("GATEWAY_PROMPT_CANARY_PERCENT", "0")),
        ),
        budget=BudgetConfig(
            enabled=os.getenv("GATEWAY_BUDGET_ENABLED", "0") == "1",
            max_cost_usd=(
                float(os.getenv("GATEWAY_BUDGET_USD", "0"))
                if float(os.getenv("GATEWAY_BUDGET_USD", "0")) > 0
                else None
            ),
            window="day" if os.getenv("GATEWAY_BUDGET_WINDOW", "total") == "day" else "total",
        ),
        data_dir=os.getenv("GATEWAY_DATA_DIR", "data"),
    )


def load_settings(path: str | Path | None = None) -> Settings:
    """读取配置：GATEWAY_CONFIG 指向 .yaml/.yml/.json 时整体覆盖，否则用环境变量。

    YAML 里 provider 只写 ``api_key_env``，真正的密钥仍然从环境变量读，
    配置文件因此可以进版本库。
    """
    config_path = Path(path or os.getenv("GATEWAY_CONFIG", "") or "")
    if str(config_path) and config_path.is_file():
        raw_text = config_path.read_text(encoding="utf-8")
        if config_path.suffix.lower() in (".yaml", ".yml"):
            import yaml

            raw = yaml.safe_load(raw_text) or {}
        else:
            raw = json.loads(raw_text)
        return Settings(**raw).resolve_secrets()
    return _default_settings().resolve_secrets()


SETTINGS: Settings = load_settings()


def get_settings() -> Settings:
    return SETTINGS


