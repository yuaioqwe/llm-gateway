"""公共夹具：假上游（httpx.MockTransport）+ 隔离的配置与账本。"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# 这台机器的 %TEMP%\pytest-of-* 权限异常，自己管理临时目录
TMP_ROOT = ROOT / ".pytest_tmp"
TMP_ROOT.mkdir(exist_ok=True)


@pytest.fixture
def workdir():
    path = Path(tempfile.mkdtemp(prefix="case-", dir=TMP_ROOT))
    yield path
    shutil.rmtree(path, ignore_errors=True)

# 假密钥：故意不用 sk- 前缀，避免被真实的密钥扫描/脱敏规则命中
os.environ.setdefault("P1_KEY", "test-key-p1")
os.environ.setdefault("P2_KEY", "test-key-p2")

from app.config import (  # noqa: E402
    CircuitConfig,
    ProviderConfig,
    RateLimitConfig,
    RetryConfig,
    RouteConfig,
    RouteEntry,
    SecurityConfig,
    Settings,
)
from app.services.gateway import GatewayService  # noqa: E402
from app.services.upstream import UpstreamClient  # noqa: E402
from app.services.usage import UsageStore  # noqa: E402


def make_settings(tmp_path: Path | None = None, **overrides) -> Settings:
    settings = Settings(
        providers={
            "p1": ProviderConfig(
                name="p1",
                base_url="https://p1.test",
                api_key_env="P1_KEY",
                input_price_per_1m=1.0,
                output_price_per_1m=2.0,
            ),
            "p2": ProviderConfig(
                name="p2",
                base_url="https://p2.test",
                api_key_env="P2_KEY",
                input_price_per_1m=1.0,
                output_price_per_1m=2.0,
            ),
        },
        routes={
            "general": RouteConfig(
                alias="general",
                entries=[
                    RouteEntry(provider="p1", model="model-a", priority=0),
                    RouteEntry(provider="p2", model="model-b", priority=1),
                ],
            )
        },
        retry=RetryConfig(
            max_attempts_per_route=2,
            backoff_base_seconds=0.0,
            backoff_max_seconds=1.0,  # 测试里让 Retry-After 上限可观测
            jitter_ratio=0.0,
        ),
        circuit=CircuitConfig(failure_threshold=2, cooldown_seconds=30.0),
        rate_limit=RateLimitConfig(enabled=False),
        security=SecurityConfig(),
        data_dir=str(tmp_path or Path("data")),
    )
    for key, value in overrides.items():
        setattr(settings, key, value)
    return settings.resolve_secrets()


def chat_payload(**overrides) -> dict:
    payload = {"model": "general", "messages": [{"role": "user", "content": "你好"}]}
    payload.update(overrides)
    return payload


class FakeUpstream:
    """按顺序返回预置响应，并记录每次请求（URL / headers / body）。"""

    def __init__(self, responses: list) -> None:
        self.responses = list(responses)
        self.requests: list[dict] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        self.requests.append(
            {
                "url": str(request.url),
                "headers": dict(request.headers),
                "body": body,
            }
        )
        item = self.responses.pop(0) if self.responses else httpx.Response(200, json=_chat_ok())
        if isinstance(item, Exception):
            raise item
        return item


def _chat_ok(content: str = "pong", *, prompt_tokens: int = 10, completion_tokens: int = 5) -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": "model-a",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {"cached_tokens": 2},
        },
    }


def chat_ok(**kwargs) -> httpx.Response:
    return httpx.Response(200, json=_chat_ok(**kwargs))


@pytest.fixture
def build_service(workdir):
    """返回一个工厂：给定假响应序列 → 组装好的 GatewayService。"""

    created: list[GatewayService] = []

    def _build(responses: list, *, sleeper=None, **settings_overrides) -> tuple[GatewayService, FakeUpstream]:
        settings = make_settings(workdir, **settings_overrides)
        fake = FakeUpstream(responses)
        client = httpx.AsyncClient(transport=httpx.MockTransport(fake.handler))
        store = UsageStore(workdir / "gateway.db")
        service = GatewayService(
            settings,
            upstream=UpstreamClient(client),
            store=store,
            sleeper=sleeper or _no_sleep,
        )
        created.append(service)
        return service, fake

    yield _build


async def _no_sleep(_: float) -> None:
    return None


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as test_client:
        yield test_client




