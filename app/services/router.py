"""多模型路由：能力匹配 + 加权轮询 + 熔断。

路由不是"挑最强模型"，而是按 **能力声明 / 权重 / 健康状态** 决定这一跳打谁：

1. ``candidates(model, api, requires=...)``
   - 先按 api（chat / responses）过滤
   - 再按能力注册表过滤（streaming / structured_output / tool_calling）
   - 再按熔断状态过滤（连续失败达到阈值 → 冷却期跳过）
   - 剩下的按 **权重** 展开成一条池子，用每个别名自增的计数器做加权轮询选主路径
   - 返回 ``[primary, *其余]``：主路径在前，其余作为顺序降级候选
2. ``record_success / record_failure`` 由 GatewayService 在每次上游调用后回调
3. 每次决策（命中谁、谁被跳过、为什么）都留在 ``decisions`` 里，可被 Eval 回放
"""

from __future__ import annotations

import itertools
import logging
import time
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from ..config import CircuitConfig, ProviderConfig, RouteEntry, Settings
from ..core.errors import NotFoundError, UpstreamError

logger = logging.getLogger("llm_gateway.router")


@dataclass(frozen=True)
class RouteTarget:
    """一条可执行的路径：哪个别名、哪个供应商、上游哪个模型、权重多少。"""

    alias: str
    provider: ProviderConfig
    model: str
    weight: int = 1
    priority: int = 0

    @property
    def provider_name(self) -> str:
        return self.provider.name

    def describe(self) -> str:
        return f"{self.provider.name}:{self.model}"


@dataclass
class CircuitState:
    failures: int = 0
    opened_at: float | None = None


def _name(provider: str | ProviderConfig) -> str:
    return provider if isinstance(provider, str) else provider.name


class ModelRouter:
    def __init__(self, settings: Settings, circuit_config: CircuitConfig | None = None, state_store: Any | None = None) -> None:
        self.settings = settings
        self.circuit_config = circuit_config or settings.circuit
        self._circuits: dict[str, CircuitState] = {}
        self.state_store = state_store
        self._counters: dict[str, itertools.count] = {}
        self.decisions: deque[dict[str, Any]] = deque(maxlen=200)

    # ------------------------------------------------------------------ 选路
    def candidates(
        self,
        model: str,
        api: str,
        *,
        requires: Iterable[str] = (),
        request_id: str | None = None,
    ) -> list[RouteTarget]:
        route = self.settings.routes.get(model)
        if route is None:
            raise NotFoundError(
                f"模型不在网关白名单内: {model}（可用: {', '.join(sorted(self.settings.routes))}）"
            )

        requirements = tuple(dict.fromkeys(requires))
        skipped: list[dict[str, str]] = []
        eligible: list[RouteTarget] = []

        for entry in route.for_api(api):  # type: ignore[arg-type]
            provider = self.settings.provider(entry.provider)
            reason = self._capability_reason(provider, requirements)
            if reason:
                skipped.append({"provider": provider.name, "model": entry.model, "reason": reason})
                continue
            eligible.append(self._target(model, entry, provider))

        if not eligible:
            raise UpstreamError(
                f"没有满足这次请求能力的候选模型: {model}（需要 {list(requirements)}）",
                code="route_capability_mismatch",
                status_code=503,
                details={"skipped": skipped},
            )

        available = [target for target in eligible if self._is_available(target.provider.name)]
        if not available:
            # 全部熔断：宁可试一次也不要形成永久黑洞，但要留痕
            logger.warning("all circuits open for %s, allow eligible routes anyway", model)
            available = eligible
            skipped.append({"provider": "*", "model": "*", "reason": "all_circuits_open_ignored"})
        else:
            for target in eligible:
                if target not in available:
                    skipped.append(
                        {"provider": target.provider.name, "model": target.model, "reason": "circuit_open"}
                    )

        # 加权轮询：每个候选按权重重复进池子，counter 每次请求前进一格
        weighted = [target for target in available for _ in range(target.weight)] or available
        counter = self._counters.setdefault(model, itertools.count())
        offset = next(counter) % len(weighted)
        primary = weighted[offset]
        ordered = [primary, *[target for target in available if target != primary]]

        self._record_decision(request_id, model, api, ordered, skipped, requirements)
        return ordered

    def _target(self, alias: str, entry: RouteEntry, provider: ProviderConfig) -> RouteTarget:
        return RouteTarget(
            alias=alias,
            provider=provider,
            model=entry.model,
            weight=entry.weight,
            priority=entry.priority,
        )

    def _capability_reason(self, provider: ProviderConfig, requirements: tuple[str, ...]) -> str | None:
        """能力注册表：缺哪个能力就拒绝，并说清缺哪个。"""
        for capability in requirements:
            if not provider.supports(capability):
                return f"missing_capability:{capability}"
        return None

    def _record_decision(
        self,
        request_id: str | None,
        model: str,
        api: str,
        ordered: list[RouteTarget],
        skipped: list[dict[str, str]],
        requires: tuple[str, ...],
    ) -> None:
        """路由决策要能被 Eval 回放：命中谁、跳过谁、为什么。"""
        record = {
            "request_id": request_id,
            "model": model,
            "api": api,
            "requires": list(requires),
            "primary": ordered[0].describe() if ordered else None,
            "order": [target.describe() for target in ordered],
            "skipped": skipped,
            "at": round(time.time(), 3),
        }
        self.decisions.append(record)
        logger.info(
            "route_decision model=%s api=%s primary=%s skipped=%s",
            model,
            api,
            record["primary"],
            skipped,
        )

    def recent_decisions(self, limit: int = 50) -> list[dict[str, Any]]:
        return list(self.decisions)[-limit:]

    # ------------------------------------------------------------------ 熔断
    def _circuit_now(self) -> float:
        return time.time() if self.state_store is not None else time.monotonic()

    def _circuit_get(self, provider: str) -> dict[str, Any]:
        if self.state_store is not None:
            stored = self.state_store.circuit_get(provider)
            if stored is not None:
                return {"failures": int(stored["failures"]), "opened_at": stored["opened_at"]}
        state = self._circuits.get(provider)
        return {"failures": state.failures, "opened_at": state.opened_at} if state else {"failures": 0, "opened_at": None}

    def _circuit_set(self, provider: str, failures: int, opened_at: float | None) -> None:
        if self.state_store is not None:
            self.state_store.circuit_set(provider, failures, opened_at)
        self._circuits[provider] = CircuitState(failures=failures, opened_at=opened_at)

    def record_success(self, provider: str | ProviderConfig) -> None:
        """成功即清零：熔断状态是"最近连续失败"的度量，不是历史计数。"""
        self._circuit_set(_name(provider), 0, None)

    def record_failure(self, provider: str | ProviderConfig) -> None:
        name = _name(provider)
        state = self._circuit_get(name)
        failures = int(state["failures"]) + 1
        opened_at = state["opened_at"]
        if failures >= self.circuit_config.failure_threshold:
            opened_at = self._circuit_now()
            logger.warning(
                "circuit open provider=%s failures=%s cooldown=%ss",
                name,
                failures,
                self.circuit_config.cooldown_seconds,
            )
        self._circuit_set(name, failures, opened_at)

    def _is_available(self, provider: str) -> bool:
        """冷却期结束自动半开：清零失败计数，重新参与选路。"""
        state = self._circuit_get(provider)
        opened_at = state["opened_at"]
        if opened_at is None:
            return True
        if self._circuit_now() - opened_at >= self.circuit_config.cooldown_seconds:
            self._circuit_set(provider, 0, None)
            return True
        return False

    # ------------------------------------------------------------------ 运维
    def snapshot(self) -> dict[str, dict[str, Any]]:
        now = self._circuit_now()
        if self.state_store is not None:
            states = self.state_store.circuit_snapshot()
            names = list(states)
            items = {name: {"failures": states[name]["failures"], "opened_at": states[name]["opened_at"]} for name in names}
        else:
            items = {name: {"failures": state.failures, "opened_at": state.opened_at} for name, state in self._circuits.items()}
        out: dict[str, dict[str, Any]] = {}
        for name, state in items.items():
            opened_at = state["opened_at"]
            open_ = opened_at is not None and now - opened_at < self.circuit_config.cooldown_seconds
            out[name] = {
                "failures": state["failures"],
                "open": open_,
                "retry_in_seconds": (
                    round(self.circuit_config.cooldown_seconds - (now - opened_at), 1)
                    if open_ and opened_at is not None
                    else 0.0
                ),
            }
        return out

