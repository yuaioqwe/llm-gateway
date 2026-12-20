"""限流：按调用方（API Key 或来源 IP）做令牌桶。

为什么用令牌桶而不是固定窗口：突发流量要么被整段拒绝，要么被整齐放行，
令牌桶能同时表达"平均速率"和"允许的突发量"。
"""

from __future__ import annotations

import asyncio
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import Request

from .errors import GatewayError, RateLimitExceeded
from .security import bearer_token, mask_secret


@dataclass
class _Bucket:
    tokens: float
    updated_at: float = field(default_factory=time.monotonic)


class TokenBucketLimiter:
    """令牌桶：默认内存；传 state_path 时用 SQLite 共享，多进程/多 worker 一致。"""

    def __init__(
        self,
        *,
        requests_per_minute: int,
        burst: int,
        enabled: bool = True,
        state_path: str | Path | None = None,
    ) -> None:
        self.enabled = enabled
        self.rate_per_second = max(requests_per_minute, 1) / 60.0
        self.capacity = float(max(burst, 1))
        self._buckets: dict[str, _Bucket] = {}
        self.state_path = Path(state_path) if state_path else None
        if self.state_path is not None:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            conn = self._connect()
            try:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS rate_buckets (key TEXT PRIMARY KEY, tokens REAL NOT NULL, updated_at REAL NOT NULL)"
                )
                conn.commit()
            finally:
                conn.close()

    def _connect(self) -> sqlite3.Connection:
        assert self.state_path is not None
        conn = sqlite3.connect(self.state_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _refill(self, bucket: _Bucket, now: float) -> None:
        elapsed = max(0.0, now - bucket.updated_at)
        bucket.tokens = min(self.capacity, bucket.tokens + elapsed * self.rate_per_second)
        bucket.updated_at = now

    def allow(self, key: str, *, now: float | None = None) -> None:
        """扣一个令牌；不够就抛 429（带 Retry-After）。"""
        if not self.enabled:
            return
        if self.state_path is not None:
            self._allow_shared(key, now)
            return
        now = now if now is not None else time.monotonic()
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = _Bucket(tokens=self.capacity, updated_at=now)
            self._buckets[key] = bucket
        self._refill(bucket, now)
        if bucket.tokens >= 1.0:
            bucket.tokens -= 1.0
            return
        deficit = 1.0 - bucket.tokens
        raise RateLimitExceeded(retry_after=max(1.0, deficit / self.rate_per_second))

    def _allow_shared(self, key: str, now: float | None) -> None:
        now = now if now is not None else time.time()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT tokens, updated_at FROM rate_buckets WHERE key = ?", (key,)).fetchone()
            bucket = (
                _Bucket(tokens=float(row["tokens"]), updated_at=float(row["updated_at"]))
                if row is not None
                else _Bucket(tokens=self.capacity, updated_at=now)
            )
            self._refill(bucket, now)
            if bucket.tokens >= 1.0:
                bucket.tokens -= 1.0
                conn.execute(
                    "INSERT OR REPLACE INTO rate_buckets (key, tokens, updated_at) VALUES (?, ?, ?)",
                    (key, bucket.tokens, bucket.updated_at),
                )
                conn.commit()
                return
            conn.execute(
                "INSERT OR REPLACE INTO rate_buckets (key, tokens, updated_at) VALUES (?, ?, ?)",
                (key, bucket.tokens, bucket.updated_at),
            )
            conn.commit()
            deficit = 1.0 - bucket.tokens
            raise RateLimitExceeded(retry_after=max(1.0, deficit / self.rate_per_second))
        finally:
            conn.close()


class RateLimitGuard:
    """FastAPI 依赖：调用方身份优先用 API Key，其次用客户端 IP。"""

    def __init__(self, limiter: TokenBucketLimiter) -> None:
        self.limiter = limiter

    async def __call__(self, request: Request) -> None:
        token = bearer_token(request)
        client_host = request.client.host if request.client else "unknown"
        key = f"key:{mask_secret(token)}" if token else f"ip:{client_host}"
        self.limiter.allow(key)



class ConcurrencyLimiter:
    """在途并发上限（PDF §九：并发限制比 QPS 更重要）。

    QPS 限制的是"每秒进来多少"，并发限制的是"同时挂着多少"——
    后者才真正保护上游和本进程的线程/连接池。
    """

    def __init__(self, limit: int, queue_timeout_seconds: float = 5.0) -> None:
        self.limit = max(1, limit)
        self.queue_timeout_seconds = max(0.0, queue_timeout_seconds)
        self._semaphore = asyncio.Semaphore(self.limit)
        self.in_flight = 0

    def _too_busy(self) -> GatewayError:
        return GatewayError(
            "网关并发已满，请稍后重试",
            error_type="rate_limit_error",
            code="concurrency_exceeded",
            status_code=429,
            retry_after=1.0,
        )

    async def __aenter__(self) -> ConcurrencyLimiter:
        if self.queue_timeout_seconds <= 0:
            # 不排队：拿不到槽位立刻拒绝，避免请求在进程里越堆越多
            if self._semaphore.locked():
                raise self._too_busy()
            await self._semaphore.acquire()
        else:
            try:
                await asyncio.wait_for(self._semaphore.acquire(), timeout=self.queue_timeout_seconds)
            except TimeoutError as exc:
                raise self._too_busy() from exc
        self.in_flight += 1
        return self

    async def __aexit__(self, *exc_info) -> None:
        self.in_flight = max(0, self.in_flight - 1)
        self._semaphore.release()


