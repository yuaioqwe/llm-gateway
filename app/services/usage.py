"""用量账本：SQLite 持久化（PDF 1.7 §八/§十三）。

一张 `calls` 表记每次上游调用，一张 `route_decisions` 表记路由决策（含拒绝原因），
一张 `idempotency` 表做请求去重。默认只存元数据，不存 Prompt / 消息正文。
"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..schemas import CallRecord, GatewayMeta, UsageNumbers

DDL = """
CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    request_id TEXT, run_id TEXT, step_id TEXT, call_id TEXT,
    client_fingerprint TEXT, api TEXT,
    requested_model TEXT, resolved_model TEXT,
    provider TEXT, provider_model TEXT, provider_request_id TEXT,
    prompt_name TEXT, prompt_version TEXT, prompt_hash TEXT,
    input_tokens INTEGER DEFAULT 0, output_tokens INTEGER DEFAULT 0,
    cached_tokens INTEGER DEFAULT 0, reasoning_tokens INTEGER DEFAULT 0,
    cost_usd REAL DEFAULT 0,
    ttft_ms INTEGER, generation_ms INTEGER, latency_ms INTEGER DEFAULT 0,
    attempts INTEGER DEFAULT 0, fallback INTEGER DEFAULT 0, stream INTEGER DEFAULT 0,
    finish_reason TEXT, structured_ok INTEGER,
    status TEXT, error_code TEXT, http_status INTEGER,
    route_candidates TEXT, route_skipped TEXT
);
CREATE INDEX IF NOT EXISTS idx_calls_request ON calls(request_id);
CREATE INDEX IF NOT EXISTS idx_calls_created ON calls(created_at);

CREATE TABLE IF NOT EXISTS route_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    request_id TEXT, model TEXT, api TEXT, requires TEXT,
    primary_target TEXT, order_json TEXT, skipped_json TEXT
);

CREATE TABLE IF NOT EXISTS idempotency (
    key TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    response TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS idempotency_locks (
    key TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS circuits (
    provider TEXT PRIMARY KEY,
    failures INTEGER NOT NULL DEFAULT 0,
    opened_at REAL
);

CREATE TABLE IF NOT EXISTS stream_runs (
    stream_id TEXT PRIMARY KEY,
    request_id TEXT,
    created_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL DEFAULT 'running'
);

CREATE TABLE IF NOT EXISTS stream_events (
    stream_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    event_id TEXT NOT NULL,
    frame TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (stream_id, seq)
);
"""

_TEXT_COLUMNS = {"route_candidates", "route_skipped"}


def usage_from_payload(payload: dict[str, Any]) -> tuple[int, int, int, int]:
    """从 chat/completions 或 responses 的返回体里取 (输入, 输出, 缓存, 推理)。"""
    usage = payload.get("usage") or {}
    input_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    output_tokens = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    cached_tokens = int(details.get("cached_tokens") or usage.get("cached_tokens") or 0)
    reasoning_tokens = int(details.get("reasoning_tokens") or usage.get("reasoning_tokens") or 0)
    return input_tokens, output_tokens, cached_tokens, reasoning_tokens


def cost_for(provider, input_tokens: int, output_tokens: int) -> float:
    """按 provider 的 USD / 1M token 单价折算。"""
    return (
        input_tokens / 1_000_000 * provider.input_price_per_1m
        + output_tokens / 1_000_000 * provider.output_price_per_1m
    )


@dataclass
class UsageEvent:
    """一次请求的累计器：重试/降级时 token 与成本累加，TTFT 只记第一次。"""

    request_id: str
    alias: str
    api: str
    run_id: str | None = None
    step_id: str | None = None
    call_id: str | None = None
    client_fingerprint: str | None = None

    resolved_model: str | None = None
    provider: str | None = None
    provider_model: str | None = None
    provider_request_id: str | None = None

    prompt_name: str | None = None
    prompt_version: str | None = None
    prompt_hash: str | None = None

    usage: UsageNumbers = field(default_factory=UsageNumbers)
    cost_usd: float = 0.0
    attempts: int = 0
    fallback: bool = False
    stream: bool = False
    finish_reason: str | None = None
    structured_ok: bool | None = None
    status: str = "success"
    error_code: str | None = None
    http_status: int | None = None

    started_at: float = field(default_factory=time.perf_counter)
    first_token_at: float | None = None
    finished_at: float | None = None

    route_candidates: list[str] = field(default_factory=list)
    route_skipped: list[dict[str, str]] = field(default_factory=list)

    # ------------------------------------------------------------------ 计时
    def mark_first_token(self) -> None:
        """TTFT 以第一个有业务意义的 delta 为准（不是连接建立）。"""
        if self.first_token_at is None:
            self.first_token_at = time.perf_counter()

    def finish(self) -> None:
        if self.finished_at is None:
            self.finished_at = time.perf_counter()

    @property
    def ttft_ms(self) -> int | None:
        if self.first_token_at is None:
            return None
        return int((self.first_token_at - self.started_at) * 1000)

    @property
    def latency_ms(self) -> int:
        end = self.finished_at or time.perf_counter()
        return int((end - self.started_at) * 1000)

    @property
    def generation_ms(self) -> int | None:
        if self.first_token_at is None:
            return None
        end = self.finished_at or time.perf_counter()
        return int((end - self.first_token_at) * 1000)

    # ------------------------------------------------------------------ 输出
    def to_meta(self) -> GatewayMeta:
        return GatewayMeta(
            request_id=self.request_id,
            run_id=self.run_id,
            step_id=self.step_id,
            call_id=self.call_id,
            requested_model=self.alias,
            resolved_model=self.resolved_model or self.provider_model or self.alias,
            provider=self.provider or "",
            provider_model=self.provider_model or "",
            provider_request_id=self.provider_request_id,
            prompt_name=self.prompt_name,
            prompt_version=self.prompt_version,
            prompt_hash=self.prompt_hash,
            attempts=max(self.attempts, 1),
            fallback=self.fallback,
            finish_reason=self.finish_reason,
            content_filtered=(self.finish_reason == "content_filter"),
            usage=self.usage,
            cost_usd=round(self.cost_usd, 10),
            ttft_ms=self.ttft_ms,
            generation_ms=self.generation_ms,
            latency_ms=self.latency_ms,
            route_candidates=self.route_candidates,
            route_skipped=self.route_skipped,
        )

    def to_record(self) -> CallRecord:
        return CallRecord(
            request_id=self.request_id,
            created_at=datetime.now(UTC).isoformat(),
            api=self.api,
            status="success" if self.status == "success" else "failed",
            run_id=self.run_id,
            step_id=self.step_id,
            call_id=self.call_id,
            client_fingerprint=self.client_fingerprint,
            requested_model=self.alias,
            resolved_model=self.resolved_model or self.provider_model,
            provider=self.provider,
            provider_model=self.provider_model,
            provider_request_id=self.provider_request_id,
            prompt_name=self.prompt_name,
            prompt_version=self.prompt_version,
            prompt_hash=self.prompt_hash,
            input_tokens=self.usage.input_tokens,
            output_tokens=self.usage.output_tokens,
            cached_tokens=self.usage.cached_tokens,
            reasoning_tokens=self.usage.reasoning_tokens,
            cost_usd=round(self.cost_usd, 10),
            ttft_ms=self.ttft_ms,
            generation_ms=self.generation_ms,
            latency_ms=self.latency_ms,
            attempts=self.attempts,
            fallback=self.fallback,
            stream=self.stream,
            finish_reason=self.finish_reason,
            structured_ok=self.structured_ok,
            error_code=self.error_code,
            http_status=self.http_status,
            route_candidates=self.route_candidates,
            route_skipped=self.route_skipped,
        )


class UsageStore:
    """SQLite 账本。接口保持"记录 / 查询 / 聚合"三件事。"""

    def __init__(self, db_path: str | Path = "data/gateway.db") -> None:
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._session() as conn:
            conn.executescript(DDL)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    @contextmanager
    def _session(self):
        """一次操作一个短连接：显式 commit + close（Windows 上句柄不释放会锁文件）。"""
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ------------------------------------------------------------------ 写入
    def record_call(self, record: CallRecord) -> None:
        data = record.model_dump()
        for key in _TEXT_COLUMNS:
            data[key] = json.dumps(data[key], ensure_ascii=False)
        data["fallback"] = int(bool(data["fallback"]))
        data["stream"] = int(bool(data["stream"]))
        if data["structured_ok"] is not None:
            data["structured_ok"] = int(bool(data["structured_ok"]))
        columns = ", ".join(data)
        placeholders = ", ".join(f":{key}" for key in data)
        with self._session() as conn:
            conn.execute(f"INSERT INTO calls ({columns}) VALUES ({placeholders})", data)

    def record_decision(self, decision: dict[str, Any]) -> None:
        with self._session() as conn:
            conn.execute(
                """INSERT INTO route_decisions
                   (created_at, request_id, model, api, requires, primary_target, order_json, skipped_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    datetime.now(UTC).isoformat(),
                    decision.get("request_id"),
                    decision.get("model"),
                    decision.get("api"),
                    json.dumps(decision.get("requires", []), ensure_ascii=False),
                    decision.get("primary"),
                    json.dumps(decision.get("order", []), ensure_ascii=False),
                    json.dumps(decision.get("skipped", []), ensure_ascii=False),
                ),
            )

    # ------------------------------------------------------------------ 熔断状态
    def circuit_get(self, provider: str) -> dict[str, Any] | None:
        with self._session() as conn:
            row = conn.execute(
                "SELECT failures, opened_at FROM circuits WHERE provider = ?", (provider,)
            ).fetchone()
        return dict(row) if row is not None else None

    def circuit_set(self, provider: str, failures: int, opened_at: float | None) -> None:
        with self._session() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO circuits (provider, failures, opened_at) VALUES (?, ?, ?)",
                (provider, failures, opened_at),
            )

    def circuit_snapshot(self) -> dict[str, dict[str, Any]]:
        with self._session() as conn:
            rows = conn.execute("SELECT provider, failures, opened_at FROM circuits").fetchall()
        return {
            row["provider"]: {"failures": row["failures"], "opened_at": row["opened_at"]}
            for row in rows
        }

    # ------------------------------------------------------------------ 流式事件
    def stream_start(self, stream_id: str, request_id: str | None) -> None:
        with self._session() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO stream_runs (stream_id, request_id, created_at, finished_at, status) VALUES (?, ?, ?, NULL, 'running')",
                (stream_id, request_id, datetime.now(UTC).isoformat()),
            )

    def stream_append(self, stream_id: str, seq: int, event_id: str, frame: str) -> None:
        with self._session() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO stream_events (stream_id, seq, event_id, frame, created_at) VALUES (?, ?, ?, ?, ?)",
                (stream_id, seq, event_id, frame, datetime.now(UTC).isoformat()),
            )

    def stream_finish(self, stream_id: str, status: str = "completed") -> None:
        with self._session() as conn:
            conn.execute(
                "UPDATE stream_runs SET finished_at = ?, status = ? WHERE stream_id = ?",
                (datetime.now(UTC).isoformat(), status, stream_id),
            )

    def stream_get(self, stream_id: str) -> dict[str, Any] | None:
        with self._session() as conn:
            row = conn.execute("SELECT * FROM stream_runs WHERE stream_id = ?", (stream_id,)).fetchone()
        return dict(row) if row is not None else None

    def stream_events_after(self, stream_id: str, after_seq: int = 0) -> list[dict[str, Any]]:
        with self._session() as conn:
            rows = conn.execute(
                "SELECT seq, event_id, frame FROM stream_events WHERE stream_id = ? AND seq > ? ORDER BY seq",
                (stream_id, after_seq),
            ).fetchall()
        return [dict(row) for row in rows]

    # -------------------------------------------------------------- 预算窗口
    def spend_usd(self, window: str = "total") -> float:
        """按账本统计窗口花费（total 全部；day 当前 UTC 日）。"""
        with self._session() as conn:
            if window == "day":
                start = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
                row = conn.execute(
                    "SELECT COALESCE(SUM(cost_usd), 0) AS spent FROM calls WHERE created_at >= ?", (start,)
                ).fetchone()
            else:
                row = conn.execute("SELECT COALESCE(SUM(cost_usd), 0) AS spent FROM calls").fetchone()
        return float(row["spent"] or 0.0)

    # ------------------------------------------------------------------ 幂等
    def idempotency_get(self, key: str, ttl_seconds: float) -> dict[str, Any] | None:
        with self._session() as conn:
            row = conn.execute(
                "SELECT created_at, response FROM idempotency WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        if time.time() - row["created_at"] > ttl_seconds:
            return None
        return json.loads(row["response"])

    def idempotency_claim(self, key: str, owner: str, ttl_seconds: float) -> tuple[str, dict[str, Any] | None]:
        """原子认领幂等键：cached / in_progress / acquired。支持跨进程共享 SQLite 锁。"""
        now = time.time()
        with self._session() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT created_at, response FROM idempotency WHERE key = ?", (key,)
            ).fetchone()
            if row is not None and now - row["created_at"] <= ttl_seconds:
                return "cached", json.loads(row["response"])
            lock = conn.execute(
                "SELECT created_at FROM idempotency_locks WHERE key = ?", (key,)
            ).fetchone()
            if lock is not None and now - lock["created_at"] <= ttl_seconds:
                return "in_progress", None
            conn.execute(
                "INSERT OR REPLACE INTO idempotency_locks (key, owner, created_at) VALUES (?, ?, ?)",
                (key, owner, now),
            )
        return "acquired", None

    def idempotency_put(self, key: str, response: dict[str, Any]) -> None:
        with self._session() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO idempotency (key, created_at, response) VALUES (?, ?, ?)",
                (key, time.time(), json.dumps(response, ensure_ascii=False)),
            )
            conn.execute("DELETE FROM idempotency_locks WHERE key = ?", (key,))

    def idempotency_release(self, key: str) -> None:
        with self._session() as conn:
            conn.execute("DELETE FROM idempotency_locks WHERE key = ?", (key,))

    # ------------------------------------------------------------------ 查询
    def recent_calls(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._session() as conn:
            rows = conn.execute(
                "SELECT * FROM calls ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def recent_decisions(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._session() as conn:
            rows = conn.execute(
                "SELECT * FROM route_decisions ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for row in rows:
            item = dict(row)
            for key in ("requires", "order_json", "skipped_json"):
                item[key] = json.loads(item[key] or "[]")
            out.append(item)
        return out

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        for key in _TEXT_COLUMNS:
            try:
                item[key] = json.loads(item[key] or "[]")
            except json.JSONDecodeError:
                item[key] = []
        item["fallback"] = bool(item["fallback"])
        item["stream"] = bool(item["stream"])
        item["structured_ok"] = (
            None if item["structured_ok"] is None else bool(item["structured_ok"])
        )
        return item

    def totals(self) -> dict[str, Any]:
        with self._session() as conn:
            row = conn.execute(
                """SELECT COUNT(*) AS calls,
                          COALESCE(SUM(input_tokens), 0) AS input_tokens,
                          COALESCE(SUM(output_tokens), 0) AS output_tokens,
                          COALESCE(SUM(cached_tokens), 0) AS cached_tokens,
                          COALESCE(SUM(cost_usd), 0) AS cost_usd
                   FROM calls"""
            ).fetchone()
        return dict(row)

    def metrics(self) -> dict[str, Any]:
        """Metrics 聚合趋势，Logs 记单次细节 —— 这里只做前者。"""
        with self._session() as conn:
            rows = conn.execute(
                "SELECT latency_ms, ttft_ms, status, created_at FROM calls ORDER BY id DESC LIMIT 1000"
            ).fetchall()
        total = len(rows)
        failed = sum(1 for row in rows if row["status"] != "success")
        latencies = sorted(row["latency_ms"] or 0 for row in rows)
        ttfts = sorted(row["ttft_ms"] for row in rows if row["ttft_ms"] is not None)

        def percentile(values: list[int], ratio: float) -> float:
            if not values:
                return 0.0
            index = min(len(values) - 1, int(len(values) * ratio))
            return round(values[index], 1)

        return {
            "calls": total,
            "error_rate": round(failed / total, 4) if total else 0.0,
            "latency_ms": {
                "p50": percentile(latencies, 0.5),
                "p95": percentile(latencies, 0.95),
                "p99": percentile(latencies, 0.99),
            },
            "ttft_ms": {
                "p50": percentile(ttfts, 0.5),
                "p95": percentile(ttfts, 0.95),
            },
            "tokens": self.totals(),
        }



