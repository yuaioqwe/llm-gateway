"""安全：网关自身的鉴权 + 对外文本脱敏。

职责边界：
* 校验调用方带来的 ``Authorization: Bearer <gateway-key>``（不是上游供应商的 key）
* 上游密钥只存在于 ProviderConfig.api_key（SecretStr），永远不出现在响应/日志
* 错误信息、日志统一过 ``mask_text``
"""

from __future__ import annotations

import hmac
import logging
import re
from typing import Any

from fastapi import Request

from .errors import AuthenticationError

logger = logging.getLogger("llm_gateway.security")

_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{6,}"), "sk-***"),
    (re.compile(r"(?i)(authorization\s*:\s*bearer\s+)([A-Za-z0-9_.\-=]+)"), r"\1***"),
    (re.compile(r"(?i)\b(bearer\s+)([A-Za-z0-9_.\-=]{6,})"), r"\1***"),
    (
        re.compile(r"(?i)\b(api[-_]?key|access[-_]?token|x-api-key)\b(\s*[:=]\s*)([A-Za-z0-9_.\-=]{6,})"),
        r"\1\2***",
    ),
    (re.compile(r"(?i)([?&](?:api[-_]?key|token|signature|sig|access_token)=)[^&\s]+"), r"\1***"),
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]{2,}\b"), "***@***"),
    (re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "1**********"),
    (re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"), "*" * 18),
)


def mask_text(text: Any, *, limit: int | None = 300) -> str:
    """把敏感标识替换掉并按需截断（默认 300 字，日志用）。"""
    if text is None:
        return ""
    value = str(text)
    for pattern, replacement in _PATTERNS:
        value = pattern.sub(replacement, value)
    if limit is not None and len(value) > limit:
        value = value[:limit] + f"…(len={len(value)})"
    return value


def mask_secret(secret: str | None) -> str:
    """密钥只保留前后各 3 位，便于确认"配的是哪一把"。"""
    if not secret:
        return "<empty>"
    if len(secret) <= 8:
        return "***"
    return f"{secret[:3]}***{secret[-3:]}"


def bearer_token(request: Request) -> str | None:
    header = request.headers.get("authorization") or ""
    if header.lower().startswith("bearer "):
        return header[7:].strip()
    return None


class ApiKeyGuard:
    """网关入口鉴权。未开启时直接放行（本地开发/内网）。"""

    def __init__(self, api_keys: list[str], *, require: bool = False) -> None:
        self._keys = [key for key in api_keys if key]
        self._require = require

    async def __call__(self, request: Request) -> str:
        token = bearer_token(request)
        if not self._require and not self._keys:
            return "anonymous"
        if not token:
            raise AuthenticationError("缺少 Authorization: Bearer <gateway-key>")
        for key in self._keys:
            # 常量时间比较，避免通过响应时间猜 key
            if hmac.compare_digest(token, key):
                return f"key:{mask_secret(token)}"
        logger.warning("rejected unknown api key %s", mask_secret(token))
        raise AuthenticationError("API Key 无效")
