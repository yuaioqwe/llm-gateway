"""结构化输出：提取 → 有限修复 → Schema 校验。

PDF 1.7 §六的两条硬要求：
* 供应商的 Schema 保证不等于应用层安全 —— 出口必须本地校验
* JSON 提取和修复只做**有限次数**，失败要明确报错，不能静默吞掉
* 流式 JSON 不能等齐再解析，但部分 JSON 无法校验 —— 流结束后做最终校验
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import jsonschema

from ..core.errors import StructuredOutputError

_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")
MAX_REPAIR_STEPS = 2


def build_response_format(
    schema: dict[str, Any], *, mode: str = "json_schema", name: str = "gateway_response"
) -> dict[str, Any]:
    """把 Schema 翻译成供应商的 response_format。"""
    if mode == "json_schema":
        return {
            "type": "json_schema",
            "json_schema": {"name": name, "strict": True, "schema": schema},
        }
    return {"type": "json_object"}


def schema_instruction(schema: dict[str, Any]) -> dict[str, str]:
    """json_object 模式：把 Schema 说给模型听（服务端不做约束解码）。"""
    return {
        "role": "system",
        "content": (
            "只返回一个合法 JSON 对象，必须严格符合下面的 JSON Schema；"
            "不要输出 Markdown 代码块或任何解释文字。\n"
            f"{json.dumps(schema, ensure_ascii=False)}"
        ),
    }


def extract_json(text: str) -> str | None:
    """从"带代码块/带解释文字"的输出里抠出 JSON 文本。"""
    if not text:
        return None
    fence = _FENCE.search(text)
    if fence:
        return fence.group(1).strip()

    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        if start < 0:
            continue
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == opener:
                depth += 1
            elif char == closer:
                depth -= 1
                if depth == 0:
                    return text[start : index + 1]
    return text.strip()


def parse_with_repair(text: str, *, max_steps: int = MAX_REPAIR_STEPS) -> tuple[Any, list[str]]:
    """有限次修复：直读 → 抠 JSON → 去尾逗号。返回 (对象, 做过的修复动作)。"""
    steps: list[str] = []
    candidates: list[tuple[str, str | None]] = [(text, None)]
    extracted = extract_json(text)
    if extracted and extracted != text:
        candidates.append((extracted, "extracted_json"))
    if extracted:
        repaired = _TRAILING_COMMA.sub(r"\1", extracted)
        if repaired != extracted:
            candidates.append((repaired, "removed_trailing_comma"))

    for payload, action in candidates[: max_steps + 1]:
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            if action:
                steps.append(action)
            continue
        if action:
            steps.append(action)
        return parsed, steps

    raise StructuredOutputError(
        "模型没有返回合法 JSON（已尝试提取与有限修复）",
        details={"reason": "invalid_json", "repairs": steps, "content_preview": (text or "")[:200]},
    )


def validate_schema(parsed: Any, schema: dict[str, Any]) -> Any:
    try:
        jsonschema.validate(instance=parsed, schema=schema)
    except jsonschema.ValidationError as exc:
        raise StructuredOutputError(
            "模型结果不符合 response_schema",
            details={
                "reason": "schema_mismatch",
                "path": list(exc.absolute_path),
                "message": exc.message,
            },
        ) from exc
    if not isinstance(parsed, (dict, list)):
        raise StructuredOutputError(
            "结构化输出必须是 JSON 对象或数组",
            details={"reason": "not_object_or_array", "type": type(parsed).__name__},
        )
    return parsed


def extract_content(payload: dict[str, Any], api: str) -> str:
    """从 chat/completions 或 responses 的返回体里取文本。"""
    if api == "chat":
        choices = payload.get("choices") or []
        if not choices:
            raise StructuredOutputError("上游没有返回 choices", details={"payload_keys": list(payload)})
        message = choices[0].get("message") or {}
        return message.get("content") or ""

    text = payload.get("output_text")
    if isinstance(text, str) and text:
        return text
    parts: list[str] = []
    for item in payload.get("output") or []:
        for chunk in item.get("content") or []:
            if chunk.get("type") in ("output_text", "text"):
                parts.append(chunk.get("text") or "")
    if not parts:
        raise StructuredOutputError("上游返回里找不到文本内容", details={"payload_keys": list(payload)})
    return "".join(parts)


def parse_structured(payload: dict[str, Any], schema: dict[str, Any], api: str) -> dict[str, Any] | list[Any]:
    """非流式出口校验：取文本 → 提取/修复 → Schema 校验。"""
    content = extract_content(payload, api)
    parsed, _steps = parse_with_repair(content)
    return validate_schema(parsed, schema)


@dataclass
class StructuredStreamCollector:
    """流式结构化：逐块攒文本，流结束后做最终校验（部分 JSON 无法中途校验）。"""

    buffer: str = ""
    deltas: int = 0
    repairs: list[str] = field(default_factory=list)

    def feed(self, text: str | None) -> None:
        if text:
            self.buffer += text
            self.deltas += 1

    def parse(self, schema: dict[str, Any]) -> Any:
        parsed, steps = parse_with_repair(self.buffer)
        self.repairs = steps
        return validate_schema(parsed, schema)

