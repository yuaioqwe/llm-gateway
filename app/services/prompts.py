"""Prompt Bundle：模板放在 ``prompts/*.jinja2``，用受限沙箱渲染。

一个可发布的版本 = 模板 + 变量 Schema + Few-shot + 输出 Schema + 默认模型/参数 + 状态，
再加一个行为指纹（hash）。模板正文用 Jinja2 沙箱渲染：不允许 eval / exec / 任意 Python
表达式之外的副作用，也不加载外部文件（PDF §七「受限模板渲染」）。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from jinja2 import StrictUndefined, TemplateError, meta
from jinja2.sandbox import SandboxedEnvironment
from jsonschema import ValidationError as JsonSchemaError
from jsonschema import validate

from ..core.errors import GatewayError
from ..schemas import ChatMessage, PromptSelection

PROMPTS_DIR_ENV = "GATEWAY_PROMPTS_DIR"
DEFAULT_DIR = Path(__file__).resolve().parents[2] / "prompts"
_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)


@dataclass(frozen=True)
class PromptBundle:
    name: str
    version: str
    template: str
    status: str = "active"
    description: str = ""
    variables_schema: dict[str, Any] = field(default_factory=dict)
    few_shot: tuple[dict[str, str], ...] = ()
    output_schema: dict[str, Any] | None = None
    default_model: str | None = None
    default_params: dict[str, Any] = field(default_factory=dict)
    variables: frozenset[str] = frozenset()
    hash: str = ""

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "status": self.status,
            "hash": self.hash,
            "variables": sorted(self.variables),
            "default_model": self.default_model,
        }


def _fingerprint(payload: dict[str, Any]) -> str:
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


class PromptRegistry:
    """扫描 ``prompts/*.jinja2``，解析 YAML front matter，编译沙箱模板。"""

    def __init__(self, directory: Path | None = None) -> None:
        self.directory = Path(directory or os.getenv(PROMPTS_DIR_ENV) or DEFAULT_DIR)
        self.env = SandboxedEnvironment(
            undefined=StrictUndefined,
            autoescape=False,
            keep_trailing_newline=False,
        )
        self._bundles: dict[tuple[str, str], PromptBundle] = {}
        self.reload()

    # ------------------------------------------------------------------ 加载
    def reload(self) -> None:
        bundles: dict[tuple[str, str], PromptBundle] = {}
        if not self.directory.exists():
            raise GatewayError(
                f"Prompt 目录不存在: {self.directory}",
                error_type="configuration_error",
                code="prompt_dir_missing",
                status_code=500,
            )
        for path in sorted(self.directory.glob("*.jinja2")):
            bundle = self._load_file(path)
            key = (bundle.name, bundle.version)
            if key in bundles:
                raise GatewayError(
                    f"Prompt 重复定义: {bundle.name}@{bundle.version}",
                    error_type="configuration_error",
                    code="prompt_duplicate",
                    status_code=500,
                )
            bundles[key] = bundle
        self._bundles = bundles

    def _load_file(self, path: Path) -> PromptBundle:
        raw = path.read_text(encoding="utf-8")
        match = _FRONT_MATTER.match(raw)
        if not match:
            raise GatewayError(
                f"模板缺少 YAML front matter: {path.name}",
                error_type="configuration_error",
                code="prompt_meta_missing",
                status_code=500,
            )
        try:
            meta_obj = yaml.safe_load(match.group(1)) or {}
        except yaml.YAMLError as exc:  # pragma: no cover - 配置写错才走到
            raise GatewayError(
                f"模板元信息不是合法 YAML: {path.name}: {exc}",
                error_type="configuration_error",
                code="prompt_meta_invalid",
                status_code=500,
            ) from exc

        body = raw[match.end():].strip("\n")
        stem_name, _, stem_version = path.stem.partition("@")
        name = str(meta_obj.get("name") or stem_name)
        version = str(meta_obj.get("version") or stem_version or "v1")

        try:
            ast = self.env.parse(body)
        except TemplateError as exc:
            raise GatewayError(
                f"模板语法错误: {path.name}: {exc}",
                error_type="configuration_error",
                code="prompt_template_invalid",
                status_code=500,
            ) from exc
        variables = frozenset(meta.find_undeclared_variables(ast))

        variables_schema = meta_obj.get("variables_schema") or {}
        declared = set((variables_schema.get("properties") or {}).keys())
        undeclared = sorted(variables - declared)
        if undeclared:
            raise GatewayError(
                f"模板用了未声明的变量 {undeclared}: {path.name}",
                error_type="configuration_error",
                code="prompt_variable_undeclared",
                status_code=500,
            )

        few_shot = tuple(
            {"user": str(item["user"]), "assistant": str(item["assistant"])}
            for item in (meta_obj.get("few_shot") or [])
        )
        payload = {
            "name": name,
            "version": version,
            "template": body,
            "variables_schema": variables_schema,
            "few_shot": list(few_shot),
            "output_schema": meta_obj.get("output_schema"),
            "default_model": meta_obj.get("default_model"),
            "default_params": meta_obj.get("default_params") or {},
        }
        return PromptBundle(
            name=name,
            version=version,
            template=body,
            status=str(meta_obj.get("status") or "active"),
            description=str(meta_obj.get("description") or ""),
            variables_schema=variables_schema,
            few_shot=few_shot,
            output_schema=meta_obj.get("output_schema"),
            default_model=meta_obj.get("default_model"),
            default_params=dict(meta_obj.get("default_params") or {}),
            variables=variables,
            hash=_fingerprint(payload),
        )

    # ------------------------------------------------------------------ 查询
    def get(self, name: str, version: str) -> PromptBundle:
        bundle = self._bundles.get((name, version))
        if bundle is not None and bundle.status != "active":
            raise GatewayError(
                f"Prompt 版本不可用: {bundle.name}@{bundle.version}（状态 {bundle.status}）",
                error_type="invalid_request_error",
                code="prompt_not_active",
                status_code=409,
                param="prompt.version",
            )
        if bundle is None:
            available = sorted(f"{n}@{v}" for n, v in self._bundles)
            raise GatewayError(
                f"Prompt 模板不存在: {name}@{version}（可用: {', '.join(available) or '无'}）",
                error_type="invalid_request_error",
                code="prompt_not_found",
                status_code=404,
                param="prompt",
            )
        return bundle

    def render(self, bundle: PromptBundle, variables: dict[str, Any]) -> str:
        try:
            return self.env.from_string(bundle.template).render(**variables)
        except TemplateError as exc:
            raise GatewayError(
                f"模板渲染失败: {bundle.name}@{bundle.version}: {exc}",
                error_type="internal_error",
                code="prompt_render_failed",
                status_code=500,
            ) from exc

    def list(self) -> list[dict[str, Any]]:
        ordered = sorted(self._bundles.values(), key=lambda b: (b.name, b.version))
        return [bundle.describe() for bundle in ordered]


_registry: PromptRegistry | None = None


def registry(directory: Path | str | None = None) -> PromptRegistry:
    global _registry
    if directory is not None:
        return PromptRegistry(Path(directory))
    if _registry is None:
        _registry = PromptRegistry()
    return _registry


def reset_registry() -> None:
    global _registry
    _registry = None


def get_bundle(name: str, version: str) -> PromptBundle:
    return registry().get(name, version)


def list_bundles() -> list[dict[str, Any]]:
    return registry().list()


# ---------------------------------------------------------------------------
# 变量校验与渲染
# ---------------------------------------------------------------------------


def validate_variables(bundle: PromptBundle, variables: dict[str, Any]) -> dict[str, Any]:
    """双向白名单 + Schema 校验；校验不过不进入上游请求。"""
    provided = dict(variables or {})
    properties = (bundle.variables_schema or {}).get("properties") or {}
    defaults = {key: spec["default"] for key, spec in properties.items() if "default" in spec}

    missing = sorted(bundle.variables - set(provided) - set(defaults))
    if missing:
        raise GatewayError(
            f"缺少 Prompt 变量: {', '.join(missing)}",
            error_type="invalid_request_error",
            code="prompt_variable_missing",
            status_code=400,
            param="prompt.variables",
        )
    unknown = sorted(set(provided) - set(properties))
    if unknown:
        raise GatewayError(
            f"模板未定义这些变量: {', '.join(unknown)}",
            error_type="invalid_request_error",
            code="prompt_variable_unknown",
            status_code=400,
            param="prompt.variables",
        )

    resolved = {**defaults, **provided}
    for key, value in resolved.items():
        if isinstance(value, str) and len(value) > 4000:
            raise GatewayError(
                f"变量 {key} 超过 4000 字符",
                error_type="invalid_request_error",
                code="prompt_variable_too_long",
                status_code=400,
                param=f"prompt.variables.{key}",
            )

    if bundle.variables_schema:
        try:
            validate(instance=resolved, schema=bundle.variables_schema)
        except JsonSchemaError as exc:
            raise GatewayError(
                f"Prompt 变量不符合 Schema: {exc.message}",
                error_type="invalid_request_error",
                code="prompt_variables_invalid",
                status_code=400,
                param="prompt.variables",
            ) from exc
    return resolved


def _render(bundle: PromptBundle, variables: dict[str, Any]) -> str:
    return registry().render(bundle, variables)


def render_with_bundle(
    selection: PromptSelection, output_schema: dict[str, Any] | None = None
) -> tuple[str, PromptBundle]:
    bundle = get_bundle(selection.name, selection.version)
    if bundle.status != "active":
        raise GatewayError(
            f"Prompt 版本不可用: {bundle.name}@{bundle.version}（状态 {bundle.status}）",
            error_type="invalid_request_error",
            code="prompt_not_active",
            status_code=409,
            param="prompt.version",
        )
    variables = validate_variables(bundle, selection.variables)
    return _render(bundle, variables), bundle


def render_prompt(selection: PromptSelection, output_schema: dict[str, Any] | None = None) -> str:
    text, _bundle = render_with_bundle(selection, output_schema)
    return text


def build_messages(
    messages: list[ChatMessage] | list[dict[str, Any]],
    selection: PromptSelection | None,
    output_schema: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], PromptBundle | None]:
    """把渲染好的 System Prompt 与 few-shot 放到最前面，输出可直接序列化的 dict。"""
    plain = [
        message if isinstance(message, dict) else message.model_dump(exclude_none=True)
        for message in messages
    ]
    if selection is None:
        return plain, None
    system_text, bundle = render_with_bundle(selection, output_schema)
    rendered: list[dict[str, Any]] = [{"role": "system", "content": system_text}]
    for example in bundle.few_shot:
        rendered.append({"role": "user", "content": example["user"]})
        rendered.append({"role": "assistant", "content": example["assistant"]})
    rendered.extend(plain)
    return rendered, bundle

