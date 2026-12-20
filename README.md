# llm-gateway

统一模型调用入口与出口：路由、重试、降级、结构化输出、限流、鉴权、用量账本。

目录结构按课程工程组织：

```
llm-gateway/
├── app/
│   ├── api/          routes.py            HTTP 入口（/v1/chat/completions、/v1/responses…）
│   ├── core/         errors.py            统一错误 + {"error": {...}} + handler
│   │                 rate_limit.py        令牌桶限流
│   │                 security.py          网关鉴权 + 脱敏
│   ├── services/     gateway.py           GatewayService：路由/重试/降级/记账
│   │                 router.py            candidates() + 熔断
│   │                 upstream.py          httpx 客户端（唯一发 HTTP 的地方）
│   │                 prompts.py           模板 name@version + 变量白名单
│   │                 structured.py        response_schema → response_format + 出口校验
│   │                 usage.py             token / 成本 / 账本
│   ├── config.py     provider / route / retry / rate_limit / security
│   ├── main.py       FastAPI 装配、异常处理、生命周期
│   └── schemas.py    请求与用量模型
├── prompts/          Prompt 模板（*.jinja2，YAML front matter）
├── data/             账本落盘（gateway.db，SQLite）
├── tests/            102 个用例，全离线（test_strategy.py 按 PDF §11 六节组织）
├── gateway.example.yaml
├── pyproject.toml    ruff / pytest 配置
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## 分层规则

| 层 | 可以做 | 不可以做 |
|---|---|---|
| `api` | 解析、状态码、SSE 转发、依赖注入 | 不实现重试/降级/选模型 |
| `services` | 路由、重试、降级、结构化校验、记账 | 不拼 HTTP 响应、不抛 FastAPI 异常 |
| `core` | 错误协议、鉴权、限流、脱敏 | 不知道上游模型、不读业务配置 |
| `config` | 供应商与路由的**唯一事实来源** | 不含任何密钥明文 |

## 快速开始

```bash
python -m pip install -r requirements.txt
cp .env.example .env        # 填 DEEPSEEK_API_KEY / DEEPSEEK_BACKUP_API_KEY
set -a && source .env && set +a

uvicorn app.main:app --reload --port 8000
```

请求（OpenAI 兼容）：

```bash
curl -s localhost:8000/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "general",
  "messages": [{"role":"user","content":"用一句话说明网关的作用"}]
}'
```

平台扩展（模板 + 结构化输出）：

```bash
curl -s localhost:8000/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "general",
  "messages": [{"role":"user","content":"我的订单三天没发货"}],
  "prompt": {"name":"triage","version":"v3","variables":{"product":"极客商城"}},
  "response_schema": {"type":"object","required":["category","priority","need_human"],
    "properties":{"category":{"type":"string"},"priority":{"type":"string"},"need_human":{"type":"boolean"}}}
}'
```

结构化结果在 `gateway.parsed`，同时带 `provider / model / attempts`。

流式：

```bash
curl -N localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"general","stream":true,"messages":[{"role":"user","content":"数到五"}]}'
```

运维接口：

```bash
curl -s localhost:8000/v1/models   # 别名 → 供应商/模型（不含密钥）
curl -s localhost:8000/v1/usage    # 用量账本 totals + recent
curl -s localhost:8000/healthz     # 含熔断状态
```

## 路由：ModelRouter（能力匹配 + 加权轮询 + 熔断）

路由不是"挑最强模型"，而是按 **能力声明 / 权重 / 健康状态** 决定这一跳打谁。

```python
class ModelRouter:
    def candidates(self, model, api, *, requires=(), request_id=None) -> list[RouteTarget]:
        # 1) api 过滤（chat / responses）
        # 2) 能力注册表过滤（streaming / structured_output / tool_calling）
        # 3) 熔断过滤（连续失败 ≥ threshold → 冷却期跳过）
        # 4) 按 weight 展开成池子，计数器取模选主路径（加权轮询）
        weighted = [route for route in available for _ in range(route.weight)]
        counter = self._counters.setdefault(model, itertools.count())
        offset = next(counter) % len(weighted)
        primary = weighted[offset]
        return [primary, *[route for route in available if route != primary]]
```

| 机制 | 说明 |
|---|---|
| 能力注册表 | 每个 provider 声明 `supports_streaming / supports_structured_output / supports_tool_calling`，Router 按能力匹配，缺哪个就跳过并记录原因 |
| 加权轮询 | `weight=3` 的路径承担 3/4 的请求；主路径每次轮换，不是固定顺序 |
| 熔断 | `record_failure` 连续失败达到 `circuit.failure_threshold` 后 `opened_at` 置位，`cooldown_seconds` 内 `_is_available` 为 False，到期自动清零半开 |
| 决策可回放 | 每次选路写一条 decision：`request_id / requires / primary / order / skipped[provider, model, reason]`，`GET /v1/route-decisions` 可查，Eval 能解释"为什么没走某个模型" |

配置示例（`app/config.py`）：

```python
routes["general"] = RouteConfig(alias="general", entries=[
    RouteEntry(provider="deepseek",        model="deepseek-chat", priority=0, weight=3),
    RouteEntry(provider="deepseek-backup", model="deepseek-chat", priority=1, weight=1),
])
```

调用方只写 `"model": "general"`；换供应商 / 换模型 / 调权重都改 config，`services` 不动。

## 失败矩阵

| 情况 | 判定 | 处理 | 对外 |
|---|---|---|---|
| 连接失败 / DNS | `UpstreamError(kind="connect")` | **直接换下一个候选**（同域名重试价值低） | 502/503 |
| 429 | `retryable=True` + `Retry-After` | 按上游给的等待时间退避后重试 | 429 + `Retry-After` |
| 5xx | `retryable=True` | 同候选重试，耗尽后降级 | 502 / 503 |
| 4xx（401/400/404） | `retryable=False` | 不重试、不降级 | 502 `upstream_*` |
| 结构化不合约 | `StructuredOutputError` | 追加 strict 指令重试一次，仍失败 | 502 + `details.reason` |
| 参数不合法 | Pydantic | 不出门 | 400 `invalid_request` + `param` |
| 未知别名 | `ModelRouter.candidates` | 不出门 | 404 `model_not_found` |
| 能力不匹配 | `ModelRouter.candidates` | 跳过该路径；全不匹配则 503 | 503 `route_capability_mismatch` |
| 内容拒答 | `finish_reason=content_filter` | **不重试、不换模型绕过** | 422 `content_filtered` |
| 结构化不合约 | 提取 + 有限修复 + Schema | 追加 strict 指令重试一次 | 502 `structured_output_invalid` + `details` |

三条不变量：

1. 上游发出之前能判的错 → 4xx，0 次调用、0 成本。
2. 流式一旦向客户端吐出字节，绝不换模型重写。
3. 不合约的结构化输出不进入业务层。

## 熔断

同一 provider 连续失败达到 `circuit_failure_threshold`（默认 3）后冷却
`circuit_cooldown_seconds`（默认 15s），期间 `candidates()` 跳过它；
全部都在冷却时仍然放行（避免永久黑洞）。

## 账本、TTFT 与指标（SQLite）

`data/gateway.db` 三张表：

| 表 | 内容 |
|---|---|
| `calls` | 每次上游调用：request/run/step/call id、requested/resolved model、provider、prompt name/version/**hash**、input/output/cached/reasoning tokens、cost、**TTFT**、generation、latency、attempts、fallback、finish_reason、structured_ok、error_code、http_status、route_candidates/route_skipped |
| `route_decisions` | 每次选路：primary、候选顺序、**被跳过者与原因**（可被 Eval 回放） |
| `idempotency` | `Idempotency-Key` → 响应缓存（TTL 内回放，避免重复计费） |

- **TTFT 以第一个有业务含义的 delta 为准**（不是连接建立），非流式记 `null`。
- `GET /v1/usage` 看明细与 totals，`GET /metrics` 看聚合（错误率、P50/P95/P99、TTFT 分位）。
- 默认只存元数据，**不存 Prompt 与消息正文**；调用方身份只保留 `key:xxx***xxx` 指纹。

## 资源边界：限流 + 并发 + 幂等

| 机制 | 说明 |
|---|---|
| 令牌桶限流 | 按 API Key / IP 分桶，`requests_per_minute` + `burst` |
| **在途并发上限** | `limits.max_concurrency`；QPS 限制"每秒进来多少"，并发限制"同时挂着多少"，后者才真正保护上游 |
| 排队超时 | `limits.queue_timeout_seconds`，超时直接 429 而不是无限等 |
| 幂等 | 请求带 `Idempotency-Key`，TTL 内重复请求直接回放（`x-idempotent-replay: 1`），不重复计费；并发相同 key 用 SQLite 锁等待；流式请求也会保存事件帧并可回放 |

## 安全

- 网关鉴权：`GATEWAY_API_KEYS=a,b` 开启，校验 `Authorization: Bearer ***
- 上游密钥只存在 `ProviderConfig.api_key`（`SecretStr`），`/v1/models` 只暴露 `api_key_env` 与域名。
- 错误信息、日志统一过 `mask_text`：`sk-*`、`Bearer`、`api-key:***

## 限流

令牌桶，按 API Key（或来源 IP）分桶：`GATEWAY_RATE_LIMIT_ENABLED=1` 开启，
`RPM` 控制平均速率，`BURST` 控制突发量，超限返回 429 + `Retry-After`。

## 测试

```bash
pytest -q     # 109 passed
```

| 文件 | 覆盖 |
|---|---|
| `tests/test_strategy.py` | 全部离线用例：透传、Prompt 注入、5xx 重试、429 Retry-After、连接失败优先降级、全失败 503、熔断、结构化输出、流式透传与首块前降级、幂等、鉴权、限流、YAML、SSE 事件补发、预算护栏、Prompt 灰度分流 |

全部离线：`httpx.MockTransport` 假上游，不访问真实供应商、不真 sleep。

## 已知边界

- 账本是单进程内存 + JSONL，多副本需换 Redis/DB。
- 限流是单进程内存实现（接口已抽象，可换 Redis）。
- 只实现了 OpenAI Chat Completions 与 Responses 的最小子集，未覆盖 attachments / tools 流式增量。
- 配置只支持 env 或 `GATEWAY_CONFIG` 指向的 JSON，未做热更新。




---

## 怎么应用

### 1. 用现成 OpenAI SDK 接入（零改造）

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",     # 指向网关，不是供应商
    api_key="<GATEWAY_API_KEYS 里的那把>",     # 网关的 key，不是供应商 key
)

resp = client.chat.completions.create(
    model="general",                          # 平台别名，不是 deepseek-chat
    messages=[{"role": "user", "content": "退货运费谁承担？"}],
)
print(resp.choices[0].message.content)
```

业务代码里从此**没有供应商 base_url、没有供应商 key、没有重试逻辑**——这三样都在网关里。

### 2. 用平台扩展（模板 + 结构化输出）

```python
resp = client.chat.completions.create(
    model="general",
    messages=[{"role": "user", "content": "我的订单三天没发货"}],
    extra_body={
        "prompt": {"name": "triage", "version": "v3", "variables": {"product": "极客商城"}},
        "response_schema": {
            "type": "object",
            "required": ["category", "priority", "need_human"],
            "properties": {"category": {"type": "string"},
                           "priority": {"type": "string"},
                           "need_human": {"type": "boolean"}},
        },
    },
)
print(resp.model_dump()["gateway"]["parsed"])       # 已过本地 Schema 校验
print(resp.model_dump()["gateway"]["prompt_hash"])  # 这次行为对应哪个 Prompt 版本
```

> 响应体里多了一个 `gateway` 对象（requested/resolved 模型、TTFT、cost、prompt hash、parsed），
> 对 OpenAI 客户端是无害的附加字段；同时这些值也放在 `x-gateway-*` 响应头里。

### 3. 接 Agent Harness（让 trace 串成一条链）

Agent Loop 每一轮带两个 header：

```bash
curl -X POST localhost:8000/v1/chat/completions \
  -H 'x-run-id: run_20261104_01' \
  -H 'x-step-id: step_3' \
  -H 'x-request-id: call_3a' \
  -d '{"model":"general","messages":[...]}'
```

一次 Loop Step 有多次模型调用时，`run_id` 相同、`step_id` 相同、`call_id` 不同，
`/v1/usage` 与日志按 `run_id` 就能还原整条链路——这就是"Loop 的 trace"和"Gateway 的 trace"的缝合点。

流式的终态：

```
content.delta ... → 最后一条 data: {"gateway": {...}}   ← 成功
content.delta ... → data: {"error": {...}}              ← 中断（不换模型重写）
```

### 4. 换供应商 / 调流量（只改 YAML）

```bash
cp gateway.example.yaml gateway.yaml
export GATEWAY_CONFIG=gateway.yaml
```

```yaml
routes:
  general:
    entries:
      - {provider: deepseek,        model: deepseek-chat, weight: 3}
      - {provider: openai-strict,   model: gpt-4o-mini,   weight: 1}
```

- 想灰度：把新 provider 的 `weight` 调小，先吃 1/10 流量；
- 想全切：把老 provider 的条目删掉；
- 想按能力路由：`strict-json` 这类别名里只放支持 `json_schema` 的供应商，Router 会自动跳过不满足的。

### 5. 观测与排障

```bash
curl -s localhost:8000/healthz            # 熔断状态 + 并发配置
curl -s localhost:8000/metrics            # 错误率 / P50/P95/P99 / TTFT 分位
curl -s localhost:8000/v1/usage | jq      # 最近调用明细（含 prompt hash、cost、ttft）
curl -s localhost:8000/v1/route-decisions # 这次为什么走了 p2、p1 为什么被跳过
```

三个问题的标准查法：

| 问题 | 看哪里 |
|---|---|
| 这次为什么慢？ | `calls.ttft_ms` vs `generation_ms` vs `latency_ms`：TTFT 高 = 上游排队/首包慢；generation 高 = 模型吐字慢 |
| 这次为什么走了备用？ | `route_candidates` 顺序 + `route_skipped` 原因 + `attempts` |
| 这次为什么贵？ | `calls.cost_usd` + input/output/cached tokens + prompt 版本 |

### 6. 部署

```bash
docker compose up --build          # 需要设置 DEEPSEEK_API_KEY
curl localhost:8000/healthz
```

`docker-compose.yml` 挂载 `./data` 持久化 SQLite，`gateway.yaml` 只读挂载。

### 7. 上线前 checklist

- [ ] `GATEWAY_API_KEYS` 已配置（否则网关等于裸奔）
- [ ] `limits.max_concurrency` 按上游配额设（并发比 QPS 更接近真实瓶颈）
- [ ] `circuit.failure_threshold / cooldown` 与告警阈值对齐
- [ ] `data/` 在持久卷上，且纳入备份（账本是计费依据）
- [ ] 备用 provider 用**不同 key 或不同供应商**，否则同一故障域降级无效
- [ ] 当前限流/熔断/幂等状态已落 SQLite，可跨进程共享；超大规模部署再换 Redis
## Prompt 模板：`prompts/*.jinja2`

模板不再写在 Python 里，而是一个可发布的 **Bundle**（PDF §七）：

```
prompts/
  kb-qa@v2.jinja2       ← 文件名 = 名称@版本
  kb-qa@v1.jinja2       ← status: deprecated，直接调用会被 409 拒绝
  triage@v3.jinja2
```

每个文件 = YAML front matter（元信息）+ Jinja2 正文：

```jinja2
---
name: kb-qa
version: v2
status: active                       # active / draft / deprecated
description: 知识库问答
variables_schema:                    # 变量 Schema：类型、必填、长度、pattern、默认值
  type: object
  additionalProperties: false
  required: [kb_name, today]
  properties:
    kb_name: {type: string, maxLength: 40}
    today: {type: string, pattern: '^\d{4}-\d{2}-\d{2}$'}
    max_chars: {type: integer, default: 300}
few_shot:                            # 示例对话，渲染时插到真实对话前
  - {user: 退款多久到账？, assistant: 3-5 个工作日}
output_schema: {...}                 # 该模板期望的输出结构（可选）
default_model: general               # 默认模型与生成参数
default_params: {temperature: 0.2}
---
你是「{{ kb_name }}」的客服助手，今天是 {{ today }}。
{% if max_chars %}回答控制在 {{ max_chars }} 字以内。{% endif %}
```

加载与渲染规则：

| 规则 | 行为 |
|---|---|
| 目录 | 默认 `prompts/`，可用 `GATEWAY_PROMPTS_DIR` 指向别处；启动时加载，`registry().reload()` 热更新 |
| 文件名 | `名称@版本.jinja2`，front matter 没写 name/version 时用文件名 |
| 渲染引擎 | **Jinja2 `SandboxedEnvironment`**：不放行 Python 对象图访问（`{{ ''.__class__ }}` 会失败），不加载外部模板 |
| 变量校验 | 双向白名单 + JSON Schema：缺变量 `prompt_variable_missing`、多传 `prompt_variable_unknown`、类型/长度不符 `prompt_variables_invalid`，**都不进入上游请求** |
| 默认值 | Schema 里的 `default` 自动补齐（如 `max_chars`） |
| few-shot | 渲染时自动插在 system 之后、真实对话之前 |
| 版本状态 | 非 `active` 直接 409 `prompt_not_active`（灰度用新版本号发布，回滚只改请求里的 version） |
| 行为指纹 | 模板 + Schema + few-shot + 输出 Schema + 默认参数的 SHA256 前 12 位，写进每次调用的账本 |

新增一个模板版本的最小步骤：复制 `kb-qa@v2.jinja2` → 改成 `kb-qa@v3.jinja2`、改 `version: v3`、调整正文 → 重启或 `reload()` → 请求里把 `prompt.version` 改成 `v3`（灰度到部分流量）。

## 分层规则

| 层 | 可以做 | 不可以做 |
|---|---|---|
| `api` | 解析、状态码、SSE 转发、依赖注入 | 不实现重试/降级/选模型 |
| `services` | 路由、重试、降级、结构化校验、记账 | 不拼 HTTP 响应、不抛 FastAPI 异常 |
| `core` | 错误协议、鉴权、限流、脱敏 | 不知道上游模型、不读业务配置 |
| `config` | 供应商与路由的**唯一事实来源** | 不含任何密钥明文 |

## 快速开始

```bash
python -m pip install -r requirements.txt
cp .env.example .env        # 填 DEEPSEEK_API_KEY / DEEPSEEK_BACKUP_API_KEY
set -a && source .env && set +a

uvicorn app.main:app --reload --port 8000
```

请求（OpenAI 兼容）：

```bash
curl -s localhost:8000/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "general",
  "messages": [{"role":"user","content":"用一句话说明网关的作用"}]
}'
```

平台扩展（模板 + 结构化输出）：

```bash
curl -s localhost:8000/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "general",
  "messages": [{"role":"user","content":"我的订单三天没发货"}],
  "prompt": {"name":"triage","version":"v3","variables":{"product":"极客商城"}},
  "response_schema": {"type":"object","required":["category","priority","need_human"],
    "properties":{"category":{"type":"string"},"priority":{"type":"string"},"need_human":{"type":"boolean"}}}
}'
```

结构化结果在 `gateway.parsed`，同时带 `provider / model / attempts`。

流式：

```bash
curl -N localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"general","stream":true,"messages":[{"role":"user","content":"数到五"}]}'
```

运维接口：

```bash
curl -s localhost:8000/v1/models   # 别名 → 供应商/模型（不含密钥）
curl -s localhost:8000/v1/usage    # 用量账本 totals + recent
curl -s localhost:8000/healthz     # 含熔断状态
```

## 路由：ModelRouter（能力匹配 + 加权轮询 + 熔断）

路由不是"挑最强模型"，而是按 **能力声明 / 权重 / 健康状态** 决定这一跳打谁。

```python
class ModelRouter:
    def candidates(self, model, api, *, requires=(), request_id=None) -> list[RouteTarget]:
        # 1) api 过滤（chat / responses）
        # 2) 能力注册表过滤（streaming / structured_output / tool_calling）
        # 3) 熔断过滤（连续失败 ≥ threshold → 冷却期跳过）
        # 4) 按 weight 展开成池子，计数器取模选主路径（加权轮询）
        weighted = [route for route in available for _ in range(route.weight)]
        counter = self._counters.setdefault(model, itertools.count())
        offset = next(counter) % len(weighted)
        primary = weighted[offset]
        return [primary, *[route for route in available if route != primary]]
```

| 机制 | 说明 |
|---|---|
| 能力注册表 | 每个 provider 声明 `supports_streaming / supports_structured_output / supports_tool_calling`，Router 按能力匹配，缺哪个就跳过并记录原因 |
| 加权轮询 | `weight=3` 的路径承担 3/4 的请求；主路径每次轮换，不是固定顺序 |
| 熔断 | `record_failure` 连续失败达到 `circuit.failure_threshold` 后 `opened_at` 置位，`cooldown_seconds` 内 `_is_available` 为 False，到期自动清零半开 |
| 决策可回放 | 每次选路写一条 decision：`request_id / requires / primary / order / skipped[provider, model, reason]`，`GET /v1/route-decisions` 可查，Eval 能解释"为什么没走某个模型" |

配置示例（`app/config.py`）：

```python
routes["general"] = RouteConfig(alias="general", entries=[
    RouteEntry(provider="deepseek",        model="deepseek-chat", priority=0, weight=3),
    RouteEntry(provider="deepseek-backup", model="deepseek-chat", priority=1, weight=1),
])
```

调用方只写 `"model": "general"`；换供应商 / 换模型 / 调权重都改 config，`services` 不动。

## 失败矩阵

| 情况 | 判定 | 处理 | 对外 |
|---|---|---|---|
| 连接失败 / DNS | `UpstreamError(kind="connect")` | **直接换下一个候选**（同域名重试价值低） | 502/503 |
| 429 | `retryable=True` + `Retry-After` | 按上游给的等待时间退避后重试 | 429 + `Retry-After` |
| 5xx | `retryable=True` | 同候选重试，耗尽后降级 | 502 / 503 |
| 4xx（401/400/404） | `retryable=False` | 不重试、不降级 | 502 `upstream_*` |
| 结构化不合约 | `StructuredOutputError` | 追加 strict 指令重试一次，仍失败 | 502 + `details.reason` |
| 参数不合法 | Pydantic | 不出门 | 400 `invalid_request` + `param` |
| 未知别名 | `ModelRouter.candidates` | 不出门 | 404 `model_not_found` |
| 能力不匹配 | `ModelRouter.candidates` | 跳过该路径；全不匹配则 503 | 503 `route_capability_mismatch` |
| 内容拒答 | `finish_reason=content_filter` | **不重试、不换模型绕过** | 422 `content_filtered` |
| 结构化不合约 | 提取 + 有限修复 + Schema | 追加 strict 指令重试一次 | 502 `structured_output_invalid` + `details` |

三条不变量：

1. 上游发出之前能判的错 → 4xx，0 次调用、0 成本。
2. 流式一旦向客户端吐出字节，绝不换模型重写。
3. 不合约的结构化输出不进入业务层。

## 熔断

同一 provider 连续失败达到 `circuit_failure_threshold`（默认 3）后冷却
`circuit_cooldown_seconds`（默认 15s），期间 `candidates()` 跳过它；
全部都在冷却时仍然放行（避免永久黑洞）。

## 账本、TTFT 与指标（SQLite）

`data/gateway.db` 三张表：

| 表 | 内容 |
|---|---|
| `calls` | 每次上游调用：request/run/step/call id、requested/resolved model、provider、prompt name/version/**hash**、input/output/cached/reasoning tokens、cost、**TTFT**、generation、latency、attempts、fallback、finish_reason、structured_ok、error_code、http_status、route_candidates/route_skipped |
| `route_decisions` | 每次选路：primary、候选顺序、**被跳过者与原因**（可被 Eval 回放） |
| `idempotency` | `Idempotency-Key` → 响应缓存（TTL 内回放，避免重复计费） |

- **TTFT 以第一个有业务含义的 delta 为准**（不是连接建立），非流式记 `null`。
- `GET /v1/usage` 看明细与 totals，`GET /metrics` 看聚合（错误率、P50/P95/P99、TTFT 分位）。
- 默认只存元数据，**不存 Prompt 与消息正文**；调用方身份只保留 `key:xxx***xxx` 指纹。

## 资源边界：限流 + 并发 + 幂等

| 机制 | 说明 |
|---|---|
| 令牌桶限流 | 按 API Key / IP 分桶，`requests_per_minute` + `burst` |
| **在途并发上限** | `limits.max_concurrency`；QPS 限制"每秒进来多少"，并发限制"同时挂着多少"，后者才真正保护上游 |
| 排队超时 | `limits.queue_timeout_seconds`，超时直接 429 而不是无限等 |
| 幂等 | 请求带 `Idempotency-Key`，TTL 内重复请求直接回放（`x-idempotent-replay: 1`），不重复计费；并发相同 key 用 SQLite 锁等待；流式请求也会保存事件帧并可回放 |

## 安全

- 网关鉴权：`GATEWAY_API_KEYS=a,b` 开启，校验 `Authorization: Bearer ***
- 上游密钥只存在 `ProviderConfig.api_key`（`SecretStr`），`/v1/models` 只暴露 `api_key_env` 与域名。
- 错误信息、日志统一过 `mask_text`：`sk-*`、`Bearer`、`api-key:***

## 限流

令牌桶，按 API Key（或来源 IP）分桶：`GATEWAY_RATE_LIMIT_ENABLED=1` 开启，
`RPM` 控制平均速率，`BURST` 控制突发量，超限返回 429 + `Retry-After`。

## 测试

```bash
pytest -q     # 109 passed
```

| 文件 | 覆盖 |
|---|---|
| `tests/test_strategy.py` | 全部离线用例：透传、Prompt 注入、5xx 重试、429 Retry-After、连接失败优先降级、全失败 503、熔断、结构化输出、流式透传与首块前降级、幂等、鉴权、限流、YAML、SSE 事件补发、预算护栏、Prompt 灰度分流 |

全部离线：`httpx.MockTransport` 假上游，不访问真实供应商、不真 sleep。

## 已知边界

- 账本是单进程内存 + JSONL，多副本需换 Redis/DB。
- 限流是单进程内存实现（接口已抽象，可换 Redis）。
- 只实现了 OpenAI Chat Completions 与 Responses 的最小子集，未覆盖 attachments / tools 流式增量。
- 配置只支持 env 或 `GATEWAY_CONFIG` 指向的 JSON，未做热更新。




---

## 怎么应用

### 1. 用现成 OpenAI SDK 接入（零改造）

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",     # 指向网关，不是供应商
    api_key="<GATEWAY_API_KEYS 里的那把>",     # 网关的 key，不是供应商 key
)

resp = client.chat.completions.create(
    model="general",                          # 平台别名，不是 deepseek-chat
    messages=[{"role": "user", "content": "退货运费谁承担？"}],
)
print(resp.choices[0].message.content)
```

业务代码里从此**没有供应商 base_url、没有供应商 key、没有重试逻辑**——这三样都在网关里。

### 2. 用平台扩展（模板 + 结构化输出）

```python
resp = client.chat.completions.create(
    model="general",
    messages=[{"role": "user", "content": "我的订单三天没发货"}],
    extra_body={
        "prompt": {"name": "triage", "version": "v3", "variables": {"product": "极客商城"}},
        "response_schema": {
            "type": "object",
            "required": ["category", "priority", "need_human"],
            "properties": {"category": {"type": "string"},
                           "priority": {"type": "string"},
                           "need_human": {"type": "boolean"}},
        },
    },
)
print(resp.model_dump()["gateway"]["parsed"])       # 已过本地 Schema 校验
print(resp.model_dump()["gateway"]["prompt_hash"])  # 这次行为对应哪个 Prompt 版本
```

> 响应体里多了一个 `gateway` 对象（requested/resolved 模型、TTFT、cost、prompt hash、parsed），
> 对 OpenAI 客户端是无害的附加字段；同时这些值也放在 `x-gateway-*` 响应头里。

### 3. 接 Agent Harness（让 trace 串成一条链）

Agent Loop 每一轮带两个 header：

```bash
curl -X POST localhost:8000/v1/chat/completions \
  -H 'x-run-id: run_20261104_01' \
  -H 'x-step-id: step_3' \
  -H 'x-request-id: call_3a' \
  -d '{"model":"general","messages":[...]}'
```

一次 Loop Step 有多次模型调用时，`run_id` 相同、`step_id` 相同、`call_id` 不同，
`/v1/usage` 与日志按 `run_id` 就能还原整条链路——这就是"Loop 的 trace"和"Gateway 的 trace"的缝合点。

流式的终态：

```
content.delta ... → 最后一条 data: {"gateway": {...}}   ← 成功
content.delta ... → data: {"error": {...}}              ← 中断（不换模型重写）
```

### 4. 换供应商 / 调流量（只改 YAML）

```bash
cp gateway.example.yaml gateway.yaml
export GATEWAY_CONFIG=gateway.yaml
```

```yaml
routes:
  general:
    entries:
      - {provider: deepseek,        model: deepseek-chat, weight: 3}
      - {provider: openai-strict,   model: gpt-4o-mini,   weight: 1}
```

- 想灰度：把新 provider 的 `weight` 调小，先吃 1/10 流量；
- 想全切：把老 provider 的条目删掉；
- 想按能力路由：`strict-json` 这类别名里只放支持 `json_schema` 的供应商，Router 会自动跳过不满足的。

### 5. 观测与排障

```bash
curl -s localhost:8000/healthz            # 熔断状态 + 并发配置
curl -s localhost:8000/metrics            # 错误率 / P50/P95/P99 / TTFT 分位
curl -s localhost:8000/v1/usage | jq      # 最近调用明细（含 prompt hash、cost、ttft）
curl -s localhost:8000/v1/route-decisions # 这次为什么走了 p2、p1 为什么被跳过
```

三个问题的标准查法：

| 问题 | 看哪里 |
|---|---|
| 这次为什么慢？ | `calls.ttft_ms` vs `generation_ms` vs `latency_ms`：TTFT 高 = 上游排队/首包慢；generation 高 = 模型吐字慢 |
| 这次为什么走了备用？ | `route_candidates` 顺序 + `route_skipped` 原因 + `attempts` |
| 这次为什么贵？ | `calls.cost_usd` + input/output/cached tokens + prompt 版本 |

### 6. 部署

```bash
docker compose up --build          # 需要设置 DEEPSEEK_API_KEY
curl localhost:8000/healthz
```

`docker-compose.yml` 挂载 `./data` 持久化 SQLite，`gateway.yaml` 只读挂载。

### 7. 上线前 checklist

- [ ] `GATEWAY_API_KEYS` 已配置（否则网关等于裸奔）
- [ ] `limits.max_concurrency` 按上游配额设（并发比 QPS 更接近真实瓶颈）
- [ ] `circuit.failure_threshold / cooldown` 与告警阈值对齐
- [ ] `data/` 在持久卷上，且纳入备份（账本是计费依据）
- [ ] 备用 provider 用**不同 key 或不同供应商**，否则同一故障域降级无效
- [ ] 当前限流/熔断/幂等状态已落 SQLite，可跨进程共享；超大规模部署再换 Redis

