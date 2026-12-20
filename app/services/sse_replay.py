"""SSE 事件分帧与续传辅助。

- `SseFramer` 把上游任意切分的文本块还原成完整 SSE 帧；
- 路由层为每帧分配 `stream_id:seq` 并写入 SQLite；
- 客户端带 `Last-Event-ID` 重新请求 `/v1/streams/{stream_id}` 时只补发缺失帧。
"""

from __future__ import annotations


class SseFramer:
    """按空行（``\\n\\n`` 或 ``\\r\\n\\r\\n``）切分，未结束的尾部留到下一次。"""

    def __init__(self) -> None:
        self.buffer = ""

    def feed(self, chunk: str) -> list[str]:
        if not chunk:
            return []
        self.buffer += chunk
        frames: list[str] = []
        while True:
            idx, sep_len = _next_delimiter(self.buffer)
            if idx < 0:
                break
            frame = self.buffer[:idx].strip("\r\n")
            self.buffer = self.buffer[idx + sep_len :]
            if frame.strip():
                frames.append(frame)
        return frames

    def flush(self) -> list[str]:
        tail = self.buffer.strip("\r\n")
        self.buffer = ""
        return [tail] if tail.strip() else []


def _next_delimiter(text: str) -> tuple[int, int]:
    candidates = []
    for delim in ("\n\n", "\r\n\r\n"):
        idx = text.find(delim)
        if idx >= 0:
            candidates.append((idx, len(delim)))
    return min(candidates) if candidates else (-1, 0)


def attach_event_id(frame: str, event_id: str) -> str:
    """在帧首加/替换 `id:` 行，保留 data/event 行原样。"""
    lines = [line for line in frame.strip("\r\n").splitlines() if not line.startswith("id:")]
    return "\n".join([f"id: {event_id}", *lines]) + "\n\n"


def last_seq_from_event_id(raw: str | None) -> int:
    """接受 `sid:3`、`3`；解析失败按 0 处理。"""
    if not raw:
        return 0
    token = raw.rsplit(":", 1)[-1].strip()
    try:
        return max(0, int(token))
    except ValueError:
        return 0
