"""Stateful streaming SSE protocol normalizers and request payload rewriters."""

from __future__ import annotations

import json
import re

_SSE_EVENT_DELIM_RE = re.compile(rb"(?:\r\n\r\n|\n\n)")


class _BaseSSENormalizer:
    """Shared byte-chunk SSE frame splitter supporting LF and CRLF delimiters."""

    def __init__(self) -> None:
        self.buf = b""

    def feed(self, chunk: bytes) -> bytes:
        """Ingest raw wire bytes and emit complete normalized SSE events."""
        self.buf += chunk
        out: list[bytes] = []
        while True:
            match = _SSE_EVENT_DELIM_RE.search(self.buf)
            if match is None:
                break
            raw_event = self.buf[: match.start()]
            delim = match.group(0)
            self.buf = self.buf[match.end() :]
            transformed = self._process_event(raw_event)
            if transformed is not None:
                out.append(transformed + delim)
        return b"".join(out)

    def flush(self) -> bytes:
        """Process any trailing buffered event at end-of-stream."""
        if not self.buf:
            return b""
        raw_event = self.buf
        self.buf = b""
        transformed = self._process_event(raw_event)
        return transformed if transformed is not None else b""

    def _process_event(self, raw_event: bytes) -> bytes | None:
        raise NotImplementedError


class AnthropicSSENormalizer(_BaseSSENormalizer):
    """Fix non-contiguous content_block indices and phantom content_block_stop events.

    Upstream OpenAI-to-Anthropic SSE converters often emit non-contiguous indices
    (e.g. 0, 1, 3) when thinking + text + tool_use blocks co-occur, or emit orphan
    deltas / duplicate stops, triggering client crashes such as 'Part of the response
    never arrived'.
    """

    def __init__(self) -> None:
        super().__init__()
        self.index_map: dict[int, int] = {}
        self.started: set[int] = set()
        self.stopped: set[int] = set()

    def _process_event(self, raw_event: bytes) -> bytes | None:
        try:
            text = raw_event.decode("utf-8")
        except UnicodeDecodeError:
            return raw_event

        line_sep = "\r\n" if "\r\n" in text else "\n"
        lines = text.split(line_sep)
        data_indices = [i for i, line in enumerate(lines) if line.startswith("data:")]
        if not data_indices:
            return raw_event

        changed = False
        for data_idx in data_indices:
            data_str = lines[data_idx][5:].strip()
            if not data_str or not data_str.startswith("{"):
                continue
            try:
                obj = json.loads(data_str)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue

            etype = obj.get("type")
            orig_idx = obj.get("index")
            if not isinstance(orig_idx, int):
                continue

            if etype == "content_block_start":
                if orig_idx not in self.index_map:
                    self.index_map[orig_idx] = len(self.index_map)
                self.started.add(orig_idx)
                new_idx = self.index_map[orig_idx]
                if obj.get("index") != new_idx:
                    obj["index"] = new_idx
                    changed = True
            elif etype == "content_block_delta":
                if orig_idx not in self.started:
                    return None
                new_idx = self.index_map[orig_idx]
                if obj.get("index") != new_idx:
                    obj["index"] = new_idx
                    changed = True
            elif etype == "content_block_stop":
                if orig_idx not in self.started or orig_idx in self.stopped:
                    return None
                self.stopped.add(orig_idx)
                new_idx = self.index_map[orig_idx]
                if obj.get("index") != new_idx:
                    obj["index"] = new_idx
                    changed = True
            else:
                continue

            if changed:
                lines[data_idx] = "data: " + json.dumps(obj, ensure_ascii=False, separators=(",", ":"))

        if not changed:
            return raw_event
        return line_sep.join(lines).encode("utf-8")


class _ChatChoiceToolState:
    """Per-choice tool call index mapping state within one Chat Completions stream."""

    def __init__(self) -> None:
        self.id_to_out_idx: dict[str, int] = {}
        self.orig_idx_to_out_idx: dict[int, int] = {}
        self.out_idx_to_name: dict[int, str] = {}
        self.has_streamed_args: set[int] = set()
        self.next_out_idx: int = 0

    def alloc_out_idx(self) -> int:
        out_idx = self.next_out_idx
        self.next_out_idx += 1
        return out_idx

    def normalize_tool_call(self, tc: dict) -> bool:
        raw_idx = tc.get("index")
        orig_idx = raw_idx if isinstance(raw_idx, int) else 0

        raw_id = tc.get("id")
        tc_id = raw_id if isinstance(raw_id, str) and raw_id else None

        fn = tc.get("function")
        raw_name = fn.get("name") if isinstance(fn, dict) else None
        fn_name = raw_name if isinstance(raw_name, str) and raw_name else None
        raw_args = fn.get("arguments") if isinstance(fn, dict) else None

        if tc_id is not None:
            if tc_id not in self.id_to_out_idx:
                self.id_to_out_idx[tc_id] = self.alloc_out_idx()
            out_idx = self.id_to_out_idx[tc_id]
            self.orig_idx_to_out_idx[orig_idx] = out_idx
        elif fn_name is not None:
            cur_out = self.orig_idx_to_out_idx.get(orig_idx)
            if (
                cur_out is None
                or cur_out in self.has_streamed_args
                or (cur_out in self.out_idx_to_name and self.out_idx_to_name[cur_out] != fn_name)
            ):
                out_idx = self.alloc_out_idx()
                self.orig_idx_to_out_idx[orig_idx] = out_idx
            else:
                out_idx = cur_out
        else:
            if orig_idx not in self.orig_idx_to_out_idx:
                self.orig_idx_to_out_idx[orig_idx] = self.alloc_out_idx()
            out_idx = self.orig_idx_to_out_idx[orig_idx]

        if fn_name is not None:
            self.out_idx_to_name[out_idx] = fn_name
        if isinstance(raw_args, str) and raw_args:
            self.has_streamed_args.add(out_idx)

        if tc.get("index") != out_idx:
            tc["index"] = out_idx
            return True
        return False


class ChatCompletionsSSENormalizer(_BaseSSENormalizer):
    """Fix OpenAI Chat Completions SSE streams reusing delta.tool_calls[*].index.

    Some providers emit index=0 across multiple parallel tool calls (call_0, call_1),
    causing coding-agent harnesses and OpenAI SDKs to concatenate separate JSON
    argument strings into a malformed payload such as '{"a":1}{"b":2}'.
    """

    def __init__(self) -> None:
        super().__init__()
        self.choice_states: dict[int, _ChatChoiceToolState] = {}

    def _choice_state(self, choice_idx: int) -> _ChatChoiceToolState:
        state = self.choice_states.get(choice_idx)
        if state is None:
            state = _ChatChoiceToolState()
            self.choice_states[choice_idx] = state
        return state

    def _process_event(self, raw_event: bytes) -> bytes:
        try:
            text = raw_event.decode("utf-8")
        except UnicodeDecodeError:
            return raw_event

        line_sep = "\r\n" if "\r\n" in text else "\n"
        lines = text.split(line_sep)
        data_indices = [i for i, line in enumerate(lines) if line.startswith("data:")]
        if not data_indices:
            return raw_event

        any_line_changed = False
        for data_idx in data_indices:
            data_str = lines[data_idx][5:].strip()
            if not data_str or data_str == "[DONE]" or not data_str.startswith("{"):
                continue
            try:
                obj = json.loads(data_str)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue

            choices = obj.get("choices")
            if not isinstance(choices, list) or not choices:
                continue

            changed = False
            for pos, choice in enumerate(choices):
                if not isinstance(choice, dict):
                    continue
                delta = choice.get("delta")
                if not isinstance(delta, dict):
                    continue
                tool_calls = delta.get("tool_calls")
                if not isinstance(tool_calls, list) or not tool_calls:
                    continue

                raw_cidx = choice.get("index")
                cidx = raw_cidx if isinstance(raw_cidx, int) else pos
                state = self._choice_state(cidx)
                for tc in tool_calls:
                    if isinstance(tc, dict) and state.normalize_tool_call(tc):
                        changed = True

            if changed:
                lines[data_idx] = "data: " + json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
                any_line_changed = True

        if not any_line_changed:
            return raw_event
        return line_sep.join(lines).encode("utf-8")


def rewrite_responses_payload(body_bytes: bytes) -> bytes:
    """Normalize /v1/responses requests for broader upstream OpenAI-compatible backends.

    Converts developer role messages to 'system' and rewrites custom 'apply_patch'
    tool definitions into standard JSON-schema function tools.
    """
    try:
        payload = json.loads(body_bytes.decode("utf-8"))
    except Exception:
        return body_bytes

    if not isinstance(payload, dict):
        return body_bytes

    changed = False
    if isinstance(payload.get("input"), list):
        for item in payload["input"]:
            if isinstance(item, dict) and item.get("role") == "developer":
                item["role"] = "system"
                changed = True

    if isinstance(payload.get("tools"), list):
        new_tools = []
        tools_changed = False
        for tool in payload["tools"]:
            if isinstance(tool, dict) and tool.get("type") not in ("function", None):
                tools_changed = True
                if tool.get("name") == "apply_patch":
                    new_tools.append(
                        {
                            "type": "function",
                            "name": "apply_patch",
                            "description": tool.get("description") or "Apply a patch to files.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "input": {
                                        "type": "string",
                                        "description": "Patch content",
                                    }
                                },
                                "required": ["input"],
                                "additionalProperties": False,
                            },
                            "strict": False,
                        }
                    )
            else:
                new_tools.append(tool)
        if tools_changed:
            payload["tools"] = new_tools
            changed = True

    if not changed:
        return body_bytes
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")
