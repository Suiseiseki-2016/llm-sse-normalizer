"""Unit tests for AnthropicSSENormalizer, ChatCompletionsSSENormalizer, and payload rewrites."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_sse_normalizer import (  # noqa: E402
    AnthropicSSENormalizer,
    ChatCompletionsSSENormalizer,
    rewrite_responses_payload,
)


def _extract_data_json(raw_sse: bytes) -> list[dict]:
    objs: list[dict] = []
    for line in raw_sse.decode("utf-8").splitlines():
        if line.startswith("data:"):
            payload = line[5:].strip()
            if payload and payload != "[DONE]":
                objs.append(json.loads(payload))
    return objs


class TestAnthropicSSENormalizer(unittest.TestCase):
    def test_remaps_non_contiguous_indices_and_drops_phantom_and_dup_stops(self) -> None:
        norm = AnthropicSSENormalizer()
        events = (
            b'event: message_start\ndata: {"type":"message_start","message":{"id":"m1"}}\n\n'
            b'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}\n\n'
            b'event: content_block_delta\ndata: {"type":"content_block_delta","index":9,"delta":{"type":"text_delta","text":"orphan"}}\n\n'
            b'event: content_block_stop\ndata: {"type":"content_block_stop","index":2}\n\n'
            b'event: content_block_start\ndata: {"type":"content_block_start","index":3,"content_block":{"type":"tool_use","id":"t1","name":"read"}}\n\n'
            b'event: content_block_delta\ndata: {"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":"{}"}}\n\n'
            b'event: content_block_stop\ndata: {"type":"content_block_stop","index":3}\n\n'
            b'event: content_block_stop\ndata: {"type":"content_block_stop","index":3}\n\n'
        )
        out = norm.feed(events) + norm.flush()
        objs = _extract_data_json(out)
        self.assertEqual(
            [(o["type"], o.get("index")) for o in objs],
            [
                ("message_start", None),
                ("content_block_start", 0),
                ("content_block_start", 1),
                ("content_block_delta", 1),
                ("content_block_stop", 1),
            ],
        )

    def test_crlf_delimiters_and_tiny_chunk_streaming(self) -> None:
        norm = AnthropicSSENormalizer()
        events = (
            b'event: content_block_start\r\ndata: {"type":"content_block_start","index":2,"content_block":{"type":"text","text":""}}\r\n\r\n'
            b'event: content_block_delta\r\ndata: {"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"ok"}}\r\n\r\n'
            b'event: content_block_stop\r\ndata: {"type":"content_block_stop","index":2}\r\n\r\n'
        )
        chunks = [norm.feed(events[i : i + 3]) for i in range(0, len(events), 3)]
        chunks.append(norm.flush())
        out = b"".join(chunks)
        objs = _extract_data_json(out)
        self.assertEqual([(o["type"], o["index"]) for o in objs], [
            ("content_block_start", 0),
            ("content_block_delta", 0),
            ("content_block_stop", 0),
        ])
        self.assertIn(b"\r\n\r\n", out)


class TestChatCompletionsSSENormalizer(unittest.TestCase):
    def test_separates_parallel_tool_calls_with_ids_reusing_index_zero(self) -> None:
        norm = ChatCompletionsSSENormalizer()
        events = (
            b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_0","function":{"name":"read","arguments":""}}]}}]}\n\n'
            b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":null,"function":{"arguments":"{\\"a\\":1}"}}]}}]}\n\n'
            b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"read","arguments":""}}]}}]}\n\n'
            b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":null,"function":{"arguments":"{\\"b\\":2}"}}]}}]}\n\n'
            b"data: [DONE]\n\n"
        )
        out = norm.feed(events) + norm.flush()
        objs = _extract_data_json(out)
        indices = [o["choices"][0]["delta"]["tool_calls"][0]["index"] for o in objs]
        self.assertEqual(indices, [0, 0, 1, 1])
        self.assertIn(b"data: [DONE]\n\n", out)

    def test_separates_idless_parallel_tool_calls_by_name_after_streamed_args(self) -> None:
        norm = ChatCompletionsSSENormalizer()
        events = (
            b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"grep","arguments":"{\\"q\\":\\"x\\"}"}}]}}]}\n\n'
            b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"grep","arguments":"{\\"q\\":\\"y\\"}"}}]}}]}\n\n'
        )
        out = norm.feed(events) + norm.flush()
        objs = _extract_data_json(out)
        self.assertEqual([o["choices"][0]["delta"]["tool_calls"][0]["index"] for o in objs], [0, 1])

    def test_multi_choice_isolation_and_tiny_chunks(self) -> None:
        norm = ChatCompletionsSSENormalizer()
        events = (
            b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c0_a","function":{"name":"ls","arguments":"{}"}}]}}]}\r\n\r\n'
            b'data: {"choices":[{"index":1,"delta":{"tool_calls":[{"index":0,"id":"c1_a","function":{"name":"ls","arguments":"{}"}}]}}]}\r\n\r\n'
            b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c0_b","function":{"name":"cat","arguments":"{}"}}]}}]}\r\n\r\n'
        )
        chunks = [norm.feed(events[i : i + 5]) for i in range(0, len(events), 5)]
        chunks.append(norm.flush())
        objs = _extract_data_json(b"".join(chunks))
        self.assertEqual(objs[0]["choices"][0]["delta"]["tool_calls"][0]["index"], 0)
        self.assertEqual(objs[1]["choices"][0]["delta"]["tool_calls"][0]["index"], 0)
        self.assertEqual(objs[2]["choices"][0]["delta"]["tool_calls"][0]["index"], 1)


class TestResponsesPayloadRewrite(unittest.TestCase):
    def test_rewrites_developer_role_and_apply_patch_tool(self) -> None:
        payload = json.dumps(
            {
                "model": "demo-model-pro",
                "input": [
                    {"role": "developer", "content": "Be concise."},
                    {"role": "user", "content": "Fix bug."},
                ],
                "tools": [
                    {"type": "custom", "name": "apply_patch", "description": "Edit file"},
                    {"type": "function", "name": "run_tests"},
                ],
            }
        ).encode("utf-8")
        rewritten = json.loads(rewrite_responses_payload(payload).decode("utf-8"))
        self.assertEqual(rewritten["input"][0]["role"], "system")
        self.assertEqual(rewritten["input"][1]["role"], "user")
        self.assertEqual(len(rewritten["tools"]), 2)
        self.assertEqual(rewritten["tools"][0]["type"], "function")
        self.assertEqual(rewritten["tools"][0]["name"], "apply_patch")
        self.assertEqual(rewritten["tools"][0]["parameters"]["required"], ["input"])
        self.assertEqual(rewritten["tools"][1]["name"], "run_tests")


if __name__ == "__main__":
    unittest.main()
