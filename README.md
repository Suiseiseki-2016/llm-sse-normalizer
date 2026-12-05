# llm-sse-normalizer

Stateful streaming **SSE protocol normalizers** (`AnthropicSSENormalizer`, `ChatCompletionsSSENormalizer`) and a **zero-4KB-buffering HTTP/1.1 compatibility proxy** built with pure Python 3.10+ standard library.

Extracted from a multi-provider AI coding-agent gateway running behind strict tenant isolation where upstream converters broke Claude Code, Codex CLI, and OpenAI SDK agents mid-stream.

## Protocol Bugs Solved

### 1. Anthropic `/v1/messages` Non-Contiguous `content_block` Indices & Phantom Stops

Some OpenAI-to-Anthropic adapters emit gaps when thinking + text + `tool_use` blocks mix (`0 -> 3`), emit trailing deltas after skipped blocks, or duplicate `content_block_stop` frames. Strict harnesses (such as Claude Code) abort with *"Part of the response never arrived"*.

```text
Upstream (Broken)                      AnthropicSSENormalizer (Normalized)
---------------------------------      ----------------------------------
content_block_start  index: 0   --->   content_block_start  index: 0
content_block_stop   index: 2   --->   (dropped: never started)
content_block_start  index: 3   --->   content_block_start  index: 1
content_block_delta  index: 3   --->   content_block_delta  index: 1
content_block_stop   index: 3   --->   content_block_stop   index: 1
content_block_stop   index: 3   --->   (dropped: duplicate stop)
```

### 2. OpenAI `/v1/chat/completions` Parallel Tool-Call `index: 0` Collision

Several OpenAI-compatible backends reuse `"index": 0` for every parallel call in `delta.tool_calls` (either with distinct `id`s or `id: null` separated only by a new `function.name` after streamed arguments). Downstream SDKs concatenate argument chunks keyed by `index`, turning `{"a":1}` and `{"b":2}` into invalid JSON `{"a":1}{"b":2}`.

```text
Upstream (Broken)                                ChatCompletionsSSENormalizer
--------------------------------------------     ----------------------------
tool_calls[0] index=0 id="call_0" args=...  ---> index=0 id="call_0"
tool_calls[0] index=0 id="call_1" args=...  ---> index=1 id="call_1"
```

### 3. The Hidden Python `http.client` 4 KiB SSE Buffering Trap

In Python's `http.client.HTTPResponse`, calling `resp.read(n)` on a `Transfer-Encoding: chunked` upstream keeps looping until **4 KiB** accumulates or EOF—stalling interactive SSE streams for seconds per token burst. `NormalizingProxyServer` uses `resp.read1(4096)` for `text/event-stream` responses alongside `Cache-Control: no-cache`, `X-Accel-Buffering: no`, and `Connection: close` on every upstream error (`502` / `504` / `429`) so clients never deadlock waiting on keep-alive sockets.

## Library Usage (Zero Dependencies)

Drop either normalizer directly into FastAPI `StreamingResponse`, `httpx`, or stdlib proxies:

```python
from llm_sse_normalizer import AnthropicSSENormalizer, ChatCompletionsSSENormalizer

norm = ChatCompletionsSSENormalizer()
for chunk in upstream_byte_chunks:
    fixed = norm.feed(chunk)
    if fixed:
        downstream.write(fixed)
trailing = norm.flush()
if trailing:
    downstream.write(trailing)
```

## Proxy CLI Usage

```bash
pip install -e .

llm-sse-proxy \
  --listen-host 127.0.0.1 --listen-port 13002 \
  --upstream-host 127.0.0.1 --upstream-port 13001 \
  --rpm 180 --max-concurrent 24
```

Includes:
- Rightmost `X-Forwarded-For` per-tenant sliding-window RPM & in-flight concurrency limiting (`429` + `Retry-After`)
- `/v1/responses` payload normalization (`developer` -> `system`, custom `apply_patch` -> JSON-schema `function`)
- Transient `GET /v1/models` single-retry + optional JSON model-preset injection (`--model-presets`)
- Example systemd unit in [systemd/llm-sse-proxy.service](systemd/llm-sse-proxy.service)

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

## License

[MIT](LICENSE) — Aeolus Wu ([https://www.aeoluswu.info](https://www.aeoluswu.info))
