"""End-to-end HTTP socket tests for NormalizingProxyServer."""

from __future__ import annotations

import json
from pathlib import Path
import socket
import sys
import threading
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_sse_normalizer import ProxyConfig, create_proxy_server  # noqa: E402


def recv_until_eof(sock: socket.socket) -> bytes:
    chunks: list[bytes] = []
    while True:
        data = sock.recv(65536)
        if not data:
            break
        chunks.append(data)
    return b"".join(chunks)


def read_http_response(raw: bytes) -> tuple[int, dict[str, str], bytes]:
    head, _, body = raw.partition(b"\r\n\r\n")
    lines = head.decode("latin-1").split("\r\n")
    status = int(lines[0].split(" ", 2)[1])
    headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return status, headers, body


class ProxyHarness:
    """Runs an isolated mock upstream socket + NormalizingProxyServer on ephemeral ports."""

    def __init__(self, upstream_handler, **config_overrides) -> None:
        self.upstream_handler = upstream_handler
        self.up_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.up_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.up_sock.bind(("127.0.0.1", 0))
        self.up_sock.listen(32)
        self.up_port = self.up_sock.getsockname()[1]

        self._stop = False
        self._up_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._up_thread.start()

        self.logs: list[str] = []
        cfg = ProxyConfig(
            listen_host="127.0.0.1",
            listen_port=0,
            upstream_host="127.0.0.1",
            upstream_port=self.up_port,
            **config_overrides,
        )
        self.srv = create_proxy_server(cfg, log_fn=self.logs.append)
        self.port = self.srv.server_address[1]
        self._srv_thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self._srv_thread.start()

    def _accept_loop(self) -> None:
        while not self._stop:
            try:
                self.up_sock.settimeout(0.2)
                conn, _ = self.up_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            t = threading.Thread(target=self.upstream_handler, args=(conn,), daemon=True)
            t.start()

    def close(self) -> None:
        self._stop = True
        self.srv.shutdown()
        self.srv.server_close()
        try:
            self.up_sock.close()
        except OSError:
            pass


class TestNormalizingProxyServer(unittest.TestCase):
    def test_post_upstream_disconnect_returns_502_no_deadlock(self) -> None:
        h = ProxyHarness(lambda conn: conn.close())
        try:
            body = b'{"model":"demo-model-pro","messages":[{"role":"user","content":"ok"}]}'
            req = (
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\n"
                b"Connection: keep-alive\r\n"
                + f"Content-Length: {len(body)}\r\n\r\n".encode()
                + body
            )
            with socket.create_connection(("127.0.0.1", h.port), timeout=2.0) as s:
                s.sendall(req)
                raw = recv_until_eof(s)

            status, headers, resp_body = read_http_response(raw)
            self.assertEqual(status, 502)
            self.assertEqual(headers.get("connection"), "close")
            self.assertEqual(json.loads(resp_body.decode("utf-8"))["error"]["code"], "upstream_unavailable")
        finally:
            h.close()

    def test_post_upstream_timeout_returns_504(self) -> None:
        release = threading.Event()

        def hang(conn: socket.socket) -> None:
            try:
                conn.settimeout(2.0)
                conn.recv(4096)
                release.wait(timeout=1.5)
            finally:
                conn.close()

        h = ProxyHarness(hang, upstream_timeout=0.25)
        try:
            body = b'{"model":"demo-model-pro","messages":[{"role":"user","content":"ok"}]}'
            req = (
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\nContent-Type: application/json\r\n"
                + f"Content-Length: {len(body)}\r\n\r\n".encode()
                + body
            )
            t0 = time.monotonic()
            with socket.create_connection(("127.0.0.1", h.port), timeout=2.0) as s:
                s.sendall(req)
                raw = recv_until_eof(s)
            self.assertLess(time.monotonic() - t0, 1.5)
            status, headers, resp_body = read_http_response(raw)
            self.assertEqual(status, 504)
            self.assertEqual(headers.get("connection"), "close")
            self.assertEqual(json.loads(resp_body.decode("utf-8"))["error"]["code"], "upstream_timeout")
        finally:
            release.set()
            h.close()

    def test_sse_streaming_no_4kb_buffering_and_end_to_end_normalization(self) -> None:
        first_seen = threading.Event()

        def send_tiny_sse_chunks(conn: socket.socket) -> None:
            try:
                conn.settimeout(2.0)
                conn.recv(4096)
                evt1 = b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c0","function":{"name":"read","arguments":"{\\"a\\":1}"}}]}}]}\n\n'
                evt2 = b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"read","arguments":"{\\"b\\":2}"}}]}}]}\n\ndata: [DONE]\n\n'
                hdr = (
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/event-stream; charset=utf-8\r\n"
                    b"Transfer-Encoding: chunked\r\n\r\n"
                )
                conn.sendall(hdr + f"{len(evt1):x}\r\n".encode() + evt1 + b"\r\n")
                first_seen.wait(timeout=2.0)
                conn.sendall(f"{len(evt2):x}\r\n".encode() + evt2 + b"\r\n0\r\n\r\n")
            finally:
                conn.close()

        h = ProxyHarness(send_tiny_sse_chunks)
        try:
            body = b'{"model":"demo-model-fast","stream":true,"messages":[{"role":"user","content":"hi"}]}'
            req = (
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\nContent-Type: application/json\r\n"
                + f"Content-Length: {len(body)}\r\n\r\n".encode()
                + body
            )
            with socket.create_connection(("127.0.0.1", h.port), timeout=2.5) as s:
                s.sendall(req)
                buf = b""
                t0 = time.monotonic()
                while b'"id":"c0"' not in buf:
                    chunk = s.recv(4096)
                    self.assertTrue(chunk, f"EOF before first SSE event: {buf!r}")
                    buf += chunk
                first_seen.set()
                self.assertLess(time.monotonic() - t0, 1.0)
                buf += recv_until_eof(s)

            self.assertIn(b'"id":"c1"', buf)
            self.assertIn(b'"index":1', buf)
            self.assertIn(b"data: [DONE]", buf)
        finally:
            first_seen.set()
            h.close()

    def test_anthropic_messages_end_to_end_normalization_through_proxy(self) -> None:
        def send_anthropic_sse(conn: socket.socket) -> None:
            try:
                conn.settimeout(2.0)
                conn.recv(4096)
                payload = (
                    b'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}\n\n'
                    b'event: content_block_stop\ndata: {"type":"content_block_stop","index":2}\n\n'
                    b'event: content_block_start\ndata: {"type":"content_block_start","index":3,"content_block":{"type":"text","text":""}}\n\n'
                )
                conn.sendall(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                    + f"Content-Length: {len(payload)}\r\n\r\n".encode()
                    + payload
                )
            finally:
                conn.close()

        h = ProxyHarness(send_anthropic_sse)
        try:
            body = b'{"model":"demo-model-pro","stream":true,"messages":[]}'
            req = (
                b"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                + f"Content-Length: {len(body)}\r\n\r\n".encode()
                + body
            )
            with socket.create_connection(("127.0.0.1", h.port), timeout=2.0) as s:
                s.sendall(req)
                raw = recv_until_eof(s)
            status, _, resp_body = read_http_response(raw)
            self.assertEqual(status, 200)
            decoded = resp_body.decode("utf-8")
            self.assertNotIn('"index":2', decoded)
            self.assertNotIn('"index":3', decoded)
            self.assertIn('"index":1', decoded)
        finally:
            h.close()

    def test_chunked_post_to_responses_rewrites_body(self) -> None:
        captured: dict[str, object] = {}

        def capture(conn: socket.socket) -> None:
            try:
                conn.settimeout(2.0)
                data = b""
                while b"\r\n\r\n" not in data:
                    data += conn.recv(4096)
                head, _, rest = data.partition(b"\r\n\r\n")
                hdrs = {}
                for line in head.decode("latin-1").split("\r\n")[1:]:
                    if ":" in line:
                        k, v = line.split(":", 1)
                        hdrs[k.strip().lower()] = v.strip()
                cl = int(hdrs["content-length"])
                while len(rest) < cl:
                    rest += conn.recv(4096)
                captured["body"] = rest[:cl]
                resp = b'{"ok":true}'
                conn.sendall(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(resp)}\r\n\r\n".encode()
                    + resp
                )
            finally:
                conn.close()

        h = ProxyHarness(capture)
        try:
            payload = json.dumps({
                "model": "demo-model-pro",
                "input": [{"role": "developer", "content": "hi"}],
                "tools": [{"type": "custom", "name": "apply_patch"}],
            }).encode("utf-8")
            mid = len(payload) // 2
            p1, p2 = payload[:mid], payload[mid:]
            req = (
                b"POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n"
                + f"{len(p1):x}\r\n".encode() + p1 + b"\r\n"
                + f"{len(p2):x}\r\n".encode() + p2 + b"\r\n"
                + b"0\r\n\r\n"
            )
            with socket.create_connection(("127.0.0.1", h.port), timeout=2.0) as s:
                s.sendall(req)
                raw = recv_until_eof(s)
            status, _, _ = read_http_response(raw)
            self.assertEqual(status, 200)
            sent = json.loads(captured["body"].decode("utf-8"))
            self.assertEqual(sent["input"][0]["role"], "system")
            self.assertEqual(sent["tools"][0]["type"], "function")
        finally:
            h.close()

    def test_get_models_transient_retry_and_preset_injection(self) -> None:
        attempts = {"n": 0}

        def upstream(conn: socket.socket) -> None:
            try:
                conn.settimeout(2.0)
                conn.recv(4096)
                attempts["n"] += 1
                if attempts["n"] == 1:
                    return
                payload = json.dumps({
                    "object": "list",
                    "data": [{"id": "demo-model-pro"}, {"id": "demo-model-fast"}],
                }).encode("utf-8")
                conn.sendall(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(payload)}\r\n\r\n".encode()
                    + payload
                )
            finally:
                conn.close()

        h = ProxyHarness(
            upstream,
            model_order=("demo-model-fast", "demo-model-pro"),
            model_presets={
                "demo-model-fast": {"display_name": "Demo Fast", "context_window": 200000},
                "demo-model-pro": {"display_name": "Demo Pro", "context_window": 200000},
            },
        )
        try:
            with socket.create_connection(("127.0.0.1", h.port), timeout=2.0) as s:
                s.sendall(b"GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
                raw = recv_until_eof(s)
            status, _, body = read_http_response(raw)
            self.assertEqual(status, 200)
            self.assertEqual(attempts["n"], 2)
            parsed = json.loads(body.decode("utf-8"))
            self.assertEqual([d["id"] for d in parsed["data"]], ["demo-model-fast", "demo-model-pro"])
            self.assertEqual([m["slug"] for m in parsed["models"]], ["demo-model-fast", "demo-model-pro"])
        finally:
            h.close()

    def test_per_tenant_rpm_limit_and_rightmost_xff_anti_spoofing(self) -> None:
        def ok(conn: socket.socket) -> None:
            try:
                conn.settimeout(2.0)
                conn.recv(4096)
                resp = b'{"ok":true}'
                conn.sendall(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(resp)}\r\n\r\n".encode()
                    + resp
                )
            finally:
                conn.close()

        h = ProxyHarness(ok, team_post_rpm=3, team_max_concurrent=24, team_rpm_window_seconds=60.0)
        try:
            def post(xff: str) -> tuple[int, dict[str, str], bytes]:
                body = b'{"model":"demo-model-fast","messages":[]}'
                req = (
                    b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                    + f"X-Forwarded-For: {xff}\r\nContent-Length: {len(body)}\r\n\r\n".encode()
                    + body
                )
                with socket.create_connection(("127.0.0.1", h.port), timeout=2.0) as s:
                    s.sendall(req)
                    return read_http_response(recv_until_eof(s))

            for _ in range(3):
                st, _, _ = post("198.51.100.10")
                self.assertEqual(st, 200)

            st4, hdr4, body4 = post("198.51.100.10")
            self.assertEqual(st4, 429)
            self.assertGreaterEqual(int(hdr4["retry-after"]), 1)
            self.assertEqual(json.loads(body4.decode("utf-8"))["error"]["code"], "rate_limit_exceeded")

            # Spoofing leftmost IP must still map to rightmost proxy-appended IP 198.51.100.10
            st5, _, _ = post("203.0.113.99, 198.51.100.10")
            self.assertEqual(st5, 429)

            # Distinct tenant stays isolated
            st_other, _, _ = post("198.51.100.20")
            self.assertEqual(st_other, 200)
        finally:
            h.close()

    def test_per_tenant_concurrency_limit_and_release(self) -> None:
        lock = threading.Lock()
        inflight = {"n": 0}
        both_inflight = threading.Event()
        release = threading.Event()

        def gated(conn: socket.socket) -> None:
            try:
                conn.settimeout(4.0)
                req = conn.recv(8192)
                if b"198.51.100.10" in req:
                    with lock:
                        inflight["n"] += 1
                        if inflight["n"] >= 2:
                            both_inflight.set()
                    release.wait(timeout=3.0)
                resp = b'{"ok":true}'
                conn.sendall(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(resp)}\r\n\r\n".encode()
                    + resp
                )
            finally:
                conn.close()

        h = ProxyHarness(gated, team_post_rpm=180, team_max_concurrent=2)
        try:
            def post(xff: str) -> tuple[int, dict[str, str], bytes]:
                body = b'{"model":"demo-model-fast","messages":[]}'
                req = (
                    b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                    + f"X-Forwarded-For: {xff}\r\nContent-Length: {len(body)}\r\n\r\n".encode()
                    + body
                )
                with socket.create_connection(("127.0.0.1", h.port), timeout=4.0) as s:
                    s.sendall(req)
                    return read_http_response(recv_until_eof(s))

            results: list[tuple[int, dict[str, str], bytes]] = []
            threads = []
            for _ in range(2):
                t = threading.Thread(target=lambda: results.append(post("198.51.100.10")), daemon=True)
                t.start()
                threads.append(t)

            self.assertTrue(both_inflight.wait(timeout=2.0))

            st3, hdr3, body3 = post("198.51.100.10")
            self.assertEqual(st3, 429)
            self.assertEqual(hdr3.get("retry-after"), "2")
            self.assertEqual(json.loads(body3.decode("utf-8"))["error"]["code"], "concurrency_limit_exceeded")

            st_other, _, _ = post("198.51.100.20")
            self.assertEqual(st_other, 200)

            release.set()
            for t in threads:
                t.join(timeout=2.0)
            self.assertEqual([r[0] for r in results], [200, 200])

            st_after, _, _ = post("198.51.100.10")
            self.assertEqual(st_after, 200)
        finally:
            release.set()
            h.close()


if __name__ == "__main__":
    unittest.main()
