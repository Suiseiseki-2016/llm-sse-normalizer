"""Zero-4KB-buffering LLM compatibility reverse proxy using Python stdlib."""

from __future__ import annotations

from dataclasses import dataclass, field
import http.client
import http.server
import json
import socket
import socketserver
import sys
import time
from typing import Callable

from .normalizers import (
    AnthropicSSENormalizer,
    ChatCompletionsSSENormalizer,
    rewrite_responses_payload,
)
from .ratelimit import SlidingWindowRateLimiter


@dataclass(frozen=True)
class ProxyConfig:
    """Runtime configuration for NormalizingProxyServer."""

    listen_host: str = "127.0.0.1"
    listen_port: int = 13002
    upstream_host: str = "127.0.0.1"
    upstream_port: int = 13001
    upstream_timeout: float = 300.0
    models_timeout: float = 15.0
    team_post_rpm: int = 180
    team_max_concurrent: int = 24
    team_rpm_window_seconds: float = 60.0
    rewrite_responses: bool = True
    model_presets: dict[str, dict] = field(default_factory=dict)
    model_order: tuple[str, ...] = ()


class NormalizingProxyServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    """Multi-threaded HTTP/1.1 proxy carrying isolated per-server state."""

    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 256

    def __init__(
        self,
        config: ProxyConfig,
        rate_limiter: SlidingWindowRateLimiter | None = None,
        log_fn: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config
        self.rate_limiter = rate_limiter or SlidingWindowRateLimiter(
            max_rpm=config.team_post_rpm,
            max_concurrent=config.team_max_concurrent,
            window_seconds=config.team_rpm_window_seconds,
        )
        self.log_fn = log_fn or _default_log
        super().__init__((config.listen_host, config.listen_port), NormalizingProxyHandler)


def _default_log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    sys.stderr.write(f"[{ts}] [llm-sse-proxy] {msg}\n")
    sys.stderr.flush()


class NormalizingProxyHandler(http.server.BaseHTTPRequestHandler):
    """HTTP/1.1 handler normalizing streaming SSE events and enforcing fairness."""

    protocol_version = "HTTP/1.1"
    timeout = 60

    server: NormalizingProxyServer

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def _send_json_error(
        self,
        status: int,
        code: str,
        message: str,
        *,
        err_type: str = "proxy_error",
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.close_connection = True
        payload = json.dumps(
            {"error": {"message": message, "type": err_type, "code": code}},
            ensure_ascii=False,
        ).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            if extra_headers:
                for k, v in extra_headers.items():
                    if k.lower() not in ("connection", "content-type", "content-length"):
                        self.send_header(k, v)
            self.end_headers()
            self.wfile.write(payload)
            self.wfile.flush()
        except OSError:
            pass

    def _client_key(self) -> str:
        # Use rightmost X-Forwarded-For entry appended by our trusted edge proxy to defeat spoofing
        xff = (self.headers.get("X-Forwarded-For") or "").strip()
        if xff:
            parts = [p.strip() for p in xff.split(",") if p.strip()]
            if parts:
                return parts[-1]
        return str(self.client_address[0]) if self.client_address else "unknown"

    def _read_request_body(self) -> bytes:
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            chunks: list[bytes] = []
            while True:
                size_line = self.rfile.readline(65536)
                if not size_line:
                    raise ValueError("Unexpected EOF while reading chunked request size")
                size_part = size_line.split(b";", 1)[0].strip()
                chunk_size = int(size_part, 16)
                if chunk_size < 0:
                    raise ValueError("Negative chunk size")
                if chunk_size == 0:
                    while True:
                        trailer = self.rfile.readline(65536)
                        if not trailer or trailer in (b"\r\n", b"\n"):
                            break
                    break
                data = self.rfile.read(chunk_size)
                if len(data) != chunk_size:
                    raise ValueError("Unexpected EOF while reading chunked request data")
                chunks.append(data)
                eol = self.rfile.readline(4)
                if eol not in (b"\r\n", b"\n"):
                    raise ValueError("Missing CRLF after chunk data")
            return b"".join(chunks)

        length = int(self.headers.get("Content-Length", "0"))
        if length < 0:
            raise ValueError("Negative Content-Length")
        return self.rfile.read(length) if length > 0 else b""

    def _enrich_models_payload(self, raw: bytes) -> bytes:
        cfg = self.server.config
        if not cfg.model_order and not cfg.model_presets:
            return raw
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            return raw
        if not isinstance(body, dict) or not isinstance(body.get("data"), list):
            return raw

        data_list = body["data"]
        if cfg.model_order:
            order = list(cfg.model_order)
            data_list.sort(key=lambda item: order.index(item.get("id")) if isinstance(item, dict) and item.get("id") in order else len(order))
            body["data"] = data_list

        if cfg.model_presets:
            models = []
            for idx, item in enumerate(data_list):
                if not isinstance(item, dict) or not item.get("id"):
                    continue
                mid = str(item["id"])
                preset = dict(cfg.model_presets.get(mid, {}))
                preset.setdefault("slug", mid)
                preset.setdefault("display_name", mid)
                preset.setdefault("priority", idx + 1)
                preset.setdefault("supported_in_api", True)
                models.append(preset)
            body["models"] = models

        return json.dumps(body, ensure_ascii=False).encode("utf-8")

    def do_GET(self) -> None:
        self.close_connection = True
        cfg = self.server.config
        headers = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "accept-encoding")}
        raw = b""
        status = 502
        resp_headers: list[tuple[str, str]] = []
        last_exc: Exception | None = None

        for attempt in range(2):
            conn = http.client.HTTPConnection(cfg.upstream_host, cfg.upstream_port, timeout=cfg.models_timeout)
            try:
                conn.request("GET", self.path, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                status = resp.status
                resp_headers = resp.getheaders()
                last_exc = None
                break
            except (OSError, http.client.HTTPException) as exc:
                last_exc = exc
                if attempt == 0:
                    time.sleep(0.2)
            finally:
                conn.close()

        if last_exc is not None:
            self.server.log_fn(f"GET {self.path} failed: {type(last_exc).__name__}: {last_exc}")
            is_timeout = isinstance(last_exc, (TimeoutError, socket.timeout))
            self._send_json_error(
                504 if is_timeout else 502,
                "upstream_timeout" if is_timeout else "upstream_unavailable",
                f"Upstream model gateway error: {type(last_exc).__name__}",
            )
            return

        req_path = self.path.split("?", 1)[0].rstrip("/")
        if status == 200 and req_path == "/v1/models":
            raw = self._enrich_models_payload(raw)

        self.send_response(status)
        content_type = "application/json"
        for k, v in resp_headers:
            if k.lower() == "content-type":
                content_type = v
                break
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()

    def do_POST(self) -> None:
        self.close_connection = True
        cfg = self.server.config

        try:
            body_bytes = self._read_request_body()
        except (ValueError, OSError) as exc:
            self.server.log_fn(f"POST {self.path} invalid body: {type(exc).__name__}: {exc}")
            self._send_json_error(400, "invalid_request_body", f"Invalid request body: {type(exc).__name__}")
            return

        req_path = self.path.split("?", 1)[0].rstrip("/")
        client_key = self._client_key()
        allowed, reject_reason, retry_after = self.server.rate_limiter.acquire(client_key)
        if not allowed:
            should_log, suppressed = self.server.rate_limiter.should_log_reject(client_key, reject_reason)
            if should_log:
                sup_note = f" (+{suppressed} suppressed)" if suppressed else ""
                self.server.log_fn(f"POST {req_path} rejected ({reject_reason}) for {client_key}{sup_note}")
            if reject_reason == "concurrency":
                code = "concurrency_limit_exceeded"
                msg = f"Per-tenant concurrency limit exceeded (max {cfg.team_max_concurrent} concurrent requests)."
            else:
                code = "rate_limit_exceeded"
                msg = f"Per-tenant rate limit exceeded (max {cfg.team_post_rpm} requests per {int(cfg.team_rpm_window_seconds)}s)."
            self._send_json_error(
                429,
                code,
                msg,
                err_type="rate_limit_error",
                extra_headers={"Retry-After": str(retry_after)},
            )
            return

        try:
            if req_path == "/v1/responses" and cfg.rewrite_responses:
                body_bytes = rewrite_responses_payload(body_bytes)

            conn = http.client.HTTPConnection(cfg.upstream_host, cfg.upstream_port, timeout=cfg.upstream_timeout)
            headers = {
                k: v
                for k, v in self.headers.items()
                if k.lower() not in ("host", "content-length", "transfer-encoding", "accept-encoding")
            }
            headers["Content-Length"] = str(len(body_bytes))
            headers_sent = False
            t0 = time.monotonic()

            try:
                conn.request("POST", self.path, body=body_bytes, headers=headers)
                resp = conn.getresponse()
                content_type = (resp.getheader("Content-Type") or "").lower()
                is_sse = "text/event-stream" in content_type

                self.send_response(resp.status)
                for k, v in resp.getheaders():
                    if k.lower() in ("connection", "transfer-encoding", "content-length"):
                        continue
                    self.send_header(k, v)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "close")
                self.end_headers()
                headers_sent = True

                if req_path == "/v1/messages" and is_sse:
                    normalizer: AnthropicSSENormalizer | ChatCompletionsSSENormalizer | None = AnthropicSSENormalizer()
                elif req_path == "/v1/chat/completions" and is_sse:
                    normalizer = ChatCompletionsSSENormalizer()
                else:
                    normalizer = None

                while True:
                    # read1 avoids Python _read_chunked buffering 4 KiB of SSE deltas before flushing
                    chunk = resp.read1(4096) if is_sse else resp.read(16384)
                    if not chunk:
                        break
                    out = normalizer.feed(chunk) if normalizer is not None else chunk
                    if out:
                        self.wfile.write(out)
                        self.wfile.flush()

                if normalizer is not None:
                    rem = normalizer.flush()
                    if rem:
                        self.wfile.write(rem)
                        self.wfile.flush()
            except Exception as exc:
                self.close_connection = True
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                self.server.log_fn(
                    f"POST {req_path} failed (headers_sent={headers_sent}, elapsed={elapsed_ms}ms): "
                    f"{type(exc).__name__}: {exc}"
                )
                if not headers_sent:
                    is_timeout = isinstance(exc, (TimeoutError, socket.timeout))
                    self._send_json_error(
                        504 if is_timeout else 502,
                        "upstream_timeout" if is_timeout else "upstream_unavailable",
                        "Upstream model gateway timed out"
                        if is_timeout
                        else f"Upstream model gateway error: {type(exc).__name__}",
                    )
            finally:
                conn.close()
        finally:
            self.server.rate_limiter.release(client_key)


def create_proxy_server(
    config: ProxyConfig | None = None,
    *,
    log_fn: Callable[[str], None] | None = None,
) -> NormalizingProxyServer:
    """Instantiate a configured NormalizingProxyServer ready to serve_forever()."""
    return NormalizingProxyServer(config or ProxyConfig(), log_fn=log_fn)
