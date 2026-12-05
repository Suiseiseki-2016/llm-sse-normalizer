"""Command-line entry point for llm-sse-proxy."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal

from .proxy import ProxyConfig, create_proxy_server


def load_model_presets(path: Path | None) -> tuple[dict[str, dict], tuple[str, ...]]:
    """Load optional JSON file containing {model_id: preset_dict} or {order, presets}."""
    if path is None:
        return {}, ()
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "presets" in data:
        presets = {str(k): dict(v) for k, v in dict(data.get("presets", {})).items()}
        order = tuple(str(x) for x in data.get("order", ()))
        return presets, order
    if isinstance(data, dict):
        return {str(k): dict(v) for k, v in data.items()}, tuple(str(k) for k in data.keys())
    raise ValueError("Model presets JSON must be an object")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-sse-proxy",
        description="Zero-4KB-buffering LLM streaming proxy with Anthropic & OpenAI SSE normalizers.",
    )
    parser.add_argument("--listen-host", default=os.environ.get("LLM_SSE_LISTEN_HOST", "127.0.0.1"), help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--listen-port", type=int, default=int(os.environ.get("LLM_SSE_LISTEN_PORT", "13002")), help="Bind port (default: 13002)")
    parser.add_argument("--upstream-host", default=os.environ.get("LLM_SSE_UPSTREAM_HOST", "127.0.0.1"), help="Upstream host (default: 127.0.0.1)")
    parser.add_argument("--upstream-port", type=int, default=int(os.environ.get("LLM_SSE_UPSTREAM_PORT", "13001")), help="Upstream port (default: 13001)")
    parser.add_argument("--upstream-timeout", type=float, default=float(os.environ.get("LLM_SSE_UPSTREAM_TIMEOUT", "300")), help="Upstream POST socket timeout in seconds (default: 300)")
    parser.add_argument("--rpm", type=int, default=int(os.environ.get("LLM_SSE_TEAM_POST_RPM", "180")), help="Per-tenant POST RPM limit, 0 disables (default: 180)")
    parser.add_argument("--max-concurrent", type=int, default=int(os.environ.get("LLM_SSE_TEAM_MAX_CONCURRENT", "24")), help="Per-tenant max concurrent POST requests, 0 disables (default: 24)")
    parser.add_argument("--rpm-window", type=float, default=float(os.environ.get("LLM_SSE_TEAM_RPM_WINDOW_SECONDS", "60")), help="Sliding RPM window length in seconds (default: 60)")
    parser.add_argument("--model-presets", type=Path, default=None, help="Optional JSON file defining custom /v1/models ordering and client presets")
    parser.add_argument("--no-rewrite-responses", action="store_true", help="Disable rewriting developer role / apply_patch on /v1/responses")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    presets, order = load_model_presets(args.model_presets)

    config = ProxyConfig(
        listen_host=args.listen_host,
        listen_port=args.listen_port,
        upstream_host=args.upstream_host,
        upstream_port=args.upstream_port,
        upstream_timeout=args.upstream_timeout,
        team_post_rpm=args.rpm,
        team_max_concurrent=args.max_concurrent,
        team_rpm_window_seconds=args.rpm_window,
        rewrite_responses=not args.no_rewrite_responses,
        model_presets=presets,
        model_order=order,
    )

    server = create_proxy_server(config)

    def _shutdown(_signum: int, _frame: object) -> None:
        server.shutdown()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
