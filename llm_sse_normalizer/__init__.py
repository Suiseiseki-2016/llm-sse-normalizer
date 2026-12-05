"""Stateful LLM SSE protocol normalizers and compatibility HTTP proxy."""

from .normalizers import (
    AnthropicSSENormalizer,
    ChatCompletionsSSENormalizer,
    rewrite_responses_payload,
)
from .proxy import NormalizingProxyServer, ProxyConfig, create_proxy_server
from .ratelimit import SlidingWindowRateLimiter

__version__ = "0.1.0"
__all__ = [
    "__version__",
    "AnthropicSSENormalizer",
    "ChatCompletionsSSENormalizer",
    "NormalizingProxyServer",
    "ProxyConfig",
    "SlidingWindowRateLimiter",
    "create_proxy_server",
    "rewrite_responses_payload",
]
