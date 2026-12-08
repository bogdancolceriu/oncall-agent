"""Chat model selection. Any LangChain provider works and Gemini is the default."""

from __future__ import annotations

import os

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter

# "latest" aliases follow Google's newest Flash model, so the default does not go stale
DEFAULT_MODEL = "google_genai:gemini-flash-latest"
# the Gemini free tier allows only a few requests a minute, so stay under it by default
DEFAULT_GEMINI_RPS = 0.15


def make_model(spec: str | None = None) -> BaseChatModel:
    """`spec` is "provider:model", e.g. "google_genai:gemini-flash-latest" or "ollama:qwen3:8b".
    ONCALL_MODEL overrides the default and ONCALL_RPS sets a rate limit in requests per second
    (0 turns it off)."""
    spec = spec or os.environ.get("ONCALL_MODEL") or DEFAULT_MODEL
    rps_env = os.environ.get("ONCALL_RPS")
    rps = float(rps_env) if rps_env else (DEFAULT_GEMINI_RPS if spec.startswith("google_genai:") else 0.0)
    kwargs: dict = {"max_retries": 4}
    if rps > 0:
        kwargs["rate_limiter"] = InMemoryRateLimiter(requests_per_second=rps, check_every_n_seconds=0.1,
                                                     max_bucket_size=1)
    return init_chat_model(spec, **kwargs)
