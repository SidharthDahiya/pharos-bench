"""Provider-agnostic async LLM adapters with rate-limit semaphores and backoff."""

from pharos_bench.providers.base import (
    AsyncProviderLimiter,
    BudgetExhaustedError,
    CallBudget,
    ProviderAdapter,
    ProviderError,
    ProviderResponse,
    RateLimitError,
    TransientProviderError,
)
from pharos_bench.providers.factory import build_provider_adapters, resolve_api_key
from pharos_bench.providers.gemini import GeminiProviderAdapter
from pharos_bench.providers.openai_compat import OpenAICompatibleAdapter

__all__ = [
    "AsyncProviderLimiter",
    "BudgetExhaustedError",
    "CallBudget",
    "GeminiProviderAdapter",
    "OpenAICompatibleAdapter",
    "ProviderAdapter",
    "ProviderError",
    "ProviderResponse",
    "RateLimitError",
    "TransientProviderError",
    "build_provider_adapters",
    "resolve_api_key",
]
