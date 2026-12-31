"""Provider-agnostic async LLM adapters with rate-limit semaphores and backoff."""

from swarm_glass.providers.base import (
    AsyncProviderLimiter,
    BudgetExhaustedError,
    CallBudget,
    ProviderAdapter,
    ProviderError,
    ProviderResponse,
    RateLimitError,
    TransientProviderError,
)
from swarm_glass.providers.factory import build_provider_adapters, resolve_api_key
from swarm_glass.providers.gemini import GeminiProviderAdapter
from swarm_glass.providers.openai_compat import OpenAICompatibleAdapter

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
