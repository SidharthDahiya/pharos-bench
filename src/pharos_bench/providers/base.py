"""Base async provider interface, per-provider semaphore/RPM limiter, backoff, and call budgets."""

from __future__ import annotations

import asyncio
import logging
import random
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TypeVar

from pharos_bench.config import ModelConfig

logger = logging.getLogger(__name__)
T = TypeVar("T")


class ProviderError(RuntimeError):
    """Non-retryable provider error (400/401/403/404)."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class TransientProviderError(ProviderError):
    """Retryable transient error (5xx, timeouts, network blips)."""


class RateLimitError(TransientProviderError):
    """HTTP 429 rate-limit or daily quota exhaustion error."""

    def __init__(
        self,
        message: str,
        retry_after_seconds: float | None = None,
        is_daily_quota: bool = False,
    ) -> None:
        super().__init__(message, status_code=429)
        self.retry_after_seconds = retry_after_seconds
        self.is_daily_quota = is_daily_quota


class BudgetExhaustedError(RuntimeError):
    """Raised when --max-calls ceiling is reached cleanly."""


@dataclass(slots=True)
class ProviderResponse:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    raw_model: str
    finish_reason: str | None = None
    reasoning_tokens: int = 0


class CallBudget:
    """Async-safe strict LLM call counter enforcing --max-calls."""

    def __init__(self, max_calls: int | None = None) -> None:
        self.max_calls = max_calls
        self._used = 0
        self._lock = asyncio.Lock()

    @property
    def used(self) -> int:
        return self._used

    @property
    def remaining(self) -> int | None:
        if self.max_calls is None:
            return None
        return max(0, self.max_calls - self._used)

    async def acquire_slot(self, n: int = 1) -> None:
        async with self._lock:
            if self.max_calls is not None and self._used + n > self.max_calls:
                raise BudgetExhaustedError(
                    f"Reached --max-calls limit ({self.max_calls}); checkpoint preserved."
                )
            self._used += n


class AsyncProviderLimiter:
    """Per-provider concurrency semaphore + RPM pacer + jittered exponential backoff."""

    def __init__(
        self,
        max_concurrency: int = 2,
        rpm: int = 8,
        max_retries: int = 5,
        base_backoff_s: float = 2.0,
        max_backoff_s: float = 60.0,
        enable_rpm_pacing: bool = True,
    ) -> None:
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._rpm_lock = asyncio.Lock()
        self._min_interval_s = (60.0 / rpm) if (enable_rpm_pacing and rpm > 0) else 0.0
        self._last_start_monotonic = 0.0
        self.max_retries = max_retries
        self.base_backoff_s = base_backoff_s
        self.max_backoff_s = max_backoff_s

    async def _pace_rpm(self) -> None:
        if self._min_interval_s <= 0:
            return
        async with self._rpm_lock:
            now = time.monotonic()
            wait_s = self._min_interval_s - (now - self._last_start_monotonic)
            if wait_s > 0:
                await asyncio.sleep(wait_s)
            self._last_start_monotonic = time.monotonic()

    async def execute(self, fn: Callable[[], Awaitable[T]]) -> T:
        attempt = 0
        while True:
            async with self._semaphore:
                await self._pace_rpm()
                try:
                    return await fn()
                except RateLimitError as exc:
                    if exc.is_daily_quota or attempt >= self.max_retries:
                        raise
                    delay = self._compute_delay(attempt, exc.retry_after_seconds)
                    logger.warning(
                        "429 rate limit (attempt %d/%d); sleeping %.2fs: %s",
                        attempt + 1,
                        self.max_retries,
                        delay,
                        exc,
                    )
                except TransientProviderError as exc:
                    if attempt >= self.max_retries:
                        raise
                    delay = self._compute_delay(attempt, None)
                    logger.warning(
                        "Transient provider error (attempt %d/%d); sleeping %.2fs: %s",
                        attempt + 1,
                        self.max_retries,
                        delay,
                        exc,
                    )
            await asyncio.sleep(delay)
            attempt += 1

    def _compute_delay(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None and retry_after > 0:
            return min(retry_after, self.max_backoff_s)
        exp = self.base_backoff_s * (2**attempt)
        jitter = random.uniform(0.0, min(0.5, exp * 0.25))
        return min(exp + jitter, self.max_backoff_s)


def parse_retry_after(header_val: str | None) -> float | None:
    if not header_val:
        return None
    try:
        val = float(header_val.strip())
        return val if val >= 0 else None
    except ValueError:
        return None


def looks_like_daily_quota(body_text: str) -> bool:
    lower = body_text.lower()
    markers = (
        "requests per day",
        "daily limit",
        "generate_content_free_tier_requests",
        "rpd",
        "tokens per day",
    )
    return any(m in lower for m in markers)


class ProviderAdapter(ABC):
    """Abstract async chat-completion adapter."""

    def __init__(self, api_key: str, base_url: str, timeout_s: float = 120.0) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    @abstractmethod
    async def generate(
        self,
        model: ModelConfig,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        seed: int | None = None,
    ) -> ProviderResponse:
        """Execute a single chat completion call."""

    async def aclose(self) -> None:
        return None
