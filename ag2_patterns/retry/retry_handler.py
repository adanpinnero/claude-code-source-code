"""
Retry Handler
=============
Reintentos, fallbacks y backoff exponencial para llamadas al LLM.

Fuente original (TypeScript):
  - src/services/api/withRetry.ts   — withRetry(), getRetryDelay(), FallbackTriggeredError
  - src/services/api/errors.ts      — categorizeRetryableAPIError, is529Error

Patrones extraídos:
  1. Backoff exponencial con jitter (base=500ms, max=32s).
  2. Límites de reintentos configurables (default=10).
  3. Reintentos en 429/529 (rate limit / overloaded).
  4. Fallback de modelo: si el primario falla N veces, se cambia al fallback.
  5. Errores 400 de contexto overflow → ajusta max_tokens y reintenta.
  6. `CannotRetryError` cuando se agotan todos los intentos.
  7. `FallbackTriggeredError` cuando se activa el modelo de reserva.

La implementación Python usa `tenacity` como base + wrappers sobre AG2.
"""

from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass
from typing import Any, Callable, TypeVar

from tenacity import (
    RetryError,
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
    wait_random,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")

# ---------------------------------------------------------------------------
# Constants (mirrors withRetry.ts)
# ---------------------------------------------------------------------------

DEFAULT_MAX_RETRIES = 10
BASE_DELAY_MS = 500          # 500 ms base
MAX_DELAY_MS = 32_000        # 32 s cap
FLOOR_OUTPUT_TOKENS = 3_000
MAX_529_RETRIES = 3          # fallback to secondary model after this many 529s


# ---------------------------------------------------------------------------
# Custom exceptions (mirrors withRetry.ts error classes)
# ---------------------------------------------------------------------------

class CannotRetryError(Exception):
    """Raised when all retry attempts are exhausted."""
    def __init__(self, original_error: Exception, context: "RetryContext") -> None:
        super().__init__(str(original_error))
        self.original_error = original_error
        self.context = context


class FallbackTriggeredError(Exception):
    """Raised when the primary model hits MAX_529_RETRIES and a fallback exists."""
    def __init__(self, original_model: str, fallback_model: str) -> None:
        super().__init__(f"Model fallback: {original_model} → {fallback_model}")
        self.original_model = original_model
        self.fallback_model = fallback_model


# ---------------------------------------------------------------------------
# Retry context
# ---------------------------------------------------------------------------

@dataclass
class RetryContext:
    """Mutable context shared across retry attempts."""
    model: str
    max_tokens_override: int | None = None
    fallback_triggered: bool = False
    attempt: int = 0
    consecutive_529s: int = 0


# ---------------------------------------------------------------------------
# Error classification (mirrors categorizeRetryableAPIError in errors.ts)
# ---------------------------------------------------------------------------

def is_rate_limit_error(exc: Exception) -> bool:
    """429 Too Many Requests."""
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    return status == 429


def is_overload_error(exc: Exception) -> bool:
    """529 Overloaded — Anthropic-specific."""
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    msg = str(exc)
    return status == 529 or "overloaded_error" in msg


def is_context_overflow_error(exc: Exception) -> bool:
    """400 with 'input length and max_tokens exceed context limit'."""
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    msg = str(exc)
    return status == 400 and "exceed context limit" in msg


def is_transient_error(exc: Exception) -> bool:
    """Any error that warrants a retry attempt."""
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    if is_rate_limit_error(exc) or is_overload_error(exc):
        return True
    if status in (408, 409):  # timeout, conflict
        return True
    if isinstance(status, int) and status >= 500:
        return True
    import socket
    if isinstance(exc, (ConnectionError, TimeoutError, socket.timeout)):
        return True
    return False


def parse_context_overflow(exc: Exception) -> dict[str, int] | None:
    """
    Extract {input_tokens, max_tokens, context_limit} from 400 overflow error.
    Mirrors parseMaxTokensContextOverflowError() in withRetry.ts.
    """
    import re
    msg = str(exc)
    pattern = r"input length and `max_tokens` exceed context limit: (\d+) \+ (\d+) > (\d+)"
    m = re.search(pattern, msg)
    if not m:
        return None
    return {
        "input_tokens": int(m.group(1)),
        "max_tokens": int(m.group(2)),
        "context_limit": int(m.group(3)),
    }


# ---------------------------------------------------------------------------
# Backoff calculation (mirrors getRetryDelay() in withRetry.ts)
# ---------------------------------------------------------------------------

def get_retry_delay(
    attempt: int,
    retry_after_seconds: float | None = None,
    max_delay_ms: float = MAX_DELAY_MS,
) -> float:
    """
    Returns delay in seconds.
    If retry_after_seconds is given (from Retry-After header), use it.
    Otherwise: exponential backoff with jitter.
    """
    if retry_after_seconds is not None:
        return retry_after_seconds

    base_ms = min(BASE_DELAY_MS * (2 ** (attempt - 1)), max_delay_ms)
    jitter = random.random() * 0.25 * base_ms
    return (base_ms + jitter) / 1000.0  # convert to seconds


# ---------------------------------------------------------------------------
# Core retry wrapper
# ---------------------------------------------------------------------------

class RetryHandler:
    """
    Drop-in retry wrapper for AG2 LLM calls.

    Mirrors withRetry() from withRetry.ts, translating the TypeScript
    async generator pattern to a Python synchronous wrapper.

    Usage:
        handler = RetryHandler(
            max_retries=10,
            fallback_model="claude-haiku-4-5",
        )
        result = handler.run(lambda: my_llm_call(model=ctx.model, ...))
    """

    def __init__(
        self,
        max_retries: int = DEFAULT_MAX_RETRIES,
        fallback_model: str | None = None,
        on_retry: Callable[[int, Exception, float], None] | None = None,
    ) -> None:
        self.max_retries = max_retries
        self.fallback_model = fallback_model
        self.on_retry = on_retry  # callback(attempt, error, delay_s)

    def run(
        self,
        operation: Callable[["RetryContext"], T],
        context: RetryContext | None = None,
    ) -> T:
        """
        Execute `operation(ctx)` with automatic retries.

        The operation receives a RetryContext so it can read/adjust
        context.model and context.max_tokens_override between attempts.
        """
        ctx = context or RetryContext(model="unknown")
        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 2):
            ctx.attempt = attempt
            try:
                return operation(ctx)
            except Exception as exc:
                last_error = exc
                logger.debug("Attempt %d failed: %s", attempt, exc)

                # Context overflow: adjust max_tokens and retry
                overflow = parse_context_overflow(exc)
                if overflow:
                    available = max(0, overflow["context_limit"] - overflow["input_tokens"] - 1000)
                    if available < FLOOR_OUTPUT_TOKENS:
                        raise CannotRetryError(exc, ctx) from exc
                    ctx.max_tokens_override = max(FLOOR_OUTPUT_TOKENS, available)
                    logger.info("Adjusted max_tokens to %d due to context overflow", ctx.max_tokens_override)
                    continue

                # 529 overloaded — track for fallback
                if is_overload_error(exc):
                    ctx.consecutive_529s += 1
                    if ctx.consecutive_529s >= MAX_529_RETRIES and self.fallback_model:
                        raise FallbackTriggeredError(ctx.model, self.fallback_model) from exc

                # Non-retryable error
                if not is_transient_error(exc):
                    raise CannotRetryError(exc, ctx) from exc

                # Exhausted retries
                if attempt > self.max_retries:
                    break

                # Calculate delay
                retry_after: float | None = None
                headers = getattr(exc, "headers", {}) or {}
                ra = headers.get("retry-after") if isinstance(headers, dict) else None
                if ra:
                    try:
                        retry_after = float(ra)
                    except ValueError:
                        pass

                delay = get_retry_delay(attempt, retry_after)
                logger.info("Retry %d/%d in %.1fs: %s", attempt, self.max_retries, delay, exc)

                if self.on_retry:
                    self.on_retry(attempt, exc, delay)

                time.sleep(delay)

        raise CannotRetryError(last_error or RuntimeError("Unknown error"), ctx)


# ---------------------------------------------------------------------------
# Model fallback orchestrator
# ---------------------------------------------------------------------------

class ModelFallbackOrchestrator:
    """
    Manages primary → fallback model transitions.

    When the primary model triggers FallbackTriggeredError (too many 529s),
    this orchestrator switches to the fallback and retries the operation.

    Mirrors the fallback model logic in withRetry.ts.
    """

    def __init__(
        self,
        primary_model: str,
        fallback_model: str | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ) -> None:
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self._active_model = primary_model
        self._handler = RetryHandler(
            max_retries=max_retries,
            fallback_model=fallback_model,
        )

    @property
    def active_model(self) -> str:
        return self._active_model

    def run(self, operation: Callable[[RetryContext], T]) -> T:
        """
        Run operation, handling model fallback transparently.
        """
        ctx = RetryContext(model=self._active_model)
        try:
            return self._handler.run(operation, ctx)
        except FallbackTriggeredError as e:
            if not self.fallback_model:
                raise
            logger.warning("Switching to fallback model: %s → %s", e.original_model, e.fallback_model)
            self._active_model = e.fallback_model
            ctx = RetryContext(model=self._active_model)
            # Retry with fallback model (fresh retry count)
            fallback_handler = RetryHandler(max_retries=self._handler.max_retries)
            return fallback_handler.run(operation, ctx)


# ---------------------------------------------------------------------------
# tenacity-based decorator (alternative API)
# ---------------------------------------------------------------------------

def with_tenacity_retry(
    max_attempts: int = DEFAULT_MAX_RETRIES,
    reraise: bool = True,
) -> Callable:
    """
    Decorator using tenacity for transient error retries.
    Simpler alternative to RetryHandler for cases where you don't need
    fallback model switching.

    Example:
        @with_tenacity_retry(max_attempts=5)
        def call_llm(prompt: str) -> str:
            return client.chat(prompt)
    """
    def decorator(fn: Callable) -> Callable:
        import functools

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            for attempt in Retrying(
                retry=retry_if_exception(is_transient_error),
                stop=stop_after_attempt(max_attempts),
                wait=wait_exponential(
                    multiplier=BASE_DELAY_MS / 1000,
                    min=BASE_DELAY_MS / 1000,
                    max=MAX_DELAY_MS / 1000,
                ) + wait_random(0, 1),
                reraise=reraise,
            ):
                with attempt:
                    return fn(*args, **kwargs)
        return wrapper
    return decorator


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # Simulate a flaky function
    call_count = 0

    def flaky_operation(ctx: RetryContext) -> str:
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            err = Exception("Service Unavailable")
            err.status_code = 503  # type: ignore[attr-defined]
            raise err
        return f"Success on attempt {ctx.attempt} with model {ctx.model}"

    handler = RetryHandler(max_retries=5)
    result = handler.run(flaky_operation, RetryContext(model="claude-sonnet-4-6"))
    print(f"\nResult: {result}")
    print(f"Total calls: {call_count}")

    # Test delay calculation
    for i in range(1, 6):
        delay = get_retry_delay(i)
        print(f"Attempt {i} delay: {delay:.2f}s")
