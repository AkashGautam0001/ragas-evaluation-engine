"""
────────────────────────────────────────────────────────────────
One place to build OpenAI clients and define the retry policy.

Retry policy
  • Retry ONLY transient failures: rate limits (429), timeouts,
    connection errors and 5xx server errors.
  • Fail immediately on permanent errors (bad key, bad request,
    model not found): retrying them only wastes time and quota.
  • The SDK's own retries are disabled (max_retries=0) so the two
    layers don't multiply into a dozen attempts per request.
"""

from __future__ import annotations

import logging

from openai import (
    APIConnectionError,  # includes APITimeoutError
    AsyncOpenAI,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from src.configs.settings import settings

TRANSIENT_OPENAI_ERRORS: tuple[type[Exception], ...] = (
    RateLimitError,
    APIConnectionError,
    InternalServerError,
)


def make_openai_client() -> OpenAI:
    """Create an OpenAI client; raises ConfigurationError if no API key is set."""
    return OpenAI(
        api_key=settings.require_openai_key(),
        timeout=settings.openai_timeout_seconds,
        max_retries=0,  # retries are handled by `transient_retry`
    )


def make_async_openai_client() -> AsyncOpenAI:
    """
    Async client for RAGAS judge calls. RAGAS drives the requests itself,
    so here the SDK's built-in retries (which only retry transient errors)
    are used instead of `transient_retry`.
    """
    return AsyncOpenAI(
        api_key=settings.require_openai_key(),
        timeout=settings.openai_timeout_seconds,
        max_retries=settings.openai_max_retries,
    )


def transient_retry(logger: logging.Logger):
    """
    Decorator: retry transient OpenAI errors with jittered exponential
    back-off, then re-raise the original exception (not a RetryError).
    """
    return retry(
        retry=retry_if_exception_type(TRANSIENT_OPENAI_ERRORS),
        stop=stop_after_attempt(settings.openai_max_retries + 1),
        wait=wait_random_exponential(multiplier=1, max=30),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
