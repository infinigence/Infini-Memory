"""Bounded retries; authentication and invalid inputs are never retried."""

import logging
import time
from collections.abc import Callable
from typing import Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from multimodal_memory.runtime.concurrency import AdaptiveConcurrency

T = TypeVar("T")
LOGGER = logging.getLogger("multimodal_memory")


ProviderFailureLabel = Literal[
    "content_filter", "content_policy_violation", "invalid_parameter", "invalid_request",
    "invalid_api_key", "authentication_error", "rate_limit_exceeded", "insufficient_quota",
    "server_error", "unknown",
]


class ServiceFailureDetails(BaseModel):
    """Bounded service metadata without provider messages or request contents."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    http_status: int | None = Field(default=None, ge=100, le=599)
    category: Literal[
        "transport", "authentication", "content_filter", "invalid_request",
        "rate_limit", "server_error", "unknown",
    ]
    provider_code: ProviderFailureLabel | None = None
    provider_type: ProviderFailureLabel | None = None


class ServiceError(RuntimeError):
    """Redacted external-service failure with an explicit retry category."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        congested: bool = False,
        details: ServiceFailureDetails | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.congested = congested
        self.details = details


def call_with_retry(
    operation: Callable[[], T],
    attempts: int,
    controller: AdaptiveConcurrency | None = None,
) -> T:
    """Retry only known transient failures, preserving non-service exceptions."""
    for attempt in range(attempts):
        if controller:
            controller.acquire()
        success = False
        congested = False
        try:
            result = operation()
            success = True
            return result
        except ServiceError as exc:
            congested = exc.congested
            if not exc.retryable or attempt + 1 == attempts:
                raise
            delay = min(0.5 * 2**attempt, 15)
            LOGGER.warning(
                "Transient service failure; retry %d/%d in %.1fs",
                attempt + 1,
                attempts,
                delay,
            )
        finally:
            if controller:
                controller.release(
                    success=success,
                    congested=congested,
                    delay=min(0.5 * 2**attempt, 15),
                )
        # Only a retryable nonterminal ServiceError reaches this point.
        # Backoff does not represent an active request and must not hold a slot.
        if not controller or not congested:
            time.sleep(min(0.5 * 2**attempt, 15))
    raise RuntimeError("unreachable retry state")
