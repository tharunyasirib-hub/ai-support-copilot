"""Model routing: the fine-tuned Llama-3 first, GPT-4o when it fails.

The primary model is cheaper and tuned on domain data, so it serves by default. A circuit
breaker stops sending traffic to it after repeated failures (timeouts, 5xx, invalid structured
output) and retries it after a cooldown, so an outage on the GPU pool degrades cost, not uptime.
"""

import logging
import time
from dataclasses import dataclass, field

from support_agent.llm import Draft, RouteDecision, SupportLLM

log = logging.getLogger(__name__)


@dataclass
class CircuitBreaker:
    max_failures: int = 3
    cooldown_s: float = 30.0
    clock: callable = time.monotonic
    failures: int = 0
    opened_at: float | None = None

    @property
    def is_open(self) -> bool:
        if self.opened_at is None:
            return False
        if self.clock() - self.opened_at >= self.cooldown_s:
            return False  # half-open: let one request try the primary again
        return True

    def record_success(self) -> None:
        self.failures, self.opened_at = 0, None

    def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.max_failures:
            self.opened_at = self.clock()


@dataclass
class RouterStats:
    primary: int = 0
    fallback: int = 0
    primary_errors: int = 0
    by_reason: dict = field(default_factory=dict)


class FallbackLLM:
    """Implements the agent's ``SupportLLM`` protocol over a primary and a fallback model."""

    def __init__(
        self,
        primary: SupportLLM | None,
        fallback: SupportLLM,
        breaker: CircuitBreaker | None = None,
    ):
        self.primary = primary
        self.fallback = fallback
        self.breaker = breaker or CircuitBreaker()
        self.stats = RouterStats()

    def _call(self, method: str, *args):
        if self.primary is not None and not self.breaker.is_open:
            try:
                result = getattr(self.primary, method)(*args)
                self.breaker.record_success()
                self.stats.primary += 1
                return result
            except Exception as exc:  # any failure on the primary path falls back
                self.breaker.record_failure()
                self.stats.primary_errors += 1
                reason = type(exc).__name__
                self.stats.by_reason[reason] = self.stats.by_reason.get(reason, 0) + 1
                log.warning(
                    "primary model failed; using fallback",
                    extra={"method": method, "error": reason},
                )
        self.stats.fallback += 1
        return getattr(self.fallback, method)(*args)

    def route(self, question: str, context: dict, allowed: list[str]) -> RouteDecision:
        return self._call("route", question, context, allowed)

    def draft(self, question: str, kb_docs, account) -> Draft:
        return self._call("draft", question, kb_docs, account)
