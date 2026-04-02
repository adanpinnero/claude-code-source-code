"""
Token Manager
=============
Extrae y traduce la lógica de conteo/estimación de tokens de Claude Code.

Fuente original (TypeScript):
  - src/utils/tokens.ts          — tokenCountWithEstimation, getTokenCountFromUsage
  - src/services/tokenEstimation.ts — roughTokenCountEstimationForMessages

En Claude Code:
  1. Se usa el conteo real de la última respuesta de la API (input+output+cache).
  2. Para mensajes nuevos aún no enviados, se estima con ~4 chars/token.
  3. `tokenCountWithEstimation` es la función canónica para comparar contra umbrales.

En AG2:
  - Usamos tiktoken para la estimación local (más precisa que chars/4).
  - La clase TokenManager envuelve el historial de conversación de AG2
    y expone los mismos métodos que el original TS.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

try:
    import tiktoken

    def _count_tokens_tiktoken(text: str, model: str = "cl100k_base") -> int:
        try:
            enc = tiktoken.get_encoding(model)
        except Exception:
            enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))

except ImportError:
    # Fallback: ~4 chars per token (matches Claude Code's roughTokenCountEstimation)
    def _count_tokens_tiktoken(text: str, model: str = "cl100k_base") -> int:  # type: ignore[misc]
        return max(1, len(text) // 4)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class TokenUsage:
    """
    Mirrors the Usage type from @anthropic-ai/sdk.
    input_tokens + cache tokens + output_tokens = full context window size.
    """
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0

    @property
    def total_context_tokens(self) -> int:
        """Full context window at the time of this API call."""
        return (
            self.input_tokens
            + self.cache_creation_input_tokens
            + self.cache_read_input_tokens
            + self.output_tokens
        )


@dataclass
class MessageRecord:
    """
    A single turn in the conversation history.
    role: 'user' | 'assistant' | 'system' | 'tool'
    usage: filled in after an assistant API response.
    """
    role: str
    content: str | list[dict[str, Any]]
    usage: TokenUsage | None = None
    message_id: str | None = None  # groups parallel tool-call splits


# ---------------------------------------------------------------------------
# Core token manager
# ---------------------------------------------------------------------------

class TokenManager:
    """
    Manages token counting for an AG2 conversation.

    Mirrors Claude Code's canonical tokenCountWithEstimation():
      - Uses last known API usage as the base (exact).
      - Estimates tokens for messages added since (tiktoken or chars/4).

    Usage:
        tm = TokenManager(context_limit=200_000)
        tm.add_message(MessageRecord(role="user", content="Hello"))
        tm.record_api_usage(TokenUsage(input_tokens=10, output_tokens=5))
        print(tm.current_token_count())
        print(tm.tokens_remaining())
    """

    def __init__(
        self,
        context_limit: int = 200_000,
        encoding: str = "cl100k_base",
    ) -> None:
        self.context_limit = context_limit
        self.encoding = encoding
        self._messages: list[MessageRecord] = []
        self._last_usage: TokenUsage | None = None
        self._last_usage_index: int = -1  # index in _messages where usage was recorded

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def add_message(self, msg: MessageRecord) -> None:
        self._messages.append(msg)

    def add_messages(self, msgs: list[MessageRecord]) -> None:
        self._messages.extend(msgs)

    def record_api_usage(self, usage: TokenUsage, message_index: int | None = None) -> None:
        """
        Store actual token counts from an API response.
        message_index: index of the assistant message that triggered this usage.
        """
        self._last_usage = usage
        self._last_usage_index = (
            message_index if message_index is not None else len(self._messages) - 1
        )

    # ------------------------------------------------------------------
    # Queries — mirrors tokens.ts API
    # ------------------------------------------------------------------

    def current_token_count(self) -> int:
        """
        Canonical context window size (tokenCountWithEstimation equivalent).
        = last_api_usage.total + rough_estimate_of_new_messages_after_that_point
        """
        if self._last_usage is None:
            return self._rough_estimate_all()

        after_idx = self._last_usage_index + 1
        new_msgs = self._messages[after_idx:]
        return self._last_usage.total_context_tokens + self._rough_estimate(new_msgs)

    def tokens_remaining(self) -> int:
        return max(0, self.context_limit - self.current_token_count())

    def utilization_pct(self) -> float:
        """0.0–100.0 percent of context window used."""
        return 100.0 * self.current_token_count() / self.context_limit

    def exceeds_threshold(self, threshold_pct: float = 80.0) -> bool:
        """True when the context window is above the given utilisation %."""
        return self.utilization_pct() >= threshold_pct

    def last_output_tokens(self) -> int:
        """Output tokens from the most recent API call only."""
        return self._last_usage.output_tokens if self._last_usage else 0

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _rough_estimate(self, messages: list[MessageRecord]) -> int:
        """
        Mirrors roughTokenCountEstimationForMessages() in tokenEstimation.ts.
        Uses tiktoken if available, else chars/4.
        """
        total = 0
        for msg in messages:
            content = msg.content
            if isinstance(content, str):
                total += _count_tokens_tiktoken(content, self.encoding)
            elif isinstance(content, list):
                total += _count_tokens_tiktoken(
                    json.dumps(content, ensure_ascii=False), self.encoding
                )
        return total

    def _rough_estimate_all(self) -> int:
        return self._rough_estimate(self._messages)

    # ------------------------------------------------------------------
    # Budget helpers (mirrors tokenBudget.ts)
    # ------------------------------------------------------------------

    @staticmethod
    def parse_token_budget(text: str) -> int | None:
        """
        Parse shorthand token budgets from user text.
        Examples: "+500k", "use 2M tokens", "+1.5b"
        Mirrors parseTokenBudget() from tokenBudget.ts.
        """
        import re
        multipliers = {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000}
        patterns = [
            r"^\s*\+(\d+(?:\.\d+)?)\s*(k|m|b)\b",
            r"\s\+(\d+(?:\.\d+)?)\s*(k|m|b)\s*[.!?]?\s*$",
            r"\b(?:use|spend)\s+(\d+(?:\.\d+)?)\s*(k|m|b)\s*tokens?\b",
        ]
        for pat in patterns:
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                value, suffix = float(m.group(1)), m.group(2).lower()
                return int(value * multipliers[suffix])
        return None

    @staticmethod
    def budget_continuation_message(pct: float, turn_tokens: int, budget: int) -> str:
        """Mirrors getBudgetContinuationMessage() from tokenBudget.ts."""
        return (
            f"Stopped at {pct:.0f}% of token target "
            f"({turn_tokens:,} / {budget:,}). Keep working — do not summarize."
        )


# ---------------------------------------------------------------------------
# Utility: estimate tokens for AG2-style message dicts
# ---------------------------------------------------------------------------

def estimate_message_list_tokens(
    messages: list[dict[str, Any]],
    encoding: str = "cl100k_base",
) -> int:
    """
    Estimate total tokens for a list of AG2/OpenAI-format messages.
    Each message is a dict with at least 'role' and 'content' keys.
    """
    total = 0
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            total += _count_tokens_tiktoken(content, encoding)
        elif isinstance(content, list):
            total += _count_tokens_tiktoken(json.dumps(content), encoding)
    return total


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    tm = TokenManager(context_limit=200_000)

    # Simulate a conversation turn
    tm.add_message(MessageRecord(role="user", content="Write a Python quicksort."))
    tm.add_message(MessageRecord(
        role="assistant",
        content="def quicksort(arr): ...",
    ))
    tm.record_api_usage(TokenUsage(input_tokens=150, output_tokens=80))
    tm.add_message(MessageRecord(role="user", content="Add type hints."))

    print(f"Context used:  {tm.current_token_count():,} tokens")
    print(f"Remaining:     {tm.tokens_remaining():,} tokens")
    print(f"Utilisation:   {tm.utilization_pct():.2f}%")
    print(f"Needs compact: {tm.exceeds_threshold(80.0)}")

    budget = TokenManager.parse_token_budget("+500k")
    print(f"Parsed budget: {budget:,}")
