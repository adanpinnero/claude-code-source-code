"""
Context Window Manager
======================
Controla la ventana de contexto para agentes AG2: detecta cuándo está llena
y dispara compactación/resumen progresivo.

Fuente original (TypeScript):
  - src/services/compact/compact.ts        — lógica de autocompact
  - src/services/compact/autoCompact.ts    — umbrales y triggers
  - src/utils/context.ts                   — COMPACT_MAX_OUTPUT_TOKENS
  - src/utils/tokens.ts                    — tokenCountWithEstimation

Patrones clave extraídos:
  1. Umbral de compactación configurable (default ~80 % del contexto).
  2. Compactación mediante un agente "summarizer" que condensa el historial.
  3. TransformChatHistory de AG2 como mecanismo de truncado.
  4. Boundary marker: inserta un mensaje especial al compactar para que el
     agente sepa dónde empieza el contexto "limpio".
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable

from .token_manager import TokenManager, TokenUsage, estimate_message_list_tokens

# ---------------------------------------------------------------------------
# Constants (mirrors src/utils/context.ts)
# ---------------------------------------------------------------------------

COMPACT_MAX_OUTPUT_TOKENS = 8_192   # max tokens for the summary itself
DEFAULT_COMPACT_THRESHOLD_PCT = 80.0  # trigger compact at 80% full


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class CompactBoundary:
    """
    Marks where a compaction happened in the message history.
    Mirrors createCompactBoundaryMessage() in utils/messages.ts.
    """
    summary: str
    original_message_count: int
    tokens_before: int
    tokens_after: int

    def as_system_message(self) -> dict[str, Any]:
        return {
            "role": "system",
            "content": (
                f"[COMPACT BOUNDARY] Previous conversation summarized.\n"
                f"Messages condensed: {self.original_message_count}\n"
                f"Tokens before: {self.tokens_before:,} → after: {self.tokens_after:,}\n\n"
                f"## Summary of prior context\n{self.summary}"
            ),
        }


@dataclass
class AutoCompactCircuitBreaker:
    """
    Skips compaction after >= max_consecutive_failures consecutive failures.
    Mirrors the circuit-breaker pattern in autoCompact.ts.
    """
    max_consecutive_failures: int = 3
    consecutive_failures: int = 0
    total_compactions: int = 0
    total_failures: int = 0

    def should_skip(self) -> bool:
        return self.consecutive_failures >= self.max_consecutive_failures

    def record_success(self) -> None:
        self.consecutive_failures = 0
        self.total_compactions += 1

    def record_failure(self) -> None:
        self.consecutive_failures += 1
        self.total_failures += 1


@dataclass
class ContextWindowConfig:
    """Configuration for ContextWindowManager."""
    context_limit: int = 200_000
    compact_threshold_pct: float = DEFAULT_COMPACT_THRESHOLD_PCT
    # How many messages to keep verbatim after compaction (recent tail)
    keep_last_n_messages: int = 10
    # Max tokens to use for the compaction summary
    compact_max_output_tokens: int = COMPACT_MAX_OUTPUT_TOKENS
    # Model encoding name for tiktoken
    encoding: str = "cl100k_base"

    @property
    def effective_context_window(self) -> int:
        """Usable context = limit - 20_000 (mirrors autoCompact.ts)."""
        return self.context_limit - 20_000

    @property
    def auto_compact_threshold(self) -> int:
        """Compact triggers at effective_context_window - 13_000."""
        return self.effective_context_window - 13_000

    @property
    def blocking_limit(self) -> int:
        """Hard block if token count exceeds effective_context_window - 3_000."""
        return self.effective_context_window - 3_000


# ---------------------------------------------------------------------------
# Core context window manager
# ---------------------------------------------------------------------------

class ContextWindowManager:
    """
    Manages context window capacity for an AG2 agent loop.

    Responsibilities:
      - Track current token count (exact from API + estimation for new msgs).
      - Detect when compaction is needed (threshold exceeded).
      - Execute progressive summarization via a dedicated compactor agent.
      - Insert compact boundary markers into message history.
      - Expose AG2 transform_messages-compatible hook.

    Usage:
        config = ContextWindowConfig(context_limit=200_000)
        manager = ContextWindowManager(config, llm_config=llm_config)

        # In agent loop — call before each API request:
        messages = manager.maybe_compact(messages)

        # After receiving API response:
        manager.record_usage(TokenUsage(input_tokens=5000, output_tokens=200))
    """

    def __init__(
        self,
        config: ContextWindowConfig | None = None,
        llm_config: dict[str, Any] | None = None,
        on_compact: Callable[[CompactBoundary], None] | None = None,
    ) -> None:
        self.config = config or ContextWindowConfig()
        self.llm_config = llm_config
        self.on_compact = on_compact  # optional callback when compaction fires
        self._token_manager = TokenManager(
            context_limit=self.config.context_limit,
            encoding=self.config.encoding,
        )
        self._compact_count = 0
        self.circuit_breaker = AutoCompactCircuitBreaker()

    # ------------------------------------------------------------------
    # Main interface
    # ------------------------------------------------------------------

    def record_usage(self, usage: TokenUsage, message_index: int | None = None) -> None:
        """Call after each API response to record exact token counts."""
        self._token_manager.record_api_usage(usage, message_index)

    def needs_compact(self, messages: list[dict[str, Any]]) -> bool:
        """True when the estimated context is above the compact threshold."""
        estimated = estimate_message_list_tokens(
            messages, self.config.encoding
        )
        pct = 100.0 * estimated / self.config.context_limit
        return pct >= self.config.compact_threshold_pct

    def maybe_compact(
        self,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        If context window is above threshold, compact and return new message list.
        Otherwise return messages unchanged.

        This is the AG2 equivalent of the autoCompact trigger in compact.ts.
        """
        if not self.needs_compact(messages):
            return messages
        return self._compact(messages)

    # ------------------------------------------------------------------
    # Compaction
    # ------------------------------------------------------------------

    def _compact(
        self,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Summarize the older portion of history and replace with a compact boundary.

        Strategy (mirrors Claude Code):
          1. Keep the last N messages verbatim (recent context).
          2. Summarize everything before that tail.
          3. Replace with: [compact_boundary_msg] + tail.
        """
        keep = self.config.keep_last_n_messages
        to_summarize = messages[:-keep] if len(messages) > keep else []
        tail = messages[-keep:] if len(messages) > keep else messages

        if not to_summarize:
            return messages

        if self.circuit_breaker.should_skip():
            return messages  # breaker open — skip compaction

        tokens_before = estimate_message_list_tokens(messages, self.config.encoding)
        try:
            summary = self._summarize(to_summarize)
            self.circuit_breaker.record_success()
        except Exception:
            self.circuit_breaker.record_failure()
            summary = self._naive_summary(to_summarize)
        self._compact_count += 1

        boundary = CompactBoundary(
            summary=summary,
            original_message_count=len(to_summarize),
            tokens_before=tokens_before,
            tokens_after=0,  # filled below
        )
        compacted = [boundary.as_system_message()] + tail
        tokens_after = estimate_message_list_tokens(compacted, self.config.encoding)
        boundary.tokens_after = tokens_after

        if self.on_compact:
            self.on_compact(boundary)

        return compacted

    def _summarize(self, messages: list[dict[str, Any]]) -> str:
        """
        Use a summarizer LLM agent to condense the message history.
        Falls back to a simple string summary if no llm_config is provided.
        """
        if not self.llm_config:
            return self._naive_summary(messages)

        try:
            from autogen import AssistantAgent, UserProxyAgent  # type: ignore

            summarizer = AssistantAgent(
                name="summarizer",
                llm_config={
                    **self.llm_config,
                    "max_tokens": self.config.compact_max_output_tokens,
                },
                system_message=(
                    "You are a conversation summarizer. "
                    "Given a list of messages, produce a dense, factual summary "
                    "that preserves all decisions made, files modified, "
                    "commands run, and open questions. "
                    "Be concise but complete. Output plain text, no markdown headers."
                ),
                human_input_mode="NEVER",
                max_consecutive_auto_reply=1,
            )
            proxy = UserProxyAgent(
                name="summary_proxy",
                human_input_mode="NEVER",
                code_execution_config=False,
                max_consecutive_auto_reply=0,
            )
            history_text = self._messages_to_text(messages)
            prompt = f"Summarize this conversation history:\n\n{history_text}"
            proxy.initiate_chat(summarizer, message=prompt, max_turns=1)
            last = summarizer.last_message()
            return last.get("content", self._naive_summary(messages)) if last else self._naive_summary(messages)
        except Exception:
            return self._naive_summary(messages)

    @staticmethod
    def _naive_summary(messages: list[dict[str, Any]]) -> str:
        lines = []
        for m in messages:
            role = m.get("role", "?")
            content = m.get("content", "")
            if isinstance(content, list):
                content = " ".join(
                    block.get("text", "") if isinstance(block, dict) else str(block)
                    for block in content
                )
            lines.append(f"[{role}]: {str(content)[:200]}")
        return "\n".join(lines)

    @staticmethod
    def _messages_to_text(messages: list[dict[str, Any]]) -> str:
        parts = []
        for m in messages:
            role = m.get("role", "?")
            content = m.get("content", "")
            if isinstance(content, list):
                content = " ".join(
                    b.get("text", "") if isinstance(b, dict) else str(b)
                    for b in content
                )
            parts.append(f"{role.upper()}: {content}")
        return "\n\n".join(parts)

    # ------------------------------------------------------------------
    # AG2 TransformChatHistory-compatible hook
    # ------------------------------------------------------------------

    def transform_messages_hook(
        self,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Drop-in for AG2's transform_messages hook.
        Register with:
            agent.register_hook("process_message_before_send", manager.transform_messages_hook)
        """
        return self.maybe_compact(messages)

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        return {
            "compact_count": self._compact_count,
            "context_limit": self.config.context_limit,
            "threshold_pct": self.config.compact_threshold_pct,
            "circuit_breaker": {
                "consecutive_failures": self.circuit_breaker.consecutive_failures,
                "total_compactions": self.circuit_breaker.total_compactions,
                "total_failures": self.circuit_breaker.total_failures,
                "is_open": self.circuit_breaker.should_skip(),
            },
        }


# ---------------------------------------------------------------------------
# Standalone truncation helpers (AG2 transform_messages compatible)
# ---------------------------------------------------------------------------

def truncate_messages_to_fit(
    messages: list[dict[str, Any]],
    max_tokens: int,
    keep_system: bool = True,
    encoding: str = "cl100k_base",
) -> list[dict[str, Any]]:
    """
    Greedily drop oldest non-system messages until within max_tokens.
    Mirrors the truncation strategy in compact.ts.
    """
    result = copy.copy(messages)
    system_msgs = [m for m in result if m.get("role") == "system"] if keep_system else []
    non_system = [m for m in result if m.get("role") != "system"]

    while estimate_message_list_tokens(result, encoding) > max_tokens and len(non_system) > 1:
        non_system.pop(0)  # remove oldest non-system message
        result = system_msgs + non_system

    return result


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    config = ContextWindowConfig(
        context_limit=1_000,      # tiny for demo
        compact_threshold_pct=50.0,
        keep_last_n_messages=2,
    )
    manager = ContextWindowManager(config=config)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a coding assistant."},
        {"role": "user", "content": "Write a binary search function."},
        {"role": "assistant", "content": "def binary_search(arr, target): ..."},
        {"role": "user", "content": "Now add error handling."},
        {"role": "assistant", "content": "def binary_search(arr, target):\n  if not arr: raise ValueError..."},
        {"role": "user", "content": "Write unit tests for it."},
    ]

    print(f"Before: {estimate_message_list_tokens(messages)} tokens")
    print(f"Needs compact: {manager.needs_compact(messages)}")
    compacted = manager.maybe_compact(messages)
    print(f"After:  {estimate_message_list_tokens(compacted)} tokens")
    print(f"Messages: {len(messages)} → {len(compacted)}")
