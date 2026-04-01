"""
Cost Tracker
============
Rastrea el uso de tokens y el coste estimado por turno y por sesión.

Fuente original (TypeScript):
  - src/cost-tracker.ts       — CostTracker, TokenCost, formatCost
  - src/services/api/logging.ts — per-call cost logging
  - src/utils/tokens.ts       — token counting, pricing maps

Patrones clave:
  1. Por-modelo pricing map (input / output / cache-write / cache-read tokens).
  2. Running totals por sesión (input, output, cache, total cost).
  3. formatCost(): formatea el coste para mostrarlo al usuario.
  4. Se integra con TokenManager para obtener conteos exactos post-API.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Per-model pricing (USD per 1M tokens)
# Mirrors the pricing map in cost-tracker.ts / Claude's pricing page
# ---------------------------------------------------------------------------

@dataclass
class ModelPricing:
    """
    Cost per million tokens for a specific model.
    Mirrors TokenCost in cost-tracker.ts.
    """
    input_per_mtok: float       # $/MTok for input/prompt tokens
    output_per_mtok: float      # $/MTok for output/completion tokens
    cache_write_per_mtok: float = 0.0  # $/MTok for cache write (Anthropic prompt caching)
    cache_read_per_mtok: float  = 0.0  # $/MTok for cache read


# Pricing as of 2025 (Claude models + common alternatives)
# Update these as prices change; this is the same pattern as cost-tracker.ts
MODEL_PRICING: dict[str, ModelPricing] = {
    # Claude 4.x
    "claude-opus-4-6":              ModelPricing(15.00, 75.00, 18.75, 1.50),
    "claude-sonnet-4-6":            ModelPricing( 3.00, 15.00,  3.75, 0.30),
    "claude-haiku-4-5-20251001":    ModelPricing( 0.80,  4.00,  1.00, 0.08),
    # Claude 3.x (legacy)
    "claude-3-5-sonnet-20241022":   ModelPricing( 3.00, 15.00,  3.75, 0.30),
    "claude-3-5-haiku-20241022":    ModelPricing( 0.80,  4.00,  1.00, 0.08),
    "claude-3-opus-20240229":       ModelPricing(15.00, 75.00, 18.75, 1.50),
    # OpenAI (for model-agnostic compatibility)
    "gpt-4o":                       ModelPricing( 2.50, 10.00),
    "gpt-4o-mini":                  ModelPricing( 0.15,  0.60),
    "o1":                           ModelPricing(15.00, 60.00),
    "o1-mini":                      ModelPricing( 3.00, 12.00),
    # Ollama / local models — free
    "llama3":                       ModelPricing(0.0, 0.0),
    "mistral":                      ModelPricing(0.0, 0.0),
}

_DEFAULT_PRICING = ModelPricing(3.00, 15.00)  # default to Sonnet pricing if unknown


def get_model_pricing(model: str) -> ModelPricing:
    """Return pricing for a model name; falls back to default if not found."""
    if model in MODEL_PRICING:
        return MODEL_PRICING[model]
    # Fuzzy match by prefix
    for key, pricing in MODEL_PRICING.items():
        if model.startswith(key) or key.startswith(model.split("-")[0]):
            return pricing
    return _DEFAULT_PRICING


# ---------------------------------------------------------------------------
# Per-turn cost record
# ---------------------------------------------------------------------------

@dataclass
class TurnCost:
    """
    Token usage and cost for a single LLM call.
    Mirrors the per-call record in CostTracker.
    """
    turn: int = 0
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    input_cost_usd: float = 0.0
    output_cost_usd: float = 0.0
    cache_write_cost_usd: float = 0.0
    cache_read_cost_usd: float = 0.0
    duration_ms: float = 0.0

    @property
    def total_cost_usd(self) -> float:
        return (
            self.input_cost_usd
            + self.output_cost_usd
            + self.cache_write_cost_usd
            + self.cache_read_cost_usd
        )

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.cache_write_tokens + self.cache_read_tokens

    def summary(self) -> str:
        return (
            f"Turn {self.turn} ({self.model}): "
            f"in={self.input_tokens:,} out={self.output_tokens:,} "
            f"cache_w={self.cache_write_tokens:,} cache_r={self.cache_read_tokens:,} "
            f"cost={format_cost(self.total_cost_usd)} "
            f"({self.duration_ms:.0f}ms)"
        )


# ---------------------------------------------------------------------------
# Session cost tracker
# ---------------------------------------------------------------------------

class CostTracker:
    """
    Accumulates token usage and cost across all LLM calls in a session.

    Mirrors CostTracker in cost-tracker.ts:
      - track(usage, model) — record a turn
      - session_total() — total tokens + cost for the session
      - format_session_summary() — human-readable summary

    Usage:
        tracker = CostTracker()

        # After each API call:
        tracker.track(
            model="claude-sonnet-4-6",
            input_tokens=1500,
            output_tokens=300,
            cache_write_tokens=200,
            cache_read_tokens=800,
            duration_ms=1200,
        )

        print(tracker.format_session_summary())
    """

    def __init__(self) -> None:
        self._turns: list[TurnCost] = []

    def track(
        self,
        model: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_write_tokens: int = 0,
        cache_read_tokens: int = 0,
        duration_ms: float = 0.0,
    ) -> TurnCost:
        """
        Record one LLM API call's token usage and compute its cost.
        Returns the TurnCost record for this call.
        """
        pricing = get_model_pricing(model)
        turn = TurnCost(
            turn=len(self._turns) + 1,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_write_tokens=cache_write_tokens,
            cache_read_tokens=cache_read_tokens,
            input_cost_usd=_tok_cost(input_tokens, pricing.input_per_mtok),
            output_cost_usd=_tok_cost(output_tokens, pricing.output_per_mtok),
            cache_write_cost_usd=_tok_cost(cache_write_tokens, pricing.cache_write_per_mtok),
            cache_read_cost_usd=_tok_cost(cache_read_tokens, pricing.cache_read_per_mtok),
            duration_ms=duration_ms,
        )
        self._turns.append(turn)
        return turn

    def track_from_response(
        self,
        response: dict[str, Any],
        model: str = "",
        duration_ms: float = 0.0,
    ) -> TurnCost | None:
        """
        Extract token counts from a raw API response dict and record them.
        Handles both OpenAI and Anthropic response formats.
        """
        model = model or _extract_model(response)
        usage = response.get("usage", {})
        if not usage:
            return None

        # OpenAI format
        input_tokens  = usage.get("prompt_tokens",     usage.get("input_tokens", 0))
        output_tokens = usage.get("completion_tokens",  usage.get("output_tokens", 0))
        # Anthropic prompt caching
        cache_write = usage.get("cache_creation_input_tokens", 0)
        cache_read  = usage.get("cache_read_input_tokens", 0)

        return self.track(
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_write_tokens=cache_write,
            cache_read_tokens=cache_read,
            duration_ms=duration_ms,
        )

    # ------------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------------

    @property
    def total_input_tokens(self) -> int:
        return sum(t.input_tokens for t in self._turns)

    @property
    def total_output_tokens(self) -> int:
        return sum(t.output_tokens for t in self._turns)

    @property
    def total_cost_usd(self) -> float:
        return sum(t.total_cost_usd for t in self._turns)

    @property
    def turn_count(self) -> int:
        return len(self._turns)

    def session_total(self) -> dict[str, Any]:
        """Return a dict of session-level totals (mirrors CostTracker.getSessionCost())."""
        return {
            "turns":              self.turn_count,
            "input_tokens":       self.total_input_tokens,
            "output_tokens":      self.total_output_tokens,
            "cache_write_tokens": sum(t.cache_write_tokens for t in self._turns),
            "cache_read_tokens":  sum(t.cache_read_tokens  for t in self._turns),
            "total_cost_usd":     self.total_cost_usd,
            "cost_display":       format_cost(self.total_cost_usd),
        }

    def format_session_summary(self) -> str:
        """Human-readable session cost summary."""
        totals = self.session_total()
        lines = [
            f"Session summary ({totals['turns']} turns):",
            f"  Input tokens:       {totals['input_tokens']:>10,}",
            f"  Output tokens:      {totals['output_tokens']:>10,}",
            f"  Cache write tokens: {totals['cache_write_tokens']:>10,}",
            f"  Cache read tokens:  {totals['cache_read_tokens']:>10,}",
            f"  Total cost:         {totals['cost_display']:>10}",
        ]
        return "\n".join(lines)

    def turn_summaries(self) -> list[str]:
        return [t.summary() for t in self._turns]

    def reset(self) -> None:
        self._turns.clear()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tok_cost(tokens: int, per_mtok: float) -> float:
    """Compute cost: tokens * price_per_million_tokens."""
    return tokens * per_mtok / 1_000_000.0


def format_cost(usd: float) -> str:
    """
    Format a cost in USD for display.
    Mirrors formatCost() in cost-tracker.ts.
    """
    if usd == 0.0:
        return "$0.00"
    if usd < 0.001:
        return f"${usd * 1000:.4f}m"  # millidollars
    if usd < 1.0:
        return f"${usd:.4f}"
    return f"${usd:.2f}"


def _extract_model(response: dict[str, Any]) -> str:
    return response.get("model", "") or ""


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    tracker = CostTracker()

    # Simulate 3 turns
    t1 = tracker.track("claude-sonnet-4-6", input_tokens=5000, output_tokens=400, duration_ms=1200)
    t2 = tracker.track("claude-sonnet-4-6", input_tokens=7500, output_tokens=800,
                        cache_write_tokens=3000, cache_read_tokens=4500, duration_ms=2100)
    t3 = tracker.track("claude-haiku-4-5-20251001", input_tokens=2000, output_tokens=300, duration_ms=400)

    print("=== Turn summaries ===")
    for s in tracker.turn_summaries():
        print(f"  {s}")

    print()
    print(tracker.format_session_summary())

    # Test format_cost
    assert format_cost(0.0) == "$0.00"
    assert format_cost(0.001234).startswith("$0.00")
    assert format_cost(1.50) == "$1.50"
    print(f"\nformat_cost tests: OK")

    # Test pricing lookup
    p = get_model_pricing("claude-sonnet-4-6")
    assert p.input_per_mtok == 3.0
    p_unknown = get_model_pricing("my-custom-model")
    assert p_unknown.input_per_mtok > 0  # falls back to default
    print(f"Pricing lookup: OK")

    print(f"\n✓ CostTracker demo complete. Total cost: {format_cost(tracker.total_cost_usd)}")
