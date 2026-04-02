"""
AG2 Model-Agnostic Configuration
==================================
Provides OAI_CONFIG_LIST compatible with AG2 (AutoGen).
Supports any LLM: Claude, GPT, Qwen, Llama, Mistral, etc.

Usage:
    from config import get_config_list, get_llm_config

    llm_config = get_llm_config()
    agent = AssistantAgent("assistant", llm_config=llm_config)
"""

import json
import os
from typing import Any

# ---------------------------------------------------------------------------
# OAI_CONFIG_LIST — one entry per model you want to make available.
# Priority order: env var > JSON file > defaults below.
# ---------------------------------------------------------------------------

DEFAULT_CONFIG_LIST: list[dict[str, Any]] = [
    # ── Anthropic Claude (direct API) ──────────────────────────────────────
    {
        "model": os.environ.get("AG2_MODEL", "claude-sonnet-4-6"),
        "api_key": os.environ.get("ANTHROPIC_API_KEY", "YOUR_ANTHROPIC_API_KEY"),
        "api_type": "anthropic",
    },
    # ── OpenAI GPT ─────────────────────────────────────────────────────────
    # {
    #     "model": "gpt-4o",
    #     "api_key": os.environ.get("OPENAI_API_KEY", "YOUR_OPENAI_API_KEY"),
    # },
    # ── Ollama / local models (OpenAI-compatible endpoint) ─────────────────
    # {
    #     "model": "qwen2.5-coder:32b",
    #     "base_url": "http://localhost:11434/v1",
    #     "api_key": "ollama",  # dummy key
    # },
    # ── Azure OpenAI ───────────────────────────────────────────────────────
    # {
    #     "model": "gpt-4o",
    #     "api_type": "azure",
    #     "api_key": os.environ.get("AZURE_OPENAI_API_KEY", ""),
    #     "base_url": os.environ.get("AZURE_OPENAI_ENDPOINT", ""),
    #     "api_version": "2024-02-01",
    # },
]


def get_config_list(
    model_filter: str | None = None,
    env_or_file: str = "OAI_CONFIG_LIST",
) -> list[dict[str, Any]]:
    """
    Return OAI_CONFIG_LIST from:
    1. Environment variable OAI_CONFIG_LIST (JSON string)
    2. File path in OAI_CONFIG_LIST env var
    3. DEFAULT_CONFIG_LIST

    Args:
        model_filter: If given, keep only entries with this model name.
        env_or_file:  Name of the env var (default 'OAI_CONFIG_LIST').
    """
    raw = os.environ.get(env_or_file)
    config_list: list[dict[str, Any]] = []

    if raw:
        # Try as JSON string first, then as file path
        try:
            config_list = json.loads(raw)
        except json.JSONDecodeError:
            if os.path.isfile(raw):
                with open(raw) as f:
                    config_list = json.load(f)

    if not config_list:
        config_list = DEFAULT_CONFIG_LIST

    if model_filter:
        config_list = [c for c in config_list if c.get("model") == model_filter]

    return config_list


def get_llm_config(
    temperature: float = 0.0,
    timeout: int = 120,
    cache_seed: int | None = None,
    extra_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Build the llm_config dict expected by AG2 ConversableAgent.

    Args:
        temperature:  Sampling temperature (0.0 = deterministic).
        timeout:      Request timeout in seconds.
        cache_seed:   If set, enables AG2 prompt caching (None = disabled).
        extra_kwargs: Extra key/value pairs merged into llm_config.
    """
    cfg: dict[str, Any] = {
        "config_list": get_config_list(),
        "temperature": temperature,
        "timeout": timeout,
    }
    if cache_seed is not None:
        cfg["cache_seed"] = cache_seed
    if extra_kwargs:
        cfg.update(extra_kwargs)
    return cfg


# ---------------------------------------------------------------------------
# Convenience: pre-built configs for common usage patterns
# ---------------------------------------------------------------------------

# Deterministic coding agent
CODING_LLM_CONFIG = get_llm_config(temperature=0.0)

# Creative / brainstorming agent
CREATIVE_LLM_CONFIG = get_llm_config(temperature=0.7)

# Fast cheap model for classifiers / summaries
FAST_LLM_CONFIG = get_llm_config(
    temperature=0.0,
    extra_kwargs={"config_list": get_config_list()},  # swap to cheap model here
)


if __name__ == "__main__":
    import pprint
    print("=== LLM Config ===")
    pprint.pprint(get_llm_config())
