"""ag2_patterns.prompts — system prompt composition and dynamic context templates."""

from .prompt_composer import PromptComposer, PromptConfig
from .templates import (
    get_git_context,
    get_claude_md_context,
    REVIEWER_SYSTEM_PROMPT,
)

__all__ = [
    "PromptComposer", "PromptConfig",
    "get_git_context", "get_claude_md_context",
    "REVIEWER_SYSTEM_PROMPT",
]
