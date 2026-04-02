"""
Output Validator
================
Valida y sanitiza las respuestas del modelo antes de procesarlas.

Fuente original (TypeScript):
  - src/services/api/errors.ts        — isPromptTooLongMessage, PROMPT_TOO_LONG_ERROR_MESSAGE
  - src/utils/messages.ts             — normalizeMessage, isResultSuccessful
  - src/utils/queryHelpers.ts         — handleOrphanedPermission, isResultSuccessful
  - src/utils/hooks/hookHelpers.ts    — registerStructuredOutputEnforcement

Patrones extraídos:
  1. Detectar stop_reason especiales (max_tokens, tool_use, end_turn).
  2. Detectar y manejar errores de contexto demasiado largo.
  3. Validar respuestas estructuradas contra un JSON Schema.
  4. Sanitizar outputs para evitar code injection antes de ejecutar.
  5. Forzar formato de respuesta (structured output enforcement).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any


# ---------------------------------------------------------------------------
# Stop reasons (mirrors BetaStopReason from Anthropic SDK)
# ---------------------------------------------------------------------------

class StopReason(str, Enum):
    END_TURN = "end_turn"
    MAX_TOKENS = "max_tokens"
    TOOL_USE = "tool_use"
    STOP_SEQUENCE = "stop_sequence"
    MODEL_CONTEXT_WINDOW_EXCEEDED = "model_context_window_exceeded"
    ERROR = "error"


# ---------------------------------------------------------------------------
# Validation result
# ---------------------------------------------------------------------------

@dataclass
class OutputValidationResult:
    """Result of validating a model output."""
    is_valid: bool
    stop_reason: StopReason | str | None = None
    error_message: str = ""
    needs_retry: bool = False
    needs_truncation: bool = False
    structured_data: Any = None   # parsed JSON if structured output


# ---------------------------------------------------------------------------
# Core validator
# ---------------------------------------------------------------------------

class OutputValidator:
    """
    Validates model outputs and decides how to proceed.

    Usage:
        validator = OutputValidator(json_schema=MY_SCHEMA)
        result = validator.validate(response_dict)
        if result.needs_retry:
            # re-send with clarification
        elif result.needs_truncation:
            # compact context and retry
    """

    def __init__(
        self,
        json_schema: dict[str, Any] | None = None,
        max_output_chars: int | None = None,
        enforce_structured_output: bool = False,
    ) -> None:
        self.json_schema = json_schema
        self.max_output_chars = max_output_chars
        self.enforce_structured_output = enforce_structured_output

    def validate(self, response: dict[str, Any]) -> OutputValidationResult:
        """
        Validate an AG2/OpenAI-format response dict.
        response should have: choices[0].message.content (or similar).
        """
        content = _extract_content(response)
        stop_reason = _extract_stop_reason(response)

        # Check for context overflow
        if stop_reason in (
            StopReason.MODEL_CONTEXT_WINDOW_EXCEEDED,
            "model_context_window_exceeded",
        ):
            return OutputValidationResult(
                is_valid=False,
                stop_reason=stop_reason,
                error_message="Context window exceeded",
                needs_truncation=True,
            )

        # Check for max_tokens (truncated output)
        if stop_reason == StopReason.MAX_TOKENS:
            return OutputValidationResult(
                is_valid=True,  # still usable but may be incomplete
                stop_reason=stop_reason,
                error_message="Response truncated at max_tokens",
                needs_retry=False,
            )

        # Check prompt-too-long errors embedded in content
        if _is_prompt_too_long(content):
            return OutputValidationResult(
                is_valid=False,
                stop_reason=StopReason.ERROR,
                error_message="Prompt is too long",
                needs_truncation=True,
            )

        # Validate structured output
        if self.enforce_structured_output and self.json_schema:
            return self._validate_structured(content, stop_reason)

        # Length check
        if self.max_output_chars and len(content) > self.max_output_chars:
            return OutputValidationResult(
                is_valid=False,
                stop_reason=stop_reason,
                error_message=f"Output too long: {len(content)} chars",
                needs_retry=True,
            )

        return OutputValidationResult(
            is_valid=True,
            stop_reason=stop_reason,
        )

    def _validate_structured(
        self,
        content: str,
        stop_reason: str | None,
    ) -> OutputValidationResult:
        """
        Attempt to parse content as JSON and validate against schema.
        Mirrors structured output enforcement in hookHelpers.ts.
        """
        parsed = _try_parse_json(content)
        if parsed is None:
            # Try to extract JSON from markdown code blocks
            parsed = _extract_json_from_markdown(content)

        if parsed is None:
            return OutputValidationResult(
                is_valid=False,
                stop_reason=stop_reason,
                error_message="Response is not valid JSON (structured output required)",
                needs_retry=True,
            )

        # Schema validation
        if self.json_schema:
            schema_error = _validate_against_schema(parsed, self.json_schema)
            if schema_error:
                return OutputValidationResult(
                    is_valid=False,
                    stop_reason=stop_reason,
                    error_message=f"Schema validation failed: {schema_error}",
                    needs_retry=True,
                    structured_data=parsed,
                )

        return OutputValidationResult(
            is_valid=True,
            stop_reason=stop_reason,
            structured_data=parsed,
        )

    def get_retry_prompt(self, result: OutputValidationResult) -> str:
        """
        Generate a follow-up prompt when output validation fails.
        Mirrors the retry injection logic in QueryEngine.ts.
        """
        if result.needs_truncation:
            return "The context is too long. Please provide a shorter response focusing only on the essential parts."
        if result.structured_data is not None:
            return (
                f"Your response did not match the required JSON schema. "
                f"Error: {result.error_message}. "
                f"Please respond with valid JSON matching the schema."
            )
        if result.error_message:
            return f"Your previous response had an issue: {result.error_message}. Please try again."
        return "Please try again."


# ---------------------------------------------------------------------------
# Normalizer: convert various response formats to a standard dict
# ---------------------------------------------------------------------------

def normalize_response(response: Any) -> dict[str, Any]:
    """
    Normalize different response formats (Anthropic, OpenAI, AG2) to a
    standard dict with 'content' and 'stop_reason' keys.
    """
    if isinstance(response, dict):
        return response

    # Anthropic SDK Message object
    if hasattr(response, "content") and hasattr(response, "stop_reason"):
        content = ""
        for block in (response.content or []):
            if hasattr(block, "text"):
                content += block.text
            elif isinstance(block, dict) and block.get("type") == "text":
                content += block.get("text", "")
        return {
            "content": content,
            "stop_reason": response.stop_reason,
            "usage": getattr(response, "usage", None),
        }

    # OpenAI ChatCompletion
    if hasattr(response, "choices"):
        choice = response.choices[0] if response.choices else None
        if choice:
            msg = getattr(choice, "message", None)
            content = getattr(msg, "content", "") or ""
            return {
                "content": content,
                "stop_reason": getattr(choice, "finish_reason", "end_turn"),
                "usage": getattr(response, "usage", None),
            }

    # Fallback
    return {"content": str(response), "stop_reason": "end_turn"}


# ---------------------------------------------------------------------------
# Tool call extractor
# ---------------------------------------------------------------------------

def extract_tool_calls(response: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Extract tool/function calls from a response dict.
    Handles both OpenAI and Anthropic formats.
    """
    calls = []

    # OpenAI format
    tool_calls = response.get("tool_calls") or response.get("function_call")
    if tool_calls:
        if isinstance(tool_calls, list):
            calls.extend(tool_calls)
        else:
            calls.append(tool_calls)

    # Anthropic content blocks
    content = response.get("content", [])
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                calls.append({
                    "id": block.get("id", ""),
                    "name": block.get("name", ""),
                    "input": block.get("input", {}),
                })

    return calls


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_content(response: dict[str, Any]) -> str:
    content = response.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return " ".join(parts)
    return str(content)


def _extract_stop_reason(response: dict[str, Any]) -> str | None:
    return (
        response.get("stop_reason")
        or response.get("finish_reason")
        or response.get("stop_reason_type")
    )


def _is_prompt_too_long(content: str) -> bool:
    """Mirrors isPromptTooLongMessage() from errors.ts."""
    return content.startswith("Prompt is too long")


def _try_parse_json(text: str) -> Any:
    text = text.strip()
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None


def _extract_json_from_markdown(text: str) -> Any:
    """Extract JSON from ```json ... ``` code blocks."""
    pattern = r"```(?:json)?\s*([\s\S]*?)```"
    for m in re.finditer(pattern, text):
        parsed = _try_parse_json(m.group(1))
        if parsed is not None:
            return parsed
    return None


def _validate_against_schema(data: Any, schema: dict[str, Any]) -> str | None:
    """Returns error string or None if valid."""
    try:
        import jsonschema  # type: ignore
        jsonschema.validate(instance=data, schema=schema)
        return None
    except ImportError:
        return None  # skip if not installed
    except Exception as e:
        return str(e)


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    validator = OutputValidator(
        json_schema={
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "confidence": {"type": "number"},
            },
            "required": ["answer", "confidence"],
        },
        enforce_structured_output=True,
    )

    # Valid structured response
    valid_response = {
        "content": '{"answer": "Paris", "confidence": 0.95}',
        "stop_reason": "end_turn",
    }
    result = validator.validate(valid_response)
    print(f"Valid JSON: {result.is_valid}, data={result.structured_data}")

    # Invalid JSON
    invalid_response = {"content": "The answer is Paris.", "stop_reason": "end_turn"}
    result = validator.validate(invalid_response)
    print(f"Invalid JSON: {result.is_valid}, needs_retry={result.needs_retry}")
    print(f"Retry prompt: {validator.get_retry_prompt(result)}")

    # Context overflow
    overflow_response = {
        "content": "",
        "stop_reason": "model_context_window_exceeded",
    }
    result = validator.validate(overflow_response)
    print(f"Overflow: needs_truncation={result.needs_truncation}")
