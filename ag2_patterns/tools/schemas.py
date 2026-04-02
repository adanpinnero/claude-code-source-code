"""
Tool Schemas
============
Define y valida el schema JSON de herramientas para AG2.

Fuente original (TypeScript):
  - src/Tool.ts          — ToolInputJSONSchema, ValidationResult, Tool<I,O,P>
  - src/tools/           — cada herramienta tiene prompt.ts + schema Zod

Campos del interfaz Tool<Input, Output, Progress> en el original:
  - name / aliases
  - inputSchema (Zod)         → aquí: parameters (JSON Schema dict)
  - maxResultSizeChars         → si el resultado supera este límite se escribe a disco
  - isConcurrencySafe(input)   → true = puede ejecutarse en paralelo con otras safe tools
  - isReadOnly(input)          → true = no modifica estado (siempre concurrent-safe)
  - isDestructive?(input)      → true = pedir confirmación extra
  - shouldDefer?               → la tool requiere ToolSearch antes de cargarse
  - alwaysLoad?                → siempre en el prompt inicial aunque esté deferred
  - checkPermissions(input)    → PermissionResult pre-call
  - validateInput?(input)      → ValidationResult pre-call
  - call(args, ctx, ...)       → la función real

En AG2 se usan function_map + tool schemas compatibles con OpenAI function calling.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel, ValidationError, model_validator


# ---------------------------------------------------------------------------
# Schema primitives (mirrors ToolInputJSONSchema in Tool.ts)
# ---------------------------------------------------------------------------

class ToolInputJSONSchema(BaseModel):
    """
    JSON Schema for a tool's input parameters.
    Must be type='object' with a properties dict.
    """
    type: str = "object"
    properties: dict[str, Any] = field(default_factory=dict)
    required: list[str] = field(default_factory=list)
    additional_properties: bool = False

    class Config:
        extra = "allow"  # allow extra JSON Schema keywords

    @model_validator(mode="after")
    def must_be_object(self) -> "ToolInputJSONSchema":
        if self.type != "object":
            raise ValueError("ToolInputJSONSchema.type must be 'object'")
        return self

    def to_json_schema(self) -> dict[str, Any]:
        schema: dict[str, Any] = {
            "type": self.type,
            "properties": self.properties,
        }
        if self.required:
            schema["required"] = self.required
        if not self.additional_properties:
            schema["additionalProperties"] = False
        return schema


# ---------------------------------------------------------------------------
# Tool definition (mirrors Tool interface in Tool.ts)
# ---------------------------------------------------------------------------

@dataclass
class ToolDefinition:
    """
    Complete definition of a tool — mirrors Tool<Input, Output, Progress> from Tool.ts.

    Fields mapping:
      name               → tool.name
      description        → shown to LLM; used in tool.prompt()
      parameters         → tool.inputSchema (Zod → JSON Schema)
      handler            → tool.call(args, ctx, ...)
      is_concurrency_safe→ tool.isConcurrencySafe(input) — True = can run in parallel
      is_read_only       → tool.isReadOnly(input) — True = no side-effects, always safe
      is_destructive     → tool.isDestructive?(input) — True = extra confirmation
      max_result_chars   → tool.maxResultSizeChars — results > this go to disk
      should_defer       → tool.shouldDefer — requires ToolSearch to be discovered first
      always_load        → tool.alwaysLoad — always in initial prompt even if deferred
      requires_confirmation → derived from isDestructive / permission mode
      tags               → ["file", "read-only", "shell", ...] for filtering
    """
    name: str
    description: str
    parameters: dict[str, Any]       # raw JSON Schema dict
    handler: Callable[..., Any] | None = None
    # Concurrency (mirrors isConcurrencySafe / isReadOnly in Tool.ts)
    is_concurrency_safe: bool = False  # can run in parallel with other safe tools
    is_read_only: bool = False         # implies is_concurrency_safe = True
    is_destructive: bool = False       # needs extra confirmation
    # Result budget (mirrors maxResultSizeChars in Tool.ts)
    max_result_chars: int = 100_000    # chars; above this: persist to disk + reference
    # Deferred loading (mirrors shouldDefer / alwaysLoad in Tool.ts)
    should_defer: bool = False
    always_load: bool = False
    # Legacy / convenience
    requires_confirmation: bool = False
    tags: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        # read-only tools are always concurrency-safe (mirrors original)
        if self.is_read_only:
            self.is_concurrency_safe = True

    def to_openai_function(self) -> dict[str, Any]:
        """
        Serialize to OpenAI function-calling format (used by AG2).
        Compatible with autogen llm_config["functions"] list.
        """
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }

    def to_openai_tool(self) -> dict[str, Any]:
        """Serialize to OpenAI tools array format."""
        return {
            "type": "function",
            "function": self.to_openai_function(),
        }


# ---------------------------------------------------------------------------
# Validation (mirrors ValidationResult in Tool.ts)
# ---------------------------------------------------------------------------

@dataclass
class ValidationResult:
    """
    Mirrors:
      | { result: true }
      | { result: false; message: string; errorCode: number }
    """
    result: bool
    message: str = ""
    error_code: int = 0

    @staticmethod
    def ok() -> "ValidationResult":
        return ValidationResult(result=True)

    @staticmethod
    def fail(message: str, error_code: int = 400) -> "ValidationResult":
        return ValidationResult(result=False, message=message, error_code=error_code)


def validate_tool_input(
    tool_def: ToolDefinition,
    input_data: dict[str, Any],
) -> ValidationResult:
    """
    Validate tool input against the tool's JSON Schema.
    Uses jsonschema if available, else basic required-field check.
    """
    try:
        import jsonschema  # type: ignore
        try:
            jsonschema.validate(instance=input_data, schema=tool_def.parameters)
            return ValidationResult.ok()
        except jsonschema.ValidationError as e:
            return ValidationResult.fail(str(e.message), 422)
    except ImportError:
        # Fallback: check required fields only
        required = tool_def.parameters.get("required", [])
        missing = [k for k in required if k not in input_data]
        if missing:
            return ValidationResult.fail(f"Missing required fields: {missing}", 422)
        return ValidationResult.ok()


# ---------------------------------------------------------------------------
# Pre-built common tool schemas
# ---------------------------------------------------------------------------

BASH_TOOL_SCHEMA = ToolInputJSONSchema(
    properties={
        "command": {
            "type": "string",
            "description": "The bash command to execute",
        },
        "timeout": {
            "type": "integer",
            "description": "Timeout in seconds (default 120)",
            "default": 120,
        },
    },
    required=["command"],
).to_json_schema()

FILE_READ_TOOL_SCHEMA = ToolInputJSONSchema(
    properties={
        "file_path": {
            "type": "string",
            "description": "Absolute path to the file to read",
        },
        "offset": {
            "type": "integer",
            "description": "Line offset to start reading from",
        },
        "limit": {
            "type": "integer",
            "description": "Maximum number of lines to read",
        },
    },
    required=["file_path"],
).to_json_schema()

FILE_WRITE_TOOL_SCHEMA = ToolInputJSONSchema(
    properties={
        "file_path": {
            "type": "string",
            "description": "Absolute path to write to",
        },
        "content": {
            "type": "string",
            "description": "Content to write",
        },
    },
    required=["file_path", "content"],
).to_json_schema()

GLOB_TOOL_SCHEMA = ToolInputJSONSchema(
    properties={
        "pattern": {
            "type": "string",
            "description": "Glob pattern to match files",
        },
        "path": {
            "type": "string",
            "description": "Root directory to search in",
        },
    },
    required=["pattern"],
).to_json_schema()

GREP_TOOL_SCHEMA = ToolInputJSONSchema(
    properties={
        "pattern": {
            "type": "string",
            "description": "Regex pattern to search for",
        },
        "path": {
            "type": "string",
            "description": "File or directory to search",
        },
        "glob": {
            "type": "string",
            "description": "Glob filter for files",
        },
    },
    required=["pattern"],
).to_json_schema()


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    tool = ToolDefinition(
        name="bash",
        description="Execute a bash command",
        parameters=BASH_TOOL_SCHEMA,
    )
    print("OpenAI tool format:")
    print(json.dumps(tool.to_openai_tool(), indent=2))

    valid = validate_tool_input(tool, {"command": "ls -la"})
    print(f"\nValidation (valid): {valid.result}")

    invalid = validate_tool_input(tool, {})
    print(f"Validation (missing command): {invalid.result} — {invalid.message}")
