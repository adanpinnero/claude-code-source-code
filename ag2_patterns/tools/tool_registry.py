"""
Tool Registry
=============
Registro centralizado de herramientas para AG2.

Fuente original (TypeScript):
  - src/Tool.ts           — tipo Tools (array), toolMatchesName()
  - src/tools/            — cada tool es un directorio con index.ts
  - src/commands.ts       — registro de slash commands como tools

En Claude Code las tools se pasan como array al query loop y se buscan por nombre.
Este módulo replica ese patrón con un registro centralizado que:
  - Registra tools con su ToolDefinition.
  - Construye el function_map y la lista de tool schemas para AG2.
  - Soporta búsqueda por nombre (exacta y prefijo).
  - Permite filtrar por tags (e.g. "read-only", "dangerous").
"""

from __future__ import annotations

import json
from typing import Any, Callable

from .schemas import ToolDefinition, validate_tool_input, ValidationResult


class ToolRegistry:
    """
    Centralised registry for AG2 tools.

    Usage:
        registry = ToolRegistry()

        @registry.register(description="Run a bash command", requires_confirmation=True)
        def bash(command: str, timeout: int = 120) -> str:
            import subprocess
            result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=timeout)
            return result.stdout + result.stderr

        # Build AG2 configs:
        llm_config["tools"] = registry.to_openai_tools()
        agent = ConversableAgent(..., function_map=registry.to_function_map())
    """

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(
        self,
        description: str,
        parameters: dict[str, Any] | None = None,
        requires_confirmation: bool = False,
        tags: list[str] | None = None,
        name: str | None = None,
    ) -> Callable:
        """
        Decorator to register a function as a tool.

        Example:
            @registry.register(
                description="Read a file",
                parameters=FILE_READ_TOOL_SCHEMA,
                tags=["file", "read-only"],
            )
            def read_file(file_path: str, offset: int = 0, limit: int = 200) -> str:
                ...
        """
        def decorator(fn: Callable) -> Callable:
            tool_name = name or fn.__name__
            params = parameters or _infer_schema_from_function(fn)
            self._tools[tool_name] = ToolDefinition(
                name=tool_name,
                description=description,
                parameters=params,
                handler=fn,
                requires_confirmation=requires_confirmation,
                tags=tags or [],
            )
            return fn
        return decorator

    def add(self, tool_def: ToolDefinition) -> None:
        """Register a pre-built ToolDefinition directly."""
        self._tools[tool_def.name] = tool_def

    def remove(self, name: str) -> bool:
        """Remove a tool by name. Returns True if it existed."""
        return self._tools.pop(name, None) is not None

    # ------------------------------------------------------------------
    # Lookup (mirrors toolMatchesName() in Tool.ts)
    # ------------------------------------------------------------------

    def get(self, name: str) -> ToolDefinition | None:
        """Exact name lookup."""
        return self._tools.get(name)

    def find(self, name: str) -> ToolDefinition | None:
        """
        Flexible lookup: exact match first, then prefix match.
        Mirrors Claude Code's toolMatchesName() which handles MCP prefixes.
        """
        if name in self._tools:
            return self._tools[name]
        # Prefix match: "mcp__server__toolname" style
        for key, tool in self._tools.items():
            if key.endswith(name) or name.endswith(key):
                return tool
        return None

    def list_names(self) -> list[str]:
        return list(self._tools.keys())

    def filter_by_tag(self, tag: str) -> list[ToolDefinition]:
        return [t for t in self._tools.values() if tag in t.tags]

    def filter_dangerous(self) -> list[ToolDefinition]:
        """Tools that require confirmation before execution."""
        return [t for t in self._tools.values() if t.requires_confirmation]

    def all(self) -> list[ToolDefinition]:
        return list(self._tools.values())

    # ------------------------------------------------------------------
    # AG2 integration helpers
    # ------------------------------------------------------------------

    def to_function_map(
        self,
        exclude_tags: list[str] | None = None,
    ) -> dict[str, Callable]:
        """
        Build AG2 function_map: {name: callable}.
        Pass to ConversableAgent(function_map=...).
        """
        result: dict[str, Callable] = {}
        for tool in self._tools.values():
            if exclude_tags and any(t in tool.tags for t in exclude_tags):
                continue
            if tool.handler:
                result[tool.name] = tool.handler
        return result

    def to_openai_tools(
        self,
        exclude_tags: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Build list of OpenAI-format tool dicts.
        Pass to llm_config["tools"] = registry.to_openai_tools().
        """
        result = []
        for tool in self._tools.values():
            if exclude_tags and any(t in tool.tags for t in exclude_tags):
                continue
            result.append(tool.to_openai_tool())
        return result

    def to_openai_functions(
        self,
        exclude_tags: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Legacy AG2 functions format (pre-tools API)."""
        result = []
        for tool in self._tools.values():
            if exclude_tags and any(t in tool.tags for t in exclude_tags):
                continue
            result.append(tool.to_openai_function())
        return result

    # ------------------------------------------------------------------
    # Validation proxy
    # ------------------------------------------------------------------

    def validate_call(
        self,
        name: str,
        input_data: dict[str, Any],
    ) -> ValidationResult:
        tool = self.get(name)
        if not tool:
            return ValidationResult.fail(f"Tool '{name}' not found", 404)
        return validate_tool_input(tool, input_data)

    # ------------------------------------------------------------------
    # Debug
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return f"ToolRegistry({list(self._tools.keys())})"


# ---------------------------------------------------------------------------
# Schema inference from Python type hints (best-effort)
# ---------------------------------------------------------------------------

def _infer_schema_from_function(fn: Callable) -> dict[str, Any]:
    """
    Build a minimal JSON Schema from a function's type hints.
    Used when no explicit parameters schema is provided.
    """
    import inspect
    sig = inspect.signature(fn)
    props: dict[str, Any] = {}
    required: list[str] = []

    type_map = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
        list: "array",
        dict: "object",
    }

    for param_name, param in sig.parameters.items():
        if param_name in ("self", "cls"):
            continue
        annotation = param.annotation
        json_type = type_map.get(annotation, "string")
        props[param_name] = {"type": json_type}
        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    schema: dict[str, Any] = {"type": "object", "properties": props}
    if required:
        schema["required"] = required
    return schema


# ---------------------------------------------------------------------------
# Default registry instance with common tools
# ---------------------------------------------------------------------------

_default_registry = ToolRegistry()


def get_default_registry() -> ToolRegistry:
    """Return the module-level default registry."""
    return _default_registry


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import subprocess

    registry = ToolRegistry()

    @registry.register(
        description="Execute a bash command in the shell",
        requires_confirmation=True,
        tags=["shell", "dangerous"],
    )
    def bash(command: str) -> str:
        result = subprocess.run(
            command, shell=True, capture_output=True, text=True, timeout=30
        )
        return result.stdout + result.stderr

    @registry.register(
        description="Read a file from disk",
        tags=["file", "read-only"],
    )
    def read_file(file_path: str) -> str:
        with open(file_path) as f:
            return f.read()

    print("Registered tools:", registry.list_names())
    print("\nDangerous tools:", [t.name for t in registry.filter_dangerous()])
    print("\nOpenAI tools format:")
    print(json.dumps(registry.to_openai_tools(), indent=2))

    val = registry.validate_call("bash", {"command": "ls"})
    print(f"\nValidation: {val.result}")
