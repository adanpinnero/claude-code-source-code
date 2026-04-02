"""
Config Manager
==============
Gestión de configuración del agente (get/set/list/reset).

Fuente original (TypeScript):
  - src/tools/ConfigTool.ts      — ConfigTool (get, set, list operations)
  - src/utils/config.ts          — config storage and loading

Patrones clave:
  1. Configuración persistente en JSON (~/.ag2_config.json).
  2. Operaciones: get(key), set(key, value), list(), reset(key).
  3. Soporte para dot-notation (e.g. "model.temperature" → nested dict).
  4. Validación de tipos al leer/escribir.
  5. Permite al agente y al usuario modificar el comportamiento en runtime.

Config keys comunes (mirrors Claude Code's config):
  - model: nombre del modelo activo
  - max_tokens: límite de tokens por respuesta
  - temperature: temperatura del modelo
  - auto_compact: habilitar compactación automática
  - compact_threshold: porcentaje de contexto que dispara compactación
  - permission_mode: default | accept_edits | bypass | plan
  - max_turns: máximo de turnos por sesión

Usage:
    manager = ConfigManager()
    manager.set("model", "claude-sonnet-4-6")
    print(manager.get("model"))  # "claude-sonnet-4-6"

    register_config_tools(registry, manager)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Default configuration (mirrors Claude Code defaults)
# ---------------------------------------------------------------------------

DEFAULT_CONFIG: dict[str, Any] = {
    "model":              "claude-sonnet-4-6",
    "max_tokens":         8192,
    "temperature":        None,           # None = model default
    "auto_compact":       True,
    "compact_threshold":  80.0,           # % context before compacting
    "permission_mode":    "default",      # default | accept_edits | bypass | plan
    "max_turns":          50,
    "verbose":            False,
    "memory_path":        str(Path.home() / ".ag2_memory.md"),
    "transcript_dir":     "/tmp/ag2_transcripts",
    "max_tool_concurrency": 10,
    "tool_result_max_chars": 100_000,
}


# ---------------------------------------------------------------------------
# ConfigManager
# ---------------------------------------------------------------------------

class ConfigManager:
    """
    Persistent key-value configuration store.
    Mirrors ConfigTool + Claude Code's config.ts.

    Config is stored as JSON at `config_path` (default: ~/.ag2_config.json).
    Supports dot-notation for nested keys.

    Usage:
        cfg = ConfigManager()
        cfg.set("model", "gpt-4o")
        cfg.set("verbose", True)
        cfg.get("model")     # "gpt-4o"
        cfg.list()           # {"model": "gpt-4o", "verbose": True, ...defaults...}
        cfg.reset("model")   # back to "claude-sonnet-4-6"
    """

    def __init__(
        self,
        config_path: str | None = None,
        defaults: dict[str, Any] | None = None,
    ) -> None:
        self._path = Path(config_path or os.path.expanduser("~/.ag2_config.json"))
        self._defaults = dict(defaults or DEFAULT_CONFIG)
        self._data: dict[str, Any] = dict(self._defaults)
        self._load()

    def _load(self) -> None:
        if self._path.exists():
            try:
                saved = json.loads(self._path.read_text(encoding="utf-8"))
                self._data.update(saved)
            except (json.JSONDecodeError, OSError):
                pass  # start fresh if corrupt

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # Only persist non-default values
        delta = {k: v for k, v in self._data.items() if v != self._defaults.get(k)}
        self._path.write_text(json.dumps(delta, indent=2), encoding="utf-8")

    def get(self, key: str) -> Any:
        """Get a config value (supports dot-notation: 'a.b.c')."""
        parts = key.split(".")
        val = self._data
        for part in parts:
            if isinstance(val, dict):
                val = val.get(part)
            else:
                return None
        return val

    def set(self, key: str, value: Any) -> None:
        """Set a config value (supports dot-notation)."""
        parts = key.split(".")
        if len(parts) == 1:
            self._data[key] = value
        else:
            d = self._data
            for part in parts[:-1]:
                d = d.setdefault(part, {})
            d[parts[-1]] = value
        self._save()

    def reset(self, key: str) -> None:
        """Reset a key to its default value."""
        default = self._defaults.get(key)
        if key in self._data:
            self._data[key] = default
            self._save()

    def list(self) -> dict[str, Any]:
        """Return all config values (including defaults)."""
        return dict(self._data)

    def to_dict(self) -> dict[str, Any]:
        return self.list()


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

from ..tools.schemas import ToolDefinition, ToolInputJSONSchema
from ..tools.tool_registry import ToolRegistry

CONFIG_GET_SCHEMA = ToolInputJSONSchema(
    properties={
        "key": {"type": "string", "description": "Config key to retrieve (dot-notation supported)"},
    },
    required=["key"],
).to_json_schema()

CONFIG_SET_SCHEMA = ToolInputJSONSchema(
    properties={
        "key":   {"type": "string", "description": "Config key to set"},
        "value": {"description": "New value (any JSON type)"},
    },
    required=["key", "value"],
).to_json_schema()

CONFIG_LIST_SCHEMA = ToolInputJSONSchema(
    properties={
        "prefix": {"type": "string", "description": "Filter keys by prefix (optional)"},
    },
).to_json_schema()


# ---------------------------------------------------------------------------
# Registry integration
# ---------------------------------------------------------------------------

def register_config_tools(
    registry: ToolRegistry,
    manager: ConfigManager | None = None,
) -> ConfigManager:
    """
    Register config_get, config_set, config_list tools.
    Returns the ConfigManager instance.
    """
    manager = manager or ConfigManager()
    existing = set(registry.list_names())

    if "config_get" not in existing:
        def config_get(key: str) -> str:
            val = manager.get(key)
            if val is None:
                return f"Config key {key!r} not set (or is None)"
            return f"{key} = {json.dumps(val)}"

        registry.add(ToolDefinition(
            name="config_get",
            description="Get the value of a configuration key.",
            parameters=CONFIG_GET_SCHEMA,
            handler=config_get,
            is_read_only=True,
            tags=["config"],
        ))

    if "config_set" not in existing:
        def config_set(key: str, value: Any) -> str:
            manager.set(key, value)
            return f"Set {key} = {json.dumps(value)}"

        registry.add(ToolDefinition(
            name="config_set",
            description="Set a configuration key to a new value. Persisted to disk.",
            parameters=CONFIG_SET_SCHEMA,
            handler=config_set,
            is_read_only=False,
            tags=["config"],
        ))

    if "config_list" not in existing:
        def config_list(prefix: str = "") -> str:
            cfg = manager.list()
            if prefix:
                cfg = {k: v for k, v in cfg.items() if k.startswith(prefix)}
            lines = [f"{k}: {json.dumps(v)}" for k, v in sorted(cfg.items())]
            return "\n".join(lines) or "(empty config)"

        registry.add(ToolDefinition(
            name="config_list",
            description="List all configuration keys and values.",
            parameters=CONFIG_LIST_SCHEMA,
            handler=config_list,
            is_read_only=True,
            tags=["config"],
        ))

    return manager


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys as _sys
    import tempfile
    _sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent.parent))

    from ag2_patterns.tools.tool_registry import ToolRegistry
    from ag2_patterns.tools.tool_executor import ToolExecutor

    print("=== ConfigManager Demo ===\n")

    with tempfile.TemporaryDirectory() as tmpdir:
        manager = ConfigManager(config_path=f"{tmpdir}/test_config.json")
        registry = ToolRegistry()
        register_config_tools(registry, manager)
        executor = ToolExecutor(registry)

        # Get default
        r1 = executor.execute("config_get", {"key": "model"})
        print(f"config_get model: {r1.content}")
        assert "claude-sonnet-4-6" in r1.content

        # Set value
        r2 = executor.execute("config_set", {"key": "model", "value": "gpt-4o"})
        print(f"config_set: {r2.content}")
        assert manager.get("model") == "gpt-4o"

        # List (filtered)
        r3 = executor.execute("config_list", {"prefix": "max"})
        print(f"config_list (max*): {r3.content}")

        # Reset
        manager.reset("model")
        assert manager.get("model") == "claude-sonnet-4-6"
        print("config reset model: OK")

    print("\n✓ ConfigManager demo complete")
