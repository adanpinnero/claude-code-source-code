"""
LSP Client
==========
Language Server Protocol integration para diagnósticos, go-to-definition,
referencias y formateo de código.

Fuente original (TypeScript):
  - src/tools/LSPTool.ts     — LSPTool (goToDefinition, findReferences, format, diagnostics)
  - src/services/LSP/        — LSP client implementation

Patrones clave:
  1. Intenta usar herramientas de análisis estático del sistema (ruff, pyright, pylsp).
  2. Degrada graciosamente a stubs cuando no están disponibles.
  3. Provee: diagnósticos, ir a definición, buscar referencias, formatear.
  4. read-only=True para todas las tools LSP (excepto lsp_format que modifica archivos).
  5. is_concurrency_safe=True ya que todas son lecturas del árbol de código.

Usage:
    registry = ToolRegistry()
    register_lsp_tools(registry)
    executor = ToolExecutor(registry)

    r = executor.execute("lsp_diagnostics", {"file_path": "main.py"})
    r = executor.execute("lsp_format", {"file_path": "main.py"})
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from .schemas import ToolDefinition, ToolInputJSONSchema
from .tool_registry import ToolRegistry


# ---------------------------------------------------------------------------
# Availability checks
# ---------------------------------------------------------------------------

def _has_cmd(*cmds: str) -> str | None:
    """Return the first available command from the list, or None."""
    import shutil
    for cmd in cmds:
        if shutil.which(cmd):
            return cmd
    return None


def _run_cmd(cmd: list[str], cwd: str | None = None, timeout: int = 15) -> tuple[str, str, int]:
    """Run a command; return (stdout, stderr, returncode)."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd)
        return r.stdout, r.stderr, r.returncode
    except subprocess.TimeoutExpired:
        return "", f"Command timed out after {timeout}s", 1
    except FileNotFoundError:
        return "", f"Command not found: {cmd[0]}", 127
    except Exception as exc:
        return "", str(exc), 1


# ---------------------------------------------------------------------------
# Implementations
# ---------------------------------------------------------------------------

def lsp_diagnostics(file_path: str) -> str:
    """
    Run static analysis / linting on a file.
    Tries ruff, then pyflakes, then basic syntax check.
    Mirrors LSPTool diagnostics mode.
    """
    p = Path(file_path)
    if not p.exists():
        return f"Error: File not found: {file_path}"

    suffix = p.suffix.lower()

    # Python files
    if suffix == ".py":
        # Try ruff (fast, comprehensive)
        if _has_cmd("ruff"):
            out, err, code = _run_cmd(["ruff", "check", "--output-format", "text", str(p)])
            result = (out or err or "No issues found").strip()
            return f"ruff diagnostics for {file_path}:\n{result}"

        # Try pyflakes
        if _has_cmd("pyflakes"):
            out, err, code = _run_cmd(["pyflakes", str(p)])
            result = (out or err or "No issues found").strip()
            return f"pyflakes diagnostics for {file_path}:\n{result}"

        # Basic syntax check via python -m py_compile
        out, err, code = _run_cmd(["python3", "-m", "py_compile", str(p)])
        if code == 0:
            return f"Syntax OK: {file_path}"
        return f"Syntax error in {file_path}:\n{err}"

    # JavaScript/TypeScript
    if suffix in (".js", ".ts", ".jsx", ".tsx"):
        if _has_cmd("eslint"):
            out, err, _ = _run_cmd(["eslint", "--format", "compact", str(p)])
            return f"eslint diagnostics for {file_path}:\n{(out or err or 'No issues').strip()}"

    return f"[LSP stub] No linter available for {suffix} files. Install ruff (Python) or eslint (JS/TS)."


def lsp_format(file_path: str, check_only: bool = False) -> str:
    """
    Format a source file in-place.
    Tries ruff format, black, autopep8, prettier.
    Mirrors LSPTool format mode.
    """
    p = Path(file_path)
    if not p.exists():
        return f"Error: File not found: {file_path}"

    suffix = p.suffix.lower()

    if suffix == ".py":
        # Try ruff format
        if _has_cmd("ruff"):
            args = ["ruff", "format"]
            if check_only:
                args.append("--check")
            args.append(str(p))
            out, err, code = _run_cmd(args)
            if code == 0:
                return f"Formatted {file_path} with ruff ✓"
            return f"ruff format check: {(out or err).strip()}"

        # Try black
        if _has_cmd("black"):
            args = ["black"]
            if check_only:
                args.append("--check")
            args.append(str(p))
            out, err, code = _run_cmd(args)
            if code == 0:
                return f"Formatted {file_path} with black ✓"
            return f"black result: {(out or err).strip()}"

    if suffix in (".js", ".ts", ".json", ".css", ".html"):
        if _has_cmd("prettier"):
            args = ["prettier", "--write", str(p)]
            if check_only:
                args = ["prettier", "--check", str(p)]
            out, err, code = _run_cmd(args)
            return f"prettier: {(out or err or 'formatted').strip()}"

    return f"[LSP stub] No formatter available for {suffix} files. Install ruff/black (Python) or prettier (JS)."


def lsp_go_to_definition(file_path: str, line: int, character: int = 0) -> str:
    """
    Find the definition of the symbol at (line, character).
    Uses grep-based heuristic when a proper LSP server is unavailable.
    Mirrors LSPTool goToDefinition.
    """
    p = Path(file_path)
    if not p.exists():
        return f"Error: File not found: {file_path}"

    try:
        lines = p.read_text(encoding="utf-8").splitlines()
        if line < 1 or line > len(lines):
            return f"Error: line {line} out of range (file has {len(lines)} lines)"
        target_line = lines[line - 1]
        # Extract word at character position
        col = max(0, min(character, len(target_line) - 1))
        start = col
        end = col
        while start > 0 and (target_line[start - 1].isalnum() or target_line[start - 1] == "_"):
            start -= 1
        while end < len(target_line) and (target_line[end].isalnum() or target_line[end] == "_"):
            end += 1
        symbol = target_line[start:end].strip()
    except Exception as exc:
        return f"Error reading file: {exc}"

    if not symbol:
        return f"No symbol found at {file_path}:{line}:{character}"

    # Search for definition with grep in the same directory
    cwd = str(p.parent)
    patterns = [
        f"def {symbol}",          # Python function
        f"class {symbol}",        # Python class
        f"function {symbol}",     # JS function
        f"const {symbol}",        # JS const
        f"export.*{symbol}",      # JS export
    ]

    results: list[str] = []
    for pat in patterns:
        out, _, code = _run_cmd(
            ["grep", "-rn", pat, cwd, "--include=*.py", "--include=*.ts", "--include=*.js"],
            timeout=5,
        )
        if code == 0 and out:
            for match in out.splitlines()[:3]:
                results.append(match)

    if results:
        return f"Definition of '{symbol}' (from {file_path}:{line}:{character}):\n" + "\n".join(results[:5])
    return f"[LSP stub] Definition of '{symbol}' not found via grep. Install pylsp/pyright for accurate results."


def lsp_find_references(file_path: str, line: int, character: int = 0) -> str:
    """
    Find all references to the symbol at (line, character).
    Uses grep-based search as fallback.
    Mirrors LSPTool findReferences.
    """
    p = Path(file_path)
    if not p.exists():
        return f"Error: File not found: {file_path}"

    try:
        lines = p.read_text(encoding="utf-8").splitlines()
        if line < 1 or line > len(lines):
            return f"Error: line {line} out of range"
        target_line = lines[line - 1]
        col = max(0, min(character, len(target_line) - 1))
        start, end = col, col
        while start > 0 and (target_line[start - 1].isalnum() or target_line[start - 1] == "_"):
            start -= 1
        while end < len(target_line) and (target_line[end].isalnum() or target_line[end] == "_"):
            end += 1
        symbol = target_line[start:end].strip()
    except Exception as exc:
        return f"Error: {exc}"

    if not symbol:
        return f"No symbol at {file_path}:{line}:{character}"

    cwd = str(p.parent)
    out, _, code = _run_cmd(
        ["grep", "-rn", rf"\b{symbol}\b", cwd,
         "--include=*.py", "--include=*.ts", "--include=*.js"],
        timeout=10,
    )
    if code == 0 and out:
        refs = out.splitlines()
        summary = f"References to '{symbol}' ({len(refs)} found):\n"
        return summary + "\n".join(refs[:20])
    return f"[LSP stub] No references found for '{symbol}'."


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

LSP_DIAGNOSTICS_SCHEMA = ToolInputJSONSchema(
    properties={
        "file_path": {"type": "string", "description": "Path to the file to check"},
    },
    required=["file_path"],
).to_json_schema()

LSP_FORMAT_SCHEMA = ToolInputJSONSchema(
    properties={
        "file_path":   {"type": "string", "description": "Path to the file to format"},
        "check_only":  {"type": "boolean", "description": "If true, only check without modifying (default false)"},
    },
    required=["file_path"],
).to_json_schema()

LSP_GOTO_SCHEMA = ToolInputJSONSchema(
    properties={
        "file_path": {"type": "string", "description": "Path to the source file"},
        "line":      {"type": "integer", "description": "Line number (1-based)"},
        "character": {"type": "integer", "description": "Column number (0-based, default 0)"},
    },
    required=["file_path", "line"],
).to_json_schema()

LSP_REFS_SCHEMA = ToolInputJSONSchema(
    properties={
        "file_path": {"type": "string", "description": "Path to the source file"},
        "line":      {"type": "integer", "description": "Line number (1-based)"},
        "character": {"type": "integer", "description": "Column number (0-based, default 0)"},
    },
    required=["file_path", "line"],
).to_json_schema()


# ---------------------------------------------------------------------------
# Registry integration
# ---------------------------------------------------------------------------

def register_lsp_tools(registry: ToolRegistry) -> None:
    """
    Register all 4 LSP tools: diagnostics, format, go_to_definition, find_references.
    All are read-only (except format) and concurrency-safe.
    """
    existing = set(registry.list_names())

    if "lsp_diagnostics" not in existing:
        registry.add(ToolDefinition(
            name="lsp_diagnostics",
            description=(
                "Run static analysis on a file and return diagnostics. "
                "Uses ruff (Python), pyflakes, or eslint depending on file type."
            ),
            parameters=LSP_DIAGNOSTICS_SCHEMA,
            handler=lsp_diagnostics,
            is_read_only=True,
            tags=["lsp", "code"],
        ))

    if "lsp_format" not in existing:
        registry.add(ToolDefinition(
            name="lsp_format",
            description=(
                "Format a source file in-place. "
                "Uses ruff/black (Python) or prettier (JS/TS). "
                "Set check_only=true to preview without modifying."
            ),
            parameters=LSP_FORMAT_SCHEMA,
            handler=lsp_format,
            is_read_only=False,
            tags=["lsp", "code"],
        ))

    if "lsp_go_to_definition" not in existing:
        registry.add(ToolDefinition(
            name="lsp_go_to_definition",
            description=(
                "Find the definition of the symbol at a given line/column. "
                "Returns file path and line number of the definition."
            ),
            parameters=LSP_GOTO_SCHEMA,
            handler=lsp_go_to_definition,
            is_read_only=True,
            tags=["lsp", "code"],
        ))

    if "lsp_find_references" not in existing:
        registry.add(ToolDefinition(
            name="lsp_find_references",
            description=(
                "Find all references to the symbol at a given line/column. "
                "Returns a list of file:line matches."
            ),
            parameters=LSP_REFS_SCHEMA,
            handler=lsp_find_references,
            is_read_only=True,
            tags=["lsp", "code"],
        ))


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys as _sys
    import tempfile
    _sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent.parent))

    from ag2_patterns.tools.tool_registry import ToolRegistry
    from ag2_patterns.tools.tool_executor import ToolExecutor

    print("=== LSP Client Demo ===\n")

    with tempfile.TemporaryDirectory() as tmpdir:
        test_file = Path(tmpdir) / "sample.py"
        test_file.write_text(
            "import os\n\ndef greet(name):\n    print(f'Hello, {name}!')\n\ngreet('world')\n",
            encoding="utf-8",
        )

        registry = ToolRegistry()
        register_lsp_tools(registry)
        executor = ToolExecutor(registry)

        # Diagnostics
        r1 = executor.execute("lsp_diagnostics", {"file_path": str(test_file)})
        print(f"lsp_diagnostics:\n  {r1.content[:120]}")
        assert not r1.is_error

        # Format (check only)
        r2 = executor.execute("lsp_format", {"file_path": str(test_file), "check_only": True})
        print(f"lsp_format: {r2.content[:80]}")
        assert not r2.is_error

        # Go to definition
        r3 = executor.execute("lsp_go_to_definition", {
            "file_path": str(test_file),
            "line": 6,
            "character": 0,
        })
        print(f"lsp_go_to_definition: {r3.content[:120]}")

        # Find references
        r4 = executor.execute("lsp_find_references", {
            "file_path": str(test_file),
            "line": 3,
            "character": 4,
        })
        print(f"lsp_find_references: {r4.content[:120]}")

    print(f"\n✓ LSP tools registered: {registry.list_names()}")
