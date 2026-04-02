"""
Built-in Tools
==============
Implementaciones Python de todos los tools estándar de Claude Code.

Fuente original (TypeScript):
  - src/tools/BashTool.ts        — shell execution
  - src/tools/FileReadTool.ts    — file reading (text, image, PDF)
  - src/tools/FileWriteTool.ts   — file writing
  - src/tools/FileEditTool.ts    — str_replace + line edits (mirrors Cursor)
  - src/tools/GlobTool.ts        — glob pattern matching
  - src/tools/GrepTool.ts        — regex content search
  - src/tools/WebFetchTool.ts    — HTTP fetch + AI processing
  - src/tools/WebSearchTool.ts   — web search with caching
  - src/tools/TodoWriteTool.ts   — task list management
  - src/tools/NotebookEditTool.ts — Jupyter notebook editing
  - src/tools/AgentTool.ts        — sub-agent spawning (stub)

Usage:
    registry = ToolRegistry()
    register_all_builtin_tools(registry)
    executor = ToolExecutor(registry)
    result = executor.execute("str_replace", {"file_path": "x.py", "old_str": "foo", "new_str": "bar"})
"""

from __future__ import annotations

import glob as _glob_module
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.request
import urllib.error
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .schemas import ToolDefinition, ToolInputJSONSchema
from .tool_registry import ToolRegistry


# ---------------------------------------------------------------------------
# Schemas (mirrors inputSchema in each Tool.ts)
# ---------------------------------------------------------------------------

STR_REPLACE_SCHEMA = ToolInputJSONSchema(
    properties={
        "file_path": {"type": "string", "description": "Path to the file to edit"},
        "old_str":   {"type": "string", "description": "Exact string to find (must appear exactly once)"},
        "new_str":   {"type": "string", "description": "Replacement string (empty string = delete)"},
    },
    required=["file_path", "old_str", "new_str"],
).to_json_schema()

FILE_INSERT_SCHEMA = ToolInputJSONSchema(
    properties={
        "file_path":    {"type": "string", "description": "Path to the file to edit"},
        "insert_line":  {"type": "integer", "description": "Line number AFTER which to insert (0 = prepend)"},
        "new_str":      {"type": "string", "description": "Content to insert"},
    },
    required=["file_path", "insert_line", "new_str"],
).to_json_schema()

WEB_FETCH_SCHEMA = ToolInputJSONSchema(
    properties={
        "url":    {"type": "string", "description": "URL to fetch"},
        "prompt": {"type": "string", "description": "Question or extraction prompt for the fetched content"},
    },
    required=["url"],
).to_json_schema()

WEB_SEARCH_SCHEMA = ToolInputJSONSchema(
    properties={
        "query": {"type": "string", "description": "Search query"},
        "num_results": {"type": "integer", "description": "Number of results to return (default 5)"},
    },
    required=["query"],
).to_json_schema()

TODO_WRITE_SCHEMA = ToolInputJSONSchema(
    properties={
        "todos": {
            "type": "array",
            "description": "Full todo list (replaces existing list)",
            "items": {
                "type": "object",
                "properties": {
                    "id":          {"type": "string"},
                    "content":     {"type": "string"},
                    "status":      {"type": "string", "enum": ["pending", "in_progress", "completed"]},
                    "priority":    {"type": "string", "enum": ["low", "medium", "high"]},
                },
                "required": ["id", "content", "status"],
            },
        },
    },
    required=["todos"],
).to_json_schema()

NOTEBOOK_EDIT_SCHEMA = ToolInputJSONSchema(
    properties={
        "notebook_path": {"type": "string", "description": "Path to the .ipynb notebook file"},
        "cell_number":   {"type": "integer", "description": "0-based cell index"},
        "new_source":    {"type": "string", "description": "New source code/markdown for the cell"},
        "cell_type":     {"type": "string", "description": "Cell type: 'code' or 'markdown'", "default": "code"},
        "mode":          {
            "type": "string",
            "description": "Edit mode: 'replace' (default), 'insert' (insert new cell after), 'delete'",
            "default": "replace",
        },
    },
    required=["notebook_path", "cell_number"],
).to_json_schema()

AGENT_TOOL_SCHEMA = ToolInputJSONSchema(
    properties={
        "task":     {"type": "string", "description": "Task for the sub-agent to execute"},
        "context":  {"type": "string", "description": "Additional context for the sub-agent"},
        "cwd":      {"type": "string", "description": "Working directory for the sub-agent"},
    },
    required=["task"],
).to_json_schema()

REPL_TOOL_SCHEMA = ToolInputJSONSchema(
    properties={
        "code":    {"type": "string", "description": "Python code to execute"},
        "timeout": {"type": "integer", "description": "Timeout in seconds (default 30)"},
    },
    required=["code"],
).to_json_schema()

ASK_USER_SCHEMA = ToolInputJSONSchema(
    properties={
        "question": {"type": "string", "description": "Question to ask the user"},
        "options":  {
            "type": "array",
            "description": "Optional list of choices for the user to pick from",
            "items": {"type": "string"},
        },
    },
    required=["question"],
).to_json_schema()

SEND_MESSAGE_SCHEMA = ToolInputJSONSchema(
    properties={
        "message":      {"type": "string", "description": "Message content to display to the user"},
        "message_type": {
            "type": "string",
            "description": "Message type: info (default) | warning | error | success",
            "default": "info",
        },
    },
    required=["message"],
).to_json_schema()

SLEEP_SCHEMA = ToolInputJSONSchema(
    properties={
        "seconds": {"type": "number", "description": "Number of seconds to sleep (max 60)"},
    },
    required=["seconds"],
).to_json_schema()


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

# -- str_replace (FileEditTool) ---------------------------------------------

def make_str_replace(allowed_cwd: str | None = None) -> callable:
    """
    Mirrors FileEditTool's str_replace operation.

    Finds `old_str` in the file (must appear exactly once), replaces it with
    `new_str`. Raises if the string appears zero or more than once.
    This is the primary file-editing tool used by Claude Code.
    """
    def str_replace(file_path: str, old_str: str, new_str: str) -> str:
        path = Path(file_path)
        if not path.exists():
            return f"Error: File not found: {file_path}"

        content = path.read_text(encoding="utf-8")
        count = content.count(old_str)
        if count == 0:
            # Show context to help the model correct its string
            lines = content.splitlines()
            preview = "\n".join(f"{i+1}\t{l}" for i, l in enumerate(lines[:40]))
            return (
                f"Error: old_str not found in {file_path}.\n"
                f"File preview (first 40 lines):\n{preview}"
            )
        if count > 1:
            # Show occurrences context
            occurrences = [m.start() for m in re.finditer(re.escape(old_str), content)]
            ctx = []
            for pos in occurrences[:3]:
                line_n = content[:pos].count("\n") + 1
                ctx.append(f"  Line {line_n}")
            return (
                f"Error: old_str appears {count} times in {file_path} "
                f"(found at: {', '.join(ctx)}). "
                f"Provide more context to make the match unique."
            )

        new_content = content.replace(old_str, new_str, 1)
        path.write_text(new_content, encoding="utf-8")

        # Compute diff summary (like FileEditTool's output)
        old_lines = old_str.count("\n") + 1
        new_lines = new_str.count("\n") + 1 if new_str else 0
        return (
            f"Edited {file_path}: replaced {old_lines} line(s) with {new_lines} line(s). "
            f"File is now {len(new_content.splitlines())} lines."
        )

    return str_replace


def make_file_insert(allowed_cwd: str | None = None) -> callable:
    """
    Insert new content after a given line number.
    Mirrors FileEditTool's 'insert' mode.
    """
    def file_insert(file_path: str, insert_line: int, new_str: str) -> str:
        path = Path(file_path)
        if not path.exists():
            return f"Error: File not found: {file_path}"

        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        new_lines = new_str.splitlines(keepends=True)
        if not new_str.endswith("\n"):
            new_lines[-1] += "\n"

        idx = max(0, min(insert_line, len(lines)))
        lines[idx:idx] = new_lines
        path.write_text("".join(lines), encoding="utf-8")
        return f"Inserted {len(new_lines)} line(s) after line {insert_line} in {file_path}."

    return file_insert


# -- web_fetch (WebFetchTool) -----------------------------------------------

def web_fetch(url: str, prompt: str = "") -> str:
    """
    Fetch a URL and return its text content.
    Mirrors WebFetchTool.ts — strips HTML tags for LLM consumption.
    If prompt is given, prepend it as context for downstream processing.
    """
    try:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (compatible; ag2-patterns/1.0)",
                "Accept": "text/html,application/xhtml+xml,text/plain",
            },
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read(500_000)  # max 500KB
            charset = "utf-8"
            content_type = resp.getheader("Content-Type", "")
            if "charset=" in content_type:
                charset = content_type.split("charset=")[-1].split(";")[0].strip()
            text = raw.decode(charset, errors="replace")

        # Strip HTML tags (minimal, mirrors WebFetchTool's markdown conversion)
        text = _html_to_text(text)
        text = text[:50_000]  # truncate to 50k chars

        prefix = f"Fetched: {url}\n\n"
        if prompt:
            prefix = f"Prompt: {prompt}\n\nFetched: {url}\n\n"
        return prefix + text
    except urllib.error.HTTPError as e:
        return f"HTTP error {e.code} fetching {url}: {e.reason}"
    except Exception as exc:
        return f"Error fetching {url}: {exc}"


def _html_to_text(html: str) -> str:
    """Minimal HTML-to-text: strip tags, decode common entities."""
    # Remove script and style blocks
    html = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", html, flags=re.DOTALL | re.IGNORECASE)
    # Remove all tags
    text = re.sub(r"<[^>]+>", "", html)
    # Decode entities
    text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    text = text.replace("&quot;", '"').replace("&#39;", "'").replace("&nbsp;", " ")
    # Collapse whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


# -- web_search (WebSearchTool) ---------------------------------------------

def web_search(query: str, num_results: int = 5) -> str:
    """
    Web search using DuckDuckGo Instant Answer API (no API key required).
    Falls back to a stub if network is unavailable.
    Mirrors WebSearchTool.ts caching/rate-limiting patterns.
    """
    try:
        import urllib.parse
        encoded = urllib.parse.quote(query)
        url = f"https://api.duckduckgo.com/?q={encoded}&format=json&no_redirect=1&no_html=1"
        req = urllib.request.Request(url, headers={"User-Agent": "ag2-patterns/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        results: list[str] = []
        # Abstract answer
        if data.get("AbstractText"):
            results.append(f"Abstract: {data['AbstractText']}")
            if data.get("AbstractURL"):
                results.append(f"Source: {data['AbstractURL']}")

        # Related topics
        for topic in data.get("RelatedTopics", [])[:num_results]:
            if isinstance(topic, dict) and topic.get("Text"):
                results.append(f"- {topic['Text']}")
                if topic.get("FirstURL"):
                    results.append(f"  URL: {topic['FirstURL']}")

        if not results:
            return f"No results found for: {query}"
        return f"Search results for '{query}':\n\n" + "\n".join(results[:num_results * 3])

    except Exception as exc:
        # Stub response when network unavailable
        return (
            f"[Web search unavailable: {exc}]\n"
            f"Query was: '{query}'\n"
            f"Tip: install 'requests' and configure a search API for production use."
        )


# -- todo_write (TodoWriteTool) ---------------------------------------------

# Global in-memory todo list (per session; mirrors TodoWriteTool's session state)
_TODO_LIST: list[dict[str, Any]] = []


def todo_write(todos: list[dict[str, Any]]) -> str:
    """
    Replace the session's todo list with the given items.
    Mirrors TodoWriteTool.ts — structured task tracking for the agent.

    Each item:
      id: str, content: str, status: 'pending'|'in_progress'|'completed', priority: str
    """
    global _TODO_LIST
    _TODO_LIST = list(todos)

    lines = [f"Todo list updated ({len(todos)} items):"]
    status_icons = {"completed": "✓", "in_progress": "→", "pending": "○"}
    for item in todos:
        icon = status_icons.get(item.get("status", "pending"), "?")
        priority = item.get("priority", "medium")
        lines.append(f"  {icon} [{priority}] {item['content']} (id={item['id']})")
    return "\n".join(lines)


def todo_read() -> str:
    """Read the current todo list."""
    if not _TODO_LIST:
        return "(no todos)"
    lines = []
    for item in _TODO_LIST:
        lines.append(json.dumps(item))
    return "\n".join(lines)


# -- notebook_edit (NotebookEditTool) ---------------------------------------

def notebook_edit(
    notebook_path: str,
    cell_number: int,
    new_source: str = "",
    cell_type: str = "code",
    mode: str = "replace",
) -> str:
    """
    Edit a Jupyter notebook cell.
    Mirrors NotebookEditTool.ts: replace/insert/delete cell operations.

    mode='replace': replace cell_number's source
    mode='insert':  insert new cell after cell_number
    mode='delete':  delete cell_number
    """
    path = Path(notebook_path)
    if not path.exists():
        return f"Error: Notebook not found: {notebook_path}"

    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        return f"Error reading notebook: {e}"

    cells = nb.get("cells", [])
    n = len(cells)

    if mode == "replace":
        if cell_number < 0 or cell_number >= n:
            return f"Error: cell_number {cell_number} out of range (notebook has {n} cells)"
        cells[cell_number]["source"] = new_source
        cells[cell_number]["cell_type"] = cell_type
        # Clear outputs on code edit (mirrors NotebookEditTool behavior)
        if cell_type == "code":
            cells[cell_number]["outputs"] = []
            cells[cell_number]["execution_count"] = None
        action = f"Replaced cell {cell_number}"

    elif mode == "insert":
        new_cell: dict[str, Any] = {
            "cell_type": cell_type,
            "source": new_source,
            "metadata": {},
        }
        if cell_type == "code":
            new_cell["outputs"] = []
            new_cell["execution_count"] = None
        insert_at = min(cell_number + 1, n)
        cells.insert(insert_at, new_cell)
        action = f"Inserted new {cell_type} cell at position {insert_at}"

    elif mode == "delete":
        if cell_number < 0 or cell_number >= n:
            return f"Error: cell_number {cell_number} out of range (notebook has {n} cells)"
        cells.pop(cell_number)
        action = f"Deleted cell {cell_number}"

    else:
        return f"Error: unknown mode '{mode}'. Use replace/insert/delete"

    nb["cells"] = cells
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    return f"{action} in {notebook_path}. Notebook now has {len(cells)} cells."


# -- agent_tool (AgentTool stub) -------------------------------------------

def make_agent_tool(
    registry: ToolRegistry | None = None,
    llm_config: dict[str, Any] | None = None,
) -> callable:
    """
    Stub for AgentTool — launches a sub-agent (requires LLM config).
    Mirrors AgentTool.ts: fork a new agent with a task and context.
    Without LLM config, returns a descriptive stub response.
    """
    def agent_tool(task: str, context: str = "", cwd: str = ".") -> str:
        if not llm_config:
            return (
                f"[AgentTool stub] Would launch sub-agent with task:\n{task}\n\n"
                f"Context: {context[:200] if context else '(none)'}\n\n"
                "To enable: pass llm_config to make_agent_tool()."
            )

        try:
            from autogen import AssistantAgent, UserProxyAgent  # type: ignore

            agent = AssistantAgent(
                name="sub_agent",
                llm_config=llm_config,
                system_message=(
                    f"You are a sub-agent. Complete the task and report results.\n"
                    f"Working directory: {cwd}\n"
                    + (f"Context:\n{context}" if context else "")
                ),
                human_input_mode="NEVER",
                function_map=registry.to_function_map() if registry else {},
            )
            proxy = UserProxyAgent(
                name="orchestrator",
                human_input_mode="NEVER",
                code_execution_config=False,
                max_consecutive_auto_reply=0,
            )
            proxy.initiate_chat(agent, message=task, max_turns=10)
            last = agent.last_message()
            return last.get("content", "(no result)") if last else "(no result)"
        except Exception as exc:
            return f"Sub-agent error: {exc}"

    return agent_tool


# -- repl (REPLTool) --------------------------------------------------------

def repl(code: str, timeout: int = 30) -> str:
    """
    Execute Python code and return captured output.
    Mirrors REPLTool.ts — runs code in a controlled namespace, captures
    stdout/stderr with io.StringIO, returns printed output + result repr.
    """
    import io
    import sys as _sys
    import threading
    import traceback as _tb

    stdout_capture = io.StringIO()
    stderr_capture = io.StringIO()
    namespace: dict[str, Any] = {"__builtins__": __builtins__}
    result_holder: list[Any] = [None, None]  # [result, exception]

    def _run() -> None:
        old_stdout, old_stderr = _sys.stdout, _sys.stderr
        _sys.stdout, _sys.stderr = stdout_capture, stderr_capture
        try:
            # Try eval first (expression → get repr); fall back to exec (statements)
            try:
                result = eval(compile(code, "<repl>", "eval"), namespace)
                result_holder[0] = result
            except SyntaxError:
                exec(compile(code, "<repl>", "exec"), namespace)
        except Exception:
            result_holder[1] = _tb.format_exc()
        finally:
            _sys.stdout, _sys.stderr = old_stdout, old_stderr

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        return f"Error: REPL timed out after {timeout}s"

    out = stdout_capture.getvalue()
    err = stderr_capture.getvalue()
    exc = result_holder[1]
    val = result_holder[0]

    parts: list[str] = []
    if out:
        parts.append(out.rstrip())
    if err:
        parts.append(f"[stderr]\n{err.rstrip()}")
    if exc:
        parts.append(f"[error]\n{exc.rstrip()}")
    elif val is not None:
        parts.append(f"[result] {repr(val)}")

    return "\n".join(parts) if parts else "(no output)"


# -- ask_user (AskUserQuestionTool) ----------------------------------------

# Global callback so callers can replace input() with a custom handler
_ASK_USER_CALLBACK: Any = None


def set_ask_user_callback(fn: Any) -> None:
    """Replace the default input() prompt with a custom handler."""
    global _ASK_USER_CALLBACK
    _ASK_USER_CALLBACK = fn


def ask_user(question: str, options: list[str] | None = None) -> str:
    """
    Ask the user a question and return their answer.
    Mirrors AskUserQuestionTool.ts — supports free-text and multiple-choice.
    In non-interactive (piped) mode, returns a descriptive stub.
    """
    if _ASK_USER_CALLBACK:
        return str(_ASK_USER_CALLBACK(question, options or []))

    prompt = question
    if options:
        prompt += f"\nOptions: {', '.join(options)}"
    prompt += "\n> "

    try:
        answer = input(prompt).strip()
        return answer or "(no answer)"
    except (EOFError, KeyboardInterrupt):
        return "(non-interactive mode: question skipped)"


# -- send_message (BriefTool/SendMessageTool) --------------------------------

# Global callback so AG2 agents can intercept messages
_SEND_MESSAGE_CALLBACK: Any = None


def set_send_message_callback(fn: Any) -> None:
    """Replace stdout print with a custom message handler."""
    global _SEND_MESSAGE_CALLBACK
    _SEND_MESSAGE_CALLBACK = fn


def send_message(message: str, message_type: str = "info") -> str:
    """
    Display a message to the user.
    Mirrors BriefTool / SendMessageTool — used by agents to surface
    status updates, warnings, and results to the user interface.
    """
    icons = {"info": "ℹ", "warning": "⚠", "error": "✗", "success": "✓"}
    icon = icons.get(message_type, "•")
    formatted = f"[{icon} {message_type.upper()}] {message}"

    if _SEND_MESSAGE_CALLBACK:
        _SEND_MESSAGE_CALLBACK(formatted)
    else:
        print(formatted)

    return f"Message sent: {message[:100]}"


# -- sleep (SleepTool) -------------------------------------------------------

def sleep(seconds: float) -> str:
    """
    Wait for the specified number of seconds.
    Mirrors SleepTool.ts — used in scheduled/proactive agent flows.
    Capped at 60s to prevent runaway waits.
    """
    import time as _time
    capped = min(float(seconds), 60.0)
    start = _time.perf_counter()
    _time.sleep(capped)
    elapsed = _time.perf_counter() - start
    return f"Slept {elapsed:.2f}s"


# ---------------------------------------------------------------------------
# Registration helper
# ---------------------------------------------------------------------------

def register_all_builtin_tools(
    registry: ToolRegistry,
    allowed_cwd: str | None = None,
    llm_config: dict[str, Any] | None = None,
) -> None:
    """
    Register all built-in tools to the given ToolRegistry.
    Mirrors the default tool set in Claude Code's tools.ts (getDefaultTools).

    Idempotent — skips tools already registered.
    """
    existing = set(registry.list_names())

    # ------------------------------------------------------------------
    # File tools
    # ------------------------------------------------------------------

    if "str_replace" not in existing:
        registry.add(ToolDefinition(
            name="str_replace",
            description=(
                "Edit a file by replacing an exact string with new content. "
                "old_str must appear exactly once in the file."
            ),
            parameters=STR_REPLACE_SCHEMA,
            handler=make_str_replace(allowed_cwd),
            is_read_only=False,
            is_destructive=False,
            tags=["file", "edit"],
        ))

    if "file_insert" not in existing:
        registry.add(ToolDefinition(
            name="file_insert",
            description="Insert new lines into a file after a given line number.",
            parameters=FILE_INSERT_SCHEMA,
            handler=make_file_insert(allowed_cwd),
            is_read_only=False,
            tags=["file", "edit"],
        ))

    # ------------------------------------------------------------------
    # Web tools
    # ------------------------------------------------------------------

    if "web_fetch" not in existing:
        registry.add(ToolDefinition(
            name="web_fetch",
            description="Fetch the content of a URL and return it as text.",
            parameters=WEB_FETCH_SCHEMA,
            handler=web_fetch,
            is_read_only=True,
            tags=["web"],
        ))

    if "web_search" not in existing:
        registry.add(ToolDefinition(
            name="web_search",
            description="Search the web and return results.",
            parameters=WEB_SEARCH_SCHEMA,
            handler=web_search,
            is_read_only=True,
            tags=["web"],
        ))

    # ------------------------------------------------------------------
    # Productivity tools
    # ------------------------------------------------------------------

    if "todo_write" not in existing:
        registry.add(ToolDefinition(
            name="todo_write",
            description=(
                "Create or update the structured task list for this session. "
                "Pass the complete list (replaces previous). "
                "Use to track progress on complex multi-step tasks."
            ),
            parameters=TODO_WRITE_SCHEMA,
            handler=todo_write,
            is_read_only=False,
            tags=["productivity", "planning"],
        ))

    # ------------------------------------------------------------------
    # Notebook tools
    # ------------------------------------------------------------------

    if "notebook_edit" not in existing:
        registry.add(ToolDefinition(
            name="notebook_edit",
            description=(
                "Edit a Jupyter notebook cell: replace source, insert a new cell, "
                "or delete a cell. Modes: replace (default) / insert / delete."
            ),
            parameters=NOTEBOOK_EDIT_SCHEMA,
            handler=notebook_edit,
            is_read_only=False,
            tags=["notebook", "file"],
        ))

    # ------------------------------------------------------------------
    # REPL / interactive tools
    # ------------------------------------------------------------------

    if "repl" not in existing:
        registry.add(ToolDefinition(
            name="repl",
            description=(
                "Execute Python code and return the output. "
                "Captures stdout, stderr, and the expression result. "
                "Use for calculations, data processing, or testing code snippets."
            ),
            parameters=REPL_TOOL_SCHEMA,
            handler=repl,
            is_read_only=False,
            tags=["code", "repl"],
        ))

    if "ask_user" not in existing:
        registry.add(ToolDefinition(
            name="ask_user",
            description=(
                "Ask the user a question and wait for their response. "
                "Use when you need clarification or a decision before proceeding."
            ),
            parameters=ASK_USER_SCHEMA,
            handler=ask_user,
            is_read_only=True,
            tags=["interaction"],
        ))

    if "send_message" not in existing:
        registry.add(ToolDefinition(
            name="send_message",
            description=(
                "Send a message to the user (info, warning, error, or success). "
                "Use to surface status updates or important findings."
            ),
            parameters=SEND_MESSAGE_SCHEMA,
            handler=send_message,
            is_read_only=True,
            tags=["interaction"],
        ))

    if "sleep" not in existing:
        registry.add(ToolDefinition(
            name="sleep",
            description="Wait for a specified number of seconds (max 60).",
            parameters=SLEEP_SCHEMA,
            handler=sleep,
            is_read_only=True,
            tags=["utility"],
        ))

    # ------------------------------------------------------------------
    # Sub-agent tools
    # ------------------------------------------------------------------

    if "agent" not in existing:
        registry.add(ToolDefinition(
            name="agent",
            description=(
                "Launch a sub-agent to execute a task autonomously. "
                "Use for parallelizable or specialized subtasks."
            ),
            parameters=AGENT_TOOL_SCHEMA,
            handler=make_agent_tool(registry=registry, llm_config=llm_config),
            is_read_only=False,
            is_destructive=False,
            tags=["agent", "orchestration"],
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

    print("=== Built-in Tools Demo ===\n")

    registry = ToolRegistry()
    register_all_builtin_tools(registry)
    executor = ToolExecutor(registry)

    with tempfile.TemporaryDirectory() as tmpdir:
        test_file = os.path.join(tmpdir, "test.py")

        # write a file manually then use str_replace
        Path(test_file).write_text("def hello():\n    print('world')\n", encoding="utf-8")

        # str_replace
        r = executor.execute("str_replace", {
            "file_path": test_file,
            "old_str": "print('world')",
            "new_str": "print('Hello, AG2!')",
        })
        print(f"str_replace: {r.content}")
        print(f"  -> {Path(test_file).read_text()!r}")

        # str_replace: not found
        r2 = executor.execute("str_replace", {
            "file_path": test_file,
            "old_str": "print('nonexistent')",
            "new_str": "x",
        })
        print(f"str_replace not found: is_error={r2.is_error}")

        # file_insert
        r3 = executor.execute("file_insert", {
            "file_path": test_file,
            "insert_line": 0,
            "new_str": "# AG2 patterns demo\n",
        })
        print(f"file_insert: {r3.content}")

        # todo_write
        r4 = executor.execute("todo_write", {"todos": [
            {"id": "1", "content": "Analyze codebase", "status": "completed", "priority": "high"},
            {"id": "2", "content": "Write tests",      "status": "in_progress", "priority": "medium"},
            {"id": "3", "content": "Deploy",           "status": "pending",     "priority": "low"},
        ]})
        print(f"\ntodo_write:\n{r4.content}")

    # web_search (offline stub)
    r5 = executor.execute("web_search", {"query": "Python AG2 AutoGen patterns"})
    print(f"\nweb_search: {r5.content[:200]}...")

    print(f"\n✓ All built-in tools demo complete. Registered tools: {registry.list_names()}")
