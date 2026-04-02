"""
MCP Client
==========
Cliente simplificado para el Model Context Protocol (MCP).
Permite conectar servidores MCP externos y registrar sus tools en un ToolRegistry.

Fuente original (TypeScript):
  - src/services/mcp/client.ts        — MCPClient (119KB)
  - src/services/mcp/config.ts        — MCPServerConfig, discovery
  - src/services/mcp/auth.ts          — OAuth/authentication
  - src/tools/MCPTool.ts              — MCPTool (wraps MCP tools as Tool<>)
  - src/tools/ListMcpResourcesTool.ts — list MCP resources
  - src/tools/ReadMcpResourceTool.ts  — read MCP resource by URI

Patrones clave extraídos:
  1. MCPServerConfig: describe cómo conectarse a un server (stdio o HTTP/SSE).
  2. MCPClient: gestiona conexiones y descubre tools disponibles.
  3. MCPToolWrapper: adapta un MCP tool a ToolDefinition para el registry.
  4. Transporte stdio: lanza un proceso hijo y comunica via stdin/stdout JSON-RPC.
  5. Transporte HTTP/SSE: conecta a un servidor HTTP que implementa MCP.
  6. Dynamic tool discovery: las tools se descubren en runtime desde el server.

Limitaciones de esta implementación Python (vs el original TS):
  - Solo soporta transporte stdio (HTTP/SSE requeriría httpx + asyncio).
  - No implementa OAuth (auth.ts) — solo servers que no requieren auth.
  - No cachea resources — cada read_resource hace un JSON-RPC call.
  - Es suficiente para la mayoría de MCP servers de desarrollo (filesystem, git,
    postgres, sqlite, fetch, etc.)

Usage:
    config = MCPServerConfig(
        name="filesystem",
        transport="stdio",
        command="npx",
        args=["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
    )
    client = MCPClient(config)
    tools = client.discover_tools()   # returns list[ToolDefinition]

    registry = ToolRegistry()
    register_mcp_tools(registry, [config])
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from .schemas import ToolDefinition, ToolInputJSONSchema
from .tool_registry import ToolRegistry


# ---------------------------------------------------------------------------
# MCP server configuration (mirrors MCPServerConfig in config.ts)
# ---------------------------------------------------------------------------

@dataclass
class MCPServerConfig:
    """
    Configuration for one MCP server.
    Mirrors MCPServerConfig from src/services/mcp/config.ts.

    transport="stdio":
      command + args: subprocess to launch (e.g. ["npx", "-y", "@mcp/server-fs", "/tmp"])
      env: extra env vars to pass to the process

    transport="http":
      url: base URL of the MCP server (e.g. "http://localhost:3000")
    """
    name: str
    transport: str = "stdio"    # "stdio" | "http"
    # stdio transport
    command: str = ""
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    # http transport
    url: str = ""
    # common
    description: str = ""
    timeout_s: int = 30
    max_tool_result_chars: int = 100_000


# ---------------------------------------------------------------------------
# JSON-RPC helpers
# ---------------------------------------------------------------------------

def _make_request(method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": str(uuid.uuid4()),
        "method": method,
        **({"params": params} if params else {}),
    }


def _is_error(response: dict[str, Any]) -> bool:
    return "error" in response


def _get_result(response: dict[str, Any]) -> Any:
    if _is_error(response):
        err = response["error"]
        raise RuntimeError(f"MCP error {err.get('code')}: {err.get('message')}")
    return response.get("result")


# ---------------------------------------------------------------------------
# Stdio transport (process-based MCP server)
# ---------------------------------------------------------------------------

class StdioTransport:
    """
    Communicates with an MCP server via stdin/stdout JSON-RPC.
    Mirrors Claude Code's InProcessTransport / SdkControlTransport patterns.
    """

    def __init__(self, config: MCPServerConfig) -> None:
        self.config = config
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._pending: dict[str, dict] = {}

    def start(self) -> None:
        env = {**os.environ, **self.config.env}
        cmd = [self.config.command] + self.config.args
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
            text=True,
            bufsize=1,
        )

    def stop(self) -> None:
        if self._proc:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
            self._proc = None

    def send(self, request: dict[str, Any]) -> dict[str, Any]:
        if not self._proc:
            raise RuntimeError("Transport not started")
        line = json.dumps(request) + "\n"
        with self._lock:
            self._proc.stdin.write(line)
            self._proc.stdin.flush()
            # Read response line (simple single-request-at-a-time protocol)
            resp_line = self._proc.stdout.readline()
            if not resp_line:
                raise RuntimeError("MCP server closed connection")
            return json.loads(resp_line)

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None


# ---------------------------------------------------------------------------
# HTTP transport (HTTP/SSE MCP server)
# ---------------------------------------------------------------------------

class HttpTransport:
    """
    Communicates with an MCP server via HTTP POST.
    Simplified — real implementation would use SSE for streaming.
    """

    def __init__(self, config: MCPServerConfig) -> None:
        self.config = config

    def start(self) -> None:
        pass  # HTTP servers are always "running"

    def stop(self) -> None:
        pass

    def send(self, request: dict[str, Any]) -> dict[str, Any]:
        import urllib.request as _req
        body = json.dumps(request).encode("utf-8")
        http_req = _req.Request(
            self.config.url,
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with _req.urlopen(http_req, timeout=self.config.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def is_running(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# MCP Client
# ---------------------------------------------------------------------------

class MCPClient:
    """
    MCP client that connects to a server, discovers its tools, and executes them.

    Mirrors MCPClient from src/services/mcp/client.ts.

    Usage:
        client = MCPClient(MCPServerConfig(
            name="filesystem",
            transport="stdio",
            command="npx",
            args=["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
        ))
        client.connect()
        tools = client.list_tools()
        result = client.call_tool("read_file", {"path": "/tmp/test.txt"})
        client.disconnect()
    """

    PROTOCOL_VERSION = "2024-11-05"

    def __init__(self, config: MCPServerConfig) -> None:
        self.config = config
        if config.transport == "stdio":
            self._transport: StdioTransport | HttpTransport = StdioTransport(config)
        elif config.transport == "http":
            self._transport = HttpTransport(config)
        else:
            raise ValueError(f"Unknown MCP transport: {config.transport!r}")
        self._connected = False
        self._tool_cache: list[dict[str, Any]] | None = None

    def connect(self) -> None:
        """Start the transport and perform MCP handshake (initialize + initialized)."""
        self._transport.start()

        # initialize
        resp = self._transport.send(_make_request("initialize", {
            "protocolVersion": self.PROTOCOL_VERSION,
            "capabilities": {"tools": {}},
            "clientInfo": {"name": "ag2-patterns", "version": "1.0"},
        }))
        _get_result(resp)  # raises if error

        # initialized notification
        self._transport.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self._connected = True

    def disconnect(self) -> None:
        self._transport.stop()
        self._connected = False

    def list_tools(self) -> list[dict[str, Any]]:
        """
        Discover all tools from the MCP server.
        Returns list of MCP tool defs: [{name, description, inputSchema}]
        """
        if self._tool_cache is not None:
            return self._tool_cache

        resp = self._transport.send(_make_request("tools/list"))
        result = _get_result(resp)
        tools = result.get("tools", []) if result else []
        self._tool_cache = tools
        return tools

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """
        Call a tool on the MCP server.
        Returns the text content of the result.
        Mirrors MCPTool.call() from MCPTool.ts.
        """
        resp = self._transport.send(_make_request("tools/call", {
            "name": tool_name,
            "arguments": arguments,
        }))
        result = _get_result(resp)
        if not result:
            return "(no result)"

        # MCP returns content as a list of blocks
        content_blocks = result.get("content", [])
        parts: list[str] = []
        for block in content_blocks:
            btype = block.get("type", "text")
            if btype == "text":
                parts.append(block.get("text", ""))
            elif btype == "resource":
                parts.append(f"[resource: {block.get('uri', '')}]")
            else:
                parts.append(str(block))

        output = "\n".join(parts) or "(empty result)"

        # Apply result budget
        if len(output) > self.config.max_tool_result_chars:
            preview = output[:2000]
            output = (
                f"[Result truncated at {self.config.max_tool_result_chars:,} chars. "
                f"Preview:\n{preview}...]"
            )
        return output

    def list_resources(self) -> list[dict[str, Any]]:
        """List available resources from the MCP server (mirrors ListMcpResourcesTool)."""
        resp = self._transport.send(_make_request("resources/list"))
        result = _get_result(resp)
        return result.get("resources", []) if result else []

    def read_resource(self, uri: str) -> str:
        """Read a specific resource by URI (mirrors ReadMcpResourceTool)."""
        resp = self._transport.send(_make_request("resources/read", {"uri": uri}))
        result = _get_result(resp)
        if not result:
            return "(no result)"
        contents = result.get("contents", [])
        parts = []
        for c in contents:
            if "text" in c:
                parts.append(c["text"])
            elif "blob" in c:
                parts.append(f"[binary blob: {c.get('mimeType', 'unknown')}]")
        return "\n".join(parts) or "(empty)"

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> "MCPClient":
        self.connect()
        return self

    def __exit__(self, *_: Any) -> None:
        self.disconnect()


# ---------------------------------------------------------------------------
# MCPToolWrapper — adapts MCP tools to ToolDefinition
# ---------------------------------------------------------------------------

def _mcp_tool_to_definition(
    mcp_tool: dict[str, Any],
    client: MCPClient,
    server_name: str,
) -> ToolDefinition:
    """
    Wrap an MCP tool as a ToolDefinition for the ToolRegistry.
    Mirrors MCPTool.ts — creates a dynamic tool whose handler calls client.call_tool().

    The tool's name is prefixed with the server name to avoid collisions:
    e.g. "filesystem__read_file" for the "filesystem" server's "read_file" tool.
    """
    raw_name = mcp_tool.get("name", "unknown")
    qualified_name = f"{server_name}__{raw_name}"
    description = mcp_tool.get("description", f"MCP tool from server '{server_name}'")
    input_schema = mcp_tool.get("inputSchema", {
        "type": "object", "properties": {}, "required": [],
    })

    # Capture variables for closure
    _client = client
    _raw_name = raw_name

    def handler(**kwargs: Any) -> str:
        return _client.call_tool(_raw_name, kwargs)

    return ToolDefinition(
        name=qualified_name,
        description=f"[MCP:{server_name}] {description}",
        parameters=input_schema,
        handler=handler,
        is_read_only=False,  # conservative — MCP tools may have side effects
        tags=["mcp", f"mcp:{server_name}"],
    )


# ---------------------------------------------------------------------------
# Registry integration
# ---------------------------------------------------------------------------

def register_mcp_tools(
    registry: ToolRegistry,
    configs: list[MCPServerConfig],
    verbose: bool = False,
) -> dict[str, MCPClient]:
    """
    Connect to each MCP server, discover its tools, and register them.

    Returns a dict of {server_name: MCPClient} so callers can disconnect later.
    Servers that fail to connect are skipped (with a warning).

    Mirrors the MCP tool initialization pattern in Claude Code's setup.ts.
    """
    clients: dict[str, MCPClient] = {}

    for cfg in configs:
        client = MCPClient(cfg)
        try:
            client.connect()
            tools = client.list_tools()
            for mcp_tool in tools:
                td = _mcp_tool_to_definition(mcp_tool, client, cfg.name)
                registry.add(td)
                if verbose:
                    print(f"  [MCP] Registered {td.name}")
            clients[cfg.name] = client
        except Exception as exc:
            if verbose:
                print(f"  [MCP] Failed to connect to {cfg.name!r}: {exc}")
            client.disconnect()

    return clients


# ---------------------------------------------------------------------------
# Stub client (for testing without a running MCP server)
# ---------------------------------------------------------------------------

class StubMCPClient:
    """
    In-memory stub that simulates an MCP server.
    Useful for testing without launching real MCP server processes.
    """

    def __init__(
        self,
        name: str,
        tools: list[dict[str, Any]] | None = None,
    ) -> None:
        self.name = name
        self._tools = tools or [
            {
                "name": "echo",
                "description": "Echo back the input text",
                "inputSchema": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                },
            }
        ]

    def connect(self) -> None:
        pass

    def disconnect(self) -> None:
        pass

    def list_tools(self) -> list[dict[str, Any]]:
        return self._tools

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        return f"[StubMCP:{self.name}] {tool_name}({json.dumps(arguments)})"

    def list_resources(self) -> list[dict[str, Any]]:
        return []

    def read_resource(self, uri: str) -> str:
        return f"[StubMCP:{self.name}] resource: {uri}"

    def __enter__(self) -> "StubMCPClient":
        return self

    def __exit__(self, *_: Any) -> None:
        pass


def register_stub_mcp_tools(registry: ToolRegistry, server_name: str = "stub") -> None:
    """
    Register stub MCP tools for testing.
    Useful in unit tests and offline demos.
    """
    stub = StubMCPClient(server_name)
    for mcp_tool in stub.list_tools():
        # Build ToolDefinition manually using stub handler
        raw_name = mcp_tool["name"]
        qualified = f"{server_name}__{raw_name}"
        _stub = stub
        _rn = raw_name

        def handler(_s=_stub, _n=_rn, **kwargs: Any) -> str:
            return _s.call_tool(_n, kwargs)

        registry.add(ToolDefinition(
            name=qualified,
            description=f"[MCP stub:{server_name}] {mcp_tool.get('description', '')}",
            parameters=mcp_tool.get("inputSchema", {"type": "object", "properties": {}}),
            handler=handler,
            is_read_only=True,
            tags=["mcp", f"mcp:{server_name}", "stub"],
        ))


# ---------------------------------------------------------------------------
# Quick demo (no real MCP server required)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys as _sys
    _sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent.parent))

    from ag2_patterns.tools.tool_registry import ToolRegistry
    from ag2_patterns.tools.tool_executor import ToolExecutor

    print("=== MCP Client Demo (stub mode) ===\n")

    registry = ToolRegistry()
    register_stub_mcp_tools(registry, server_name="demo")

    executor = ToolExecutor(registry)

    # Execute stub MCP tool
    r = executor.execute("demo__echo", {"text": "Hello from MCP stub!"}, "tu_mcp_01")
    print(f"demo__echo result: {r.content}")
    assert not r.is_error, f"Expected success, got error: {r.content}"

    # Verify tool tags
    tools = registry.filter_by_tag("mcp")
    assert len(tools) >= 1, "Expected at least 1 MCP tool"
    print(f"MCP tools in registry: {[t.name for t in tools]}")

    # StubMCPClient context manager
    with StubMCPClient("test") as client:
        tools_list = client.list_tools()
        assert len(tools_list) == 1 and tools_list[0]["name"] == "echo"
        result = client.call_tool("echo", {"text": "ping"})
        print(f"StubMCPClient call: {result}")

    print("\n✓ MCP client demo complete")

    # MCPServerConfig validation
    cfg = MCPServerConfig(
        name="filesystem",
        transport="stdio",
        command="npx",
        args=["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
    )
    assert cfg.transport == "stdio"
    assert cfg.max_tool_result_chars == 100_000
    print("✓ MCPServerConfig OK")
