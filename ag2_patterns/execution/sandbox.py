"""
Sandbox
=======
Validación y sandboxing de comandos shell antes de ejecutarlos.

Fuente original (TypeScript):
  - src/utils/permissions/dangerousPatterns.ts  — DANGEROUS_PATTERNS regex list
  - src/utils/permissions/pathValidation.ts     — validatePath()
  - src/tools/BashTool/shouldUseSandbox.ts      — shouldUseSandbox()
  - src/utils/bash/commands.ts                  — extractOutputRedirections()
  - src/utils/permissions/shellRuleMatching.ts  — matchesShellRule()

Patrones extraídos:
  1. Lista de patrones peligrosos (rm -rf, dd, mkfs, etc.).
  2. Validación de rutas: no escapar del CWD permitido.
  3. Detección de output redirections que podrían sobrescribir ficheros críticos.
  4. Sandboxing con timeout y restricción de variables de entorno.
  5. Clasificación de comandos: read-only vs. mutating.

En AG2 esto se usa como capa de validación previa en el ToolExecutor.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Dangerous patterns (mirrors dangerousPatterns.ts)
# ---------------------------------------------------------------------------

DANGEROUS_PATTERNS: list[re.Pattern[str]] = [
    # Recursive delete
    re.compile(r"\brm\s+.*-[a-zA-Z]*r[a-zA-Z]*\s+(\/|\.\.)", re.IGNORECASE),
    re.compile(r"\brm\s+-rf\b", re.IGNORECASE),
    re.compile(r"\brm\s+-fr\b", re.IGNORECASE),
    # Disk formatting / wiping
    re.compile(r"\bmkfs\b", re.IGNORECASE),
    re.compile(r"\bdd\s.*of=\/dev\/", re.IGNORECASE),
    re.compile(r"\bshred\b", re.IGNORECASE),
    # Fork bomb
    re.compile(r":.*\(\).*\{.*:.*\|.*:.*\}", re.IGNORECASE),  # :(){ :|:& };:
    # Privilege escalation
    re.compile(r"\bsudo\s+rm\b", re.IGNORECASE),
    re.compile(r"\bsudo\s+dd\b", re.IGNORECASE),
    # Network: exfiltration
    re.compile(r"\bcurl\b.*-o\s*\/dev\/(?!null)", re.IGNORECASE),
    # Writing to /dev/null equivalent — destructive redirects
    re.compile(r">\s*\/dev\/s[a-z]+\d*\b"),   # > /dev/sda
]

# Patterns that are inherently read-only (safe without confirmation)
READ_ONLY_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"^(cat|head|tail|less|more|bat)\s", re.IGNORECASE),
    re.compile(r"^(ls|dir|find|locate)\s*", re.IGNORECASE),
    re.compile(r"^(grep|rg|ag|ack)\s", re.IGNORECASE),
    re.compile(r"^(echo|printf)\s", re.IGNORECASE),
    re.compile(r"^(git\s+(status|log|diff|show|branch|remote))\b", re.IGNORECASE),
    re.compile(r"^(pwd|whoami|hostname|uname|env|date|which|type)\s*$", re.IGNORECASE),
    re.compile(r"^(python|python3|node)\s+-c\s+['\"]print", re.IGNORECASE),
]


# ---------------------------------------------------------------------------
# Sandbox result
# ---------------------------------------------------------------------------

@dataclass
class SandboxCheckResult:
    """Result of a sandbox/validation check for a command."""
    is_safe: bool
    is_read_only: bool = False
    dangerous_pattern: str = ""
    path_violation: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def needs_confirmation(self) -> bool:
        return not self.is_safe or (not self.is_read_only and self.is_safe)


@dataclass
class CommandExecutionResult:
    """Result of a sandboxed command execution."""
    stdout: str
    stderr: str
    returncode: int
    timed_out: bool = False
    was_killed: bool = False

    @property
    def output(self) -> str:
        return self.stdout + (f"\n[stderr]\n{self.stderr}" if self.stderr else "")

    @property
    def success(self) -> bool:
        return self.returncode == 0 and not self.timed_out


# ---------------------------------------------------------------------------
# Sandbox validator
# ---------------------------------------------------------------------------

class CommandSandbox:
    """
    Validates and executes shell commands with safety checks.

    Usage:
        sandbox = CommandSandbox(allowed_cwd="/home/user/project")
        check = sandbox.check("rm -rf /")
        if not check.is_safe:
            raise PermissionError(check.dangerous_pattern)

        result = sandbox.execute("git status", timeout=30)
        print(result.output)
    """

    def __init__(
        self,
        allowed_cwd: str | None = None,
        extra_dangerous_patterns: list[str] | None = None,
        allowed_env_vars: list[str] | None = None,
        default_timeout: int = 120,
    ) -> None:
        self.allowed_cwd = Path(allowed_cwd).resolve() if allowed_cwd else None
        self.default_timeout = default_timeout
        self._extra_patterns = [
            re.compile(p, re.IGNORECASE) for p in (extra_dangerous_patterns or [])
        ]
        # Whitelist of env vars passed to subprocess (mirrors sandbox in Claude Code)
        self._allowed_env_vars = allowed_env_vars or [
            "PATH", "HOME", "USER", "LANG", "LC_ALL", "TERM",
            "VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONPATH",
        ]

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def check(self, command: str) -> SandboxCheckResult:
        """
        Validate a command before execution.
        Returns SandboxCheckResult with safety verdict.
        """
        warnings: list[str] = []

        # Check dangerous patterns
        all_patterns = DANGEROUS_PATTERNS + self._extra_patterns
        for pattern in all_patterns:
            if pattern.search(command):
                return SandboxCheckResult(
                    is_safe=False,
                    dangerous_pattern=f"Matches dangerous pattern: {pattern.pattern!r}",
                )

        # Check for output redirections to system paths
        redirect_violation = _check_output_redirections(command)
        if redirect_violation:
            return SandboxCheckResult(
                is_safe=False,
                dangerous_pattern=f"Dangerous output redirection: {redirect_violation}",
            )

        # Check path access
        if self.allowed_cwd:
            path_violation = self._check_paths(command)
            if path_violation:
                warnings.append(f"Path access warning: {path_violation}")

        # Detect read-only
        is_read_only = _is_read_only_command(command)

        return SandboxCheckResult(
            is_safe=True,
            is_read_only=is_read_only,
            warnings=warnings,
        )

    def _check_paths(self, command: str) -> str:
        """
        Check if command references paths outside the allowed CWD.
        Mirrors pathValidation.ts.
        """
        if not self.allowed_cwd:
            return ""
        # Simple heuristic: find absolute paths in the command
        abs_path_re = re.compile(r"(?<!\w)(\/[a-zA-Z0-9_.\-\/]+)")
        for match in abs_path_re.finditer(command):
            path_str = match.group(1)
            try:
                p = Path(path_str).resolve()
                # Allow /dev/null, /tmp, /usr/bin etc. (system paths)
                if str(p).startswith(("/dev/null", "/tmp", "/usr", "/bin", "/etc")):
                    continue
                # Check if it's outside allowed CWD and not a system path
                try:
                    p.relative_to(self.allowed_cwd)
                except ValueError:
                    return f"{path_str} is outside allowed directory {self.allowed_cwd}"
            except (OSError, ValueError):
                continue
        return ""

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def execute(
        self,
        command: str,
        timeout: int | None = None,
        cwd: str | None = None,
        env_override: dict[str, str] | None = None,
    ) -> CommandExecutionResult:
        """
        Execute a shell command in a restricted environment.
        Mirrors BashTool execution with sandbox config.
        """
        effective_timeout = timeout or self.default_timeout
        effective_cwd = cwd or (str(self.allowed_cwd) if self.allowed_cwd else None)

        # Build restricted environment
        env = _build_restricted_env(self._allowed_env_vars, env_override)

        try:
            proc = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=effective_timeout,
                cwd=effective_cwd,
                env=env,
            )
            return CommandExecutionResult(
                stdout=proc.stdout,
                stderr=proc.stderr,
                returncode=proc.returncode,
            )
        except subprocess.TimeoutExpired:
            return CommandExecutionResult(
                stdout="",
                stderr=f"Command timed out after {effective_timeout}s",
                returncode=-1,
                timed_out=True,
            )
        except Exception as e:
            return CommandExecutionResult(
                stdout="",
                stderr=str(e),
                returncode=-1,
            )

    def safe_execute(
        self,
        command: str,
        **kwargs: Any,
    ) -> CommandExecutionResult:
        """
        Check then execute. Raises PermissionError if unsafe.
        """
        check = self.check(command)
        if not check.is_safe:
            raise PermissionError(
                f"Unsafe command blocked: {check.dangerous_pattern}"
            )
        return self.execute(command, **kwargs)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _check_output_redirections(command: str) -> str:
    """
    Detect output redirections to system/critical paths.
    Mirrors extractOutputRedirections() in bash/commands.ts.
    """
    redirect_re = re.compile(r">\s*(/[a-zA-Z0-9_.\-\/]+)")
    dangerous_prefixes = ["/dev/sd", "/dev/hd", "/dev/nvme", "/etc/", "/boot/"]
    for match in redirect_re.finditer(command):
        target = match.group(1)
        for prefix in dangerous_prefixes:
            if target.startswith(prefix):
                return target
    return ""


def _is_read_only_command(command: str) -> bool:
    """Returns True if the command is likely read-only (safe without confirmation)."""
    cmd = command.strip()
    for pattern in READ_ONLY_PATTERNS:
        if pattern.match(cmd):
            return True
    return False


def _build_restricted_env(
    allowed_vars: list[str],
    overrides: dict[str, str] | None,
) -> dict[str, str]:
    """Build a minimal environment dict from the current env."""
    env: dict[str, str] = {}
    for var in allowed_vars:
        val = os.environ.get(var)
        if val is not None:
            env[var] = val
    if overrides:
        env.update(overrides)
    return env


def classify_command(command: str) -> str:
    """
    Classify a shell command as: 'read', 'write', 'execute', or 'dangerous'.
    Useful for permission decisions without a full check.
    """
    check = CommandSandbox().check(command)
    if not check.is_safe:
        return "dangerous"
    if check.is_read_only:
        return "read"
    if re.search(r"\b(write|edit|create|mkdir|cp|mv|ln|chmod|chown)\b", command, re.I):
        return "write"
    return "execute"


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sandbox = CommandSandbox(allowed_cwd="/home/user", default_timeout=10)

    commands = [
        "git status",
        "ls -la",
        "rm -rf /tmp/test",
        "echo hello > /etc/passwd",
        "cat /etc/hostname",
        "python3 -c \"print('hello')\"",
    ]

    for cmd in commands:
        check = sandbox.check(cmd)
        status = "✅ SAFE" if check.is_safe else "🚫 BLOCKED"
        ro = " (read-only)" if check.is_read_only else ""
        reason = f" — {check.dangerous_pattern}" if not check.is_safe else ""
        print(f"{status}{ro}: {cmd!r}{reason}")

    print("\n--- Executing safe command ---")
    result = sandbox.safe_execute("echo 'Hello from sandbox'")
    print(f"Output: {result.output.strip()}")
    print(f"Success: {result.success}")
