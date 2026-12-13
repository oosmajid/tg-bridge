"""Antigravity tool labels: one-line labels for the Telegram live tool feed.

Pure functions only, no I/O. Formats agy tool names and parameters concisely so the live feed matches
the Claude and Codex experience.
"""

import os
import re
import urllib.parse
from types import MappingProxyType
from typing import Any

BASH_COMMAND_CUT = 60
_SECRET_PATTERNS = (
    (re.compile(r"(https?://)[^@\s/]+@"), r"\1<redacted>@"),
    (re.compile(r"(?i)((?:proxy-)?authorization:\s*(?:bearer|basic)\s+|bearer\s+)\S+"), r"\1<redacted>"),
    (re.compile(r"(?i)((?:x-api-key|api-key|cookie):\s*)\S+"), r"\1<redacted>"),
    (re.compile(r"(?i)((?:^|\s)(?:-u|-U|--user|--proxy-user)(?:\s+|=))(?:'[^']*'|\"[^\"]*\"|\S+)"), r"\1<redacted>"),
    (re.compile(r"(?i)(--?(?:api[-_]?key|token|secret|password|passwd)[=\s]+)(?:'[^']*'|\"[^\"]*\"|\S+)"), r"\1<redacted>"),
    (re.compile(r"(?i)(\b(?:api_key|token|secret|password|passwd)\s*=\s*)(?:'[^']*'|\"[^\"]*\"|\S+)"), r"\1<redacted>"),
)


def _redact_cmd(text: str) -> str:
    out = text
    for pat, repl in _SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out
FILE_TOOL_LABELS = MappingProxyType({
    "view_file": "Read",
    "read_file": "Read",
    "write_to_file": "Write",
    "write_file": "Write",
    "replace_file_content": "Edit",
    "multi_replace_file_content": "Edit",
    "edit_file": "Edit",
    "sed_file": "Edit",
    "notebook_edit": "NotebookEdit",
})
PATH_KEYS = ("Path", "TargetFile", "AbsolutePath", "NotebookPath", "file_path", "path")


def rel_path(path: str, cwd: str | None) -> str:
    """Return `path` relative to `cwd` when inside it, otherwise unchanged."""
    if path and cwd and os.path.isabs(path):
        rel = os.path.relpath(path, cwd)
        if rel != ".." and not rel.startswith(".." + os.sep):
            return rel
    return path or ""


def _first_str(inp: dict[str, Any], *keys: str) -> str:
    for key in keys:
        val = inp.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _collapse(text: str, limit: int = BASH_COMMAND_CUT) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def tool_label(name: str, inp: Any, cwd: str | None) -> str:
    """Format an agy tool call into a single-line label for the progress feed."""
    params = inp if isinstance(inp, dict) else {}
    if name == "run_command":
        cmd = _first_str(params, "CommandLine", "command")
        return f"$ {_collapse(_redact_cmd(cmd))}" if cmd else "run_command"
    if name in FILE_TOOL_LABELS:
        verb = FILE_TOOL_LABELS[name]
        path = rel_path(_first_str(params, *PATH_KEYS), cwd)
        return f"{verb} {path}" if path else verb
    if name == "list_dir":
        path = rel_path(_first_str(params, "DirectoryPath", "path"), cwd)
        return f"List {path}" if path else "List"
    if name == "find_by_name":
        pattern = _first_str(params, "Pattern", "pattern")
        base = rel_path(_first_str(params, "SearchDirectory", "path"), cwd)
        label = f"Find {pattern}".rstrip()
        return f"{label} in {base}" if base else label
    if name == "grep_search":
        query = _first_str(params, "Query", "pattern")
        base = rel_path(_first_str(params, "SearchPath", "path"), cwd)
        label = f'Grep "{_collapse(query, 40)}"' if query else "Grep"
        return f"{label} in {base}" if base else label
    if name == "search_web":
        query = _first_str(params, "query", "Query")
        return f"WebSearch {_collapse(query, 50)}" if query else "WebSearch"
    if name in ("read_url_content", "open_browser_url", "read_browser_page"):
        url = _first_str(params, "Url", "url")
        parsed = urllib.parse.urlsplit(url)
        host = parsed.hostname or _collapse(_redact_cmd(url), 50)
        return f"WebFetch {host}" if host else name
    if name == "call_mcp_tool":
        srv = _first_str(params, "ServerName", "server")
        tool = _first_str(params, "ToolName", "tool")
        return f"{srv}:{tool}" if srv and tool else name
    if name == "invoke_subagent":
        role = _first_str(params, "Role", "TypeName")
        return f"Agent {_collapse(role, 50)}" if role else "Agent"
    if name == "run_workflow":
        desc = _first_str(params, "Description", "ScriptPath")
        return f"Workflow {_collapse(desc, 50)}" if desc else "Workflow"
    if name == "swarm":
        action = _first_str(params, "action")
        target = _first_str(params, "name", "title")
        detail = f"{action} {target}".strip()
        return f"Swarm {_collapse(detail, 50)}" if detail else "Swarm"
    if name == "ask_question":
        return "AskUser"
    return name
