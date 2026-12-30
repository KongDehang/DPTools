"""Dual-mode PreToolUse safety hook for Antigravity AND Claude Code.

Automatically detects host schema from stdin JSON:
  - Antigravity `.agents/hooks.json` (`toolCall.args.CommandLine`):
      Exits 0 and emits camelCase protojson {"decision": "deny", "reason": "..."}
  - Claude Code `.claude/settings.json` (`tool_input.command`):
      Prints block message to stderr and exits 2
"""

from __future__ import annotations

import json
import re
import sys

DANGEROUS_COMMANDS = [
    (r"git\s+push\s+.*(--force|-f\b)", "Force-pushing history is blocked. Create a forward fix commit instead."),
    (r"--no-verify", "Bypassing pre-commit / lint verification via --no-verify is blocked."),
    (r"rm\s+-rf\s+(/|\.\.|~|\*)", "Broad recursive deletion is blocked. Target explicit project paths only."),
    (r"git\s+reset\s+--hard\s+HEAD~", "Discarding committed history requires explicit human confirmation."),
    (r"(cat|type|Get-Content)\s+.*\.env(\b|\.)", "Direct reading of .env credential files is blocked."),
]

PROTECTED_PATH_HINTS = ["infra/prod", "migrations/", "src/auth/"]


def inspect_command(cmd: str) -> str | None:
    for pat, reason in DANGEROUS_COMMANDS:
        if re.search(pat, cmd, flags=re.IGNORECASE):
            return reason
    return None


def inspect_path(path_str: str) -> str | None:
    norm = path_str.replace("\\", "/")
    for zone in PROTECTED_PATH_HINTS:
        if zone in norm:
            return f"Protected Tier-3 zone ({zone}) requires human-led review before editing."
    return None


def main() -> int:
    raw = sys.stdin.read().strip()
    if not raw:
        print("{}")
        return 0
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        print("{}")
        return 0

    # Detect Antigravity hooks.json payload vs Claude Code payload
    is_antigravity = "toolCall" in payload or "hookEventName" in payload

    if is_antigravity:
        tc = payload.get("toolCall", {})
        args = tc.get("args", {}) if isinstance(tc, dict) else {}
        cmd = str(args.get("CommandLine", ""))
        path_arg = str(args.get("Path", "") or args.get("TargetFile", ""))
        reason = inspect_command(cmd) or (inspect_path(path_arg) if path_arg else None)
        if reason:
            # Antigravity contract: exit 0 + strict camelCase JSON decision
            print(json.dumps({"decision": "deny", "reason": f"[HARNESS GUARD] {reason}"}, ensure_ascii=False))
            return 0
        print(json.dumps({"decision": "allow"}))
        return 0

    # Claude Code contract: stderr + exit 2 on block
    ti = payload.get("tool_input", {}) if isinstance(payload.get("tool_input"), dict) else {}
    cmd = str(ti.get("command", ""))
    path_arg = str(ti.get("file_path", "") or ti.get("path", ""))
    reason = inspect_command(cmd) or (inspect_path(path_arg) if path_arg else None)
    if reason:
        print(f"[HARNESS GUARD BLOCKED] {reason}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
