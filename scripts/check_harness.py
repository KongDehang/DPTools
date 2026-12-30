"""Universal deterministic harness checker (zero third-party dependencies).

Supports all languages (secrets, conflict markers, file size, banned imports,
test-assertion tampering) plus deep AST rules for Python repositories.

Usage:
  python scripts/check_harness.py
  python scripts/check_harness.py --target src/
  python scripts/check_harness.py --check-test-tamper
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import json
import re
import subprocess
import sys
from pathlib import Path

DEFAULT_CONFIG = {
    "target_dirs": ["src", "app", "lib"],
    "pure_dirs": ["src/domain", "domain"],
    "pure_forbidden_imports": ["http", "urllib", "socket", "requests", "subprocess", "pathlib", "os"],
    "banned_dependencies": [],
    "max_file_lines": 500,
    "max_file_lines_overrides": {},
    "legacy_silent_except_allowlist": {},
    "forbid_utf8_bom": True,
    "forbidden_tracked_globs": ["*.pyc", "*.pyo", ".env"],
    "ignore_dirs": [".git", "__pycache__", "node_modules", ".venv", "venv", "dist", "build", ".pytest_cache"],
    "code_extensions": [".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs", ".java"],
}

SECRET_PATTERNS = [
    (re.compile(r"sk-[A-Za-z0-9]{20,}"), "OpenAI/LLM API key"),
    (re.compile(r"AIza[0-9A-Za-z\-_]{30,}"), "Google/Gemini API key"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "AWS Access Key ID"),
    (re.compile(r"ghp_[A-Za-z0-9]{30,}"), "GitHub Personal Access Token"),
    (re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"), "Private key material"),
]

CONFLICT_RE = re.compile(r"^(<{7}\s|={7}$|>{7}\s)", re.MULTILINE)


def load_config(repo_root: Path) -> dict:
    cfg = dict(DEFAULT_CONFIG)
    cfg_path = repo_root / "harness.config.json"
    if cfg_path.is_file():
        user_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg.update(user_cfg)
    return cfg


def iter_files(target: Path, cfg: dict) -> list[Path]:
    ignore = set(cfg["ignore_dirs"])
    exts = set(cfg["code_extensions"])
    if target.is_file():
        return [target]
    result: list[Path] = []
    if not target.exists():
        return result
    for p in sorted(target.rglob("*")):
        if not p.is_file():
            continue
        if any(part in ignore for part in p.parts):
            continue
        if p.suffix.lower() in exts:
            result.append(p)
    return result


def check_generic_text(path: Path, rel: str, raw_bytes: bytes, text: str, cfg: dict) -> list[str]:
    issues: list[str] = []
    if cfg.get("forbid_utf8_bom", True) and raw_bytes.startswith(b"\xef\xbb\xbf"):
        issues.append(
            f"[HYGIENE-001] {rel} starts with a UTF-8 BOM (U+FEFF). "
            "FIX: Re-save file as UTF-8 without BOM so AST tools and cross-platform parsers work cleanly."
        )

    lines = text.splitlines()
    overrides = cfg.get("max_file_lines_overrides", {})
    max_lines = int(overrides.get(rel, cfg.get("max_file_lines", 500)))
    if len(lines) > max_lines:
        issues.append(
            f"[SIZE-001] {rel} has {len(lines)} lines (limit {max_lines}). "
            "FIX: Split into smaller cohesive modules (< 300 lines each) instead of growing a God Class."
        )

    if CONFLICT_RE.search(text):
        issues.append(
            f"[GIT-001] {rel} contains unresolved Git merge conflict markers. "
            "FIX: Resolve conflicts cleanly before running verification."
        )

    for idx, line in enumerate(lines, 1):
        for pat, label in SECRET_PATTERNS:
            if pat.search(line):
                issues.append(
                    f"[SEC-001] {rel}:{idx} potential hardcoded {label}. "
                    "FIX: Move secrets to environment variables and never commit credentials."
                )

    for banned in cfg.get("banned_dependencies", []):
        imp_re = re.compile(rf"(?:^|\s)(?:import|from|require\()\s*['\"]?{re.escape(banned)}\b")
        for idx, line in enumerate(lines, 1):
            if imp_re.search(line):
                issues.append(
                    f"[ARCH-003] {rel}:{idx} uses banned dependency `{banned}`. "
                    "FIX: Replace with approved stack or get explicit human approval."
                )
    return issues


def check_python_ast(path: Path, rel: str, text: str, is_pure: bool, cfg: dict) -> list[str]:
    issues: list[str] = []
    clean_text = text.lstrip("\ufeff")
    try:
        tree = ast.parse(clean_text, filename=str(path))
    except SyntaxError as exc:
        return [f"[SYNTAX-001] {rel}:{exc.lineno} Python syntax error: {exc.msg}. FIX: Fix syntax before testing."]

    pure_forbidden = set(cfg.get("pure_forbidden_imports", []))
    banned_deps = set(cfg.get("banned_dependencies", []))
    silent_allowlist = cfg.get("legacy_silent_except_allowlist", {})
    allowed_silent = int(silent_allowlist.get(rel, 0))
    silent_hits: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            if node.type is None:
                issues.append(
                    f"[ARCH-001] {rel}:{node.lineno} bare `except:` is forbidden. "
                    "FIX: Catch explicit exception types and handle or count them."
                )
            elif any(isinstance(stmt, ast.Pass) for stmt in node.body):
                silent_hits.append(
                    f"[ARCH-001] {rel}:{node.lineno} silent `except ...: pass` swallows errors. "
                    "FIX: Log/count the failure or raise a structured domain error."
                )

        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = (
                [a.name.split(".")[0] for a in node.names]
                if isinstance(node, ast.Import)
                else ([node.module.split(".")[0]] if node.module else [])
            )
            for mod in mods:
                if mod in banned_deps:
                    issues.append(
                        f"[ARCH-003] {rel}:{node.lineno} banned import `{mod}`. "
                        "FIX: Use standard library or approved packages in AGENTS.md."
                    )
                if is_pure and mod in pure_forbidden:
                    issues.append(
                        f"[ARCH-002] {rel}:{node.lineno} pure domain layer imports `{mod}`. "
                        "FIX: Keep domain logic pure; move IO/UI/network calls to adapter layer."
                    )

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"eval", "exec"}:
                issues.append(
                    f"[SEC-002] {rel}:{node.lineno} dangerous `{node.func.id}()` call. "
                    "FIX: Use safe parsing (e.g. json.loads) or explicit dispatch tables."
                )

    if len(silent_hits) > allowed_silent:
        issues.extend(silent_hits[allowed_silent:])
    return issues


def check_tracked_artifacts(repo_root: Path, cfg: dict) -> list[str]:
    globs = cfg.get("forbidden_tracked_globs", [])
    if not globs:
        return []
    try:
        res = subprocess.run(["git", "ls-files"], cwd=repo_root, capture_output=True, text=True)
    except FileNotFoundError:
        return []
    if res.returncode != 0:
        return []
    issues: list[str] = []
    for tracked in res.stdout.splitlines():
        name = Path(tracked).name
        if any(fnmatch.fnmatch(tracked, g) or fnmatch.fnmatch(name, g) for g in globs):
            issues.append(
                f"[HYGIENE-002] Tracked build/secret artifact in git index: `{tracked}`. "
                "FIX: Run `git rm --cached` and add pattern to `.gitignore`."
            )
    return issues


def check_test_tampering(repo_root: Path, diff_base: str | None) -> list[str]:
    """Flag deleted assertions in test files via git diff (anti-cheating guard)."""
    cmd = ["git", "diff", "--unified=0"]
    if diff_base:
        cmd.append(f"{diff_base}..HEAD")
    try:
        res = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True)
    except FileNotFoundError:
        return []
    if res.returncode != 0:
        return []

    issues: list[str] = []
    cur_file = ""
    assert_re = re.compile(r"^-(?!-).*\b(assert|expect\(|pytest\.raises|assertEqual|t\.Fatal|t\.Error)\b")
    for line in res.stdout.splitlines():
        if line.startswith("+++ b/"):
            cur_file = line[6:]
            continue
        is_test = bool(re.search(r"(^|/)tests?/|(_test|\.test|\.spec)\.", cur_file))
        if is_test and assert_re.search(line):
            issues.append(
                f"[TEST-TAMPER] {cur_file} deleted an assertion line: `{line[1:].strip()[:80]}`. "
                "FIX: Do not weaken or delete test assertions to make failing code pass; confirm with human if spec changed."
            )
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description="Universal deterministic agent harness guard")
    parser.add_argument("--root", default=".", help="Repository root directory")
    parser.add_argument("--target", default=None, help="Specific file or directory to check")
    parser.add_argument("--check-test-tamper", action="store_true", help="Detect deleted test assertions in git diff")
    parser.add_argument("--diff-base", default=None, help="Optional git base ref for --check-test-tamper")
    args = parser.parse_args()

    repo_root = Path(args.root).resolve()
    cfg = load_config(repo_root)

    files: list[Path] = []
    if args.target:
        files = iter_files(Path(args.target), cfg)
    else:
        for d in cfg.get("target_dirs", ["src"]):
            files.extend(iter_files(repo_root / d, cfg))

    pure_markers = [d.strip("/") for d in cfg.get("pure_dirs", [])]
    all_issues: list[str] = []

    for f in files:
        raw_bytes = f.read_bytes()
        text = raw_bytes.decode("utf-8", errors="replace")
        rel = f.resolve().relative_to(repo_root).as_posix() if repo_root in f.resolve().parents else f.as_posix()
        all_issues.extend(check_generic_text(f, rel, raw_bytes, text, cfg))
        if f.suffix.lower() == ".py":
            is_pure = any(rel == m or rel.startswith(m + "/") or f"/{m}/" in f"/{rel}" for m in pure_markers)
            all_issues.extend(check_python_ast(f, rel, text, is_pure=is_pure, cfg=cfg))

    if not args.target:
        all_issues.extend(check_tracked_artifacts(repo_root, cfg))

    if args.check_test_tamper:
        all_issues.extend(check_test_tampering(repo_root, args.diff_base))

    if all_issues:
        print(f"HARNESS FAILED ({len(all_issues)} violation(s)):", file=sys.stderr)
        for item in all_issues:
            print(f"  - {item}", file=sys.stderr)
        return 2

    print(f"HARNESS OK: checked {len(files)} file(s), 0 violations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
