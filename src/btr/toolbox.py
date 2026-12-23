"""CLI-native, model-agnostic tool discovery registry (`toolbox list | search | show`)."""
from __future__ import annotations

import argparse
import contextlib
import importlib.resources
import json
import os
import re
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .config import btr_home

BUILTIN_TOOLS: tuple[tuple[str, str], ...] = (
    ("mem", "btr.memory"),
    ("toolbox", "btr.toolbox"),
    ("ctx", "btr.ctx"),
    ("view", "btr.view"),
)

_VALID_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_POSIX_PARAM_ESCAPE_RE = re.compile(r'([\\"$`}])')


@dataclass
class ToolEntry:
    name: str
    description: str
    tags: list[str]
    tool_dir: str
    doc_path: str
    executable: str
    body: str
    note: str = ""


def is_valid_tool_name(name: str) -> bool:
    """Return True if *name* is a safe single-segment tool identifier (no path separators or traversal)."""
    if not name or name in (".", ".."):
        return False
    if "/" in name or "\\" in name or "\x00" in name:
        return False
    return bool(_VALID_TOOL_NAME_RE.fullmatch(name))


def _posix_default_param_escape(path: str) -> str:
    """Escape characters special inside double-quoted POSIX `${VAR:-<default>}` expansion."""
    return _POSIX_PARAM_ESCAPE_RE.sub(r"\\\1", path)


def _render_posix_shim(module: str, fallback_python: str) -> str:
    escaped = _posix_default_param_escape(fallback_python)
    return f'#!/bin/sh\nexec "${{BTR_PYTHON:-{escaped}}}" -m {module} "$@"\n'


def _render_windows_shim(module: str, fallback_python: str) -> str:
    escaped = fallback_python.replace("%", "%%")
    return (
        "@echo off\r\n"
        "setlocal\r\n"
        "if defined BTR_PYTHON (\r\n"
        f'  "%BTR_PYTHON%" -m {module} %*\r\n'
        ") else (\r\n"
        f'  "{escaped}" -m {module} %*\r\n'
        ")\r\n"
    )


def _write_shim_atomic(target: Path, content: str, *, executable: bool) -> None:
    """Atomically write *content* to *target* (chmod +x on POSIX) only when missing or changed."""
    desired = content.encode("utf-8")
    try:
        if (
            target.is_file()
            and target.read_bytes() == desired
            and (not executable or os.name == "nt" or os.access(target, os.X_OK))
        ):
            return
    except OSError:
        pass

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            f.write(desired)
        if executable and os.name != "nt":
            os.chmod(tmp_path, 0o755)
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
        raise


def ensure_builtin_shims(
    home: Path | None = None,
    *,
    python_executable: str | None = None,
) -> dict[str, Path]:
    """Materialize private `~/.btr/bin/` shims for built-in core tools (`mem`, `toolbox`)."""
    bin_dir = btr_home(home) / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    py = python_executable or sys.executable

    shims: dict[str, Path] = {}
    for name, module in BUILTIN_TOOLS:
        if os.name == "nt":
            target = bin_dir / f"{name}.cmd"
            _write_shim_atomic(target, _render_windows_shim(module, py), executable=False)
        else:
            target = bin_dir / name
            _write_shim_atomic(target, _render_posix_shim(module, py), executable=True)
        shims[name] = target.resolve()
    return shims


def default_tool_roots(home: Path | None = None) -> list[Path]:
    """Return ordered user tool search roots (later entries override earlier ones by tool name)."""
    roots: list[Path] = []
    user_tools = btr_home(home) / "tools"
    if user_tools.is_dir():
        roots.append(user_tools.resolve())
    env_dirs = os.environ.get("BTR_TOOLS_DIRS", "")
    if env_dirs:
        for raw in env_dirs.split(os.pathsep):
            raw = raw.strip()
            if raw:
                p = Path(raw).expanduser().resolve()
                if p.is_dir() and p not in roots:
                    roots.append(p)
    return roots


def _unquote_scalar(raw: str) -> str:
    """Strip a single matching pair of outer quotes while preserving internal quotes."""
    s = raw.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        return s[1:-1]
    return s


def _split_inline_list(inner: str) -> list[str]:
    """Split a YAML-style `[a, "b, c", 'd']` list respecting single and double quotes."""
    items: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    i = 0
    n = len(inner)
    while i < n:
        ch = inner[i]
        if quote is not None:
            if ch == "\\" and quote == '"' and i + 1 < n:
                buf.append(inner[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
                buf.append(ch)
                i += 1
                continue
            buf.append(ch)
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            i += 1
            continue
        if ch == ",":
            tok = _unquote_scalar("".join(buf))
            if tok:
                items.append(tok)
            buf.clear()
            i += 1
            continue
        buf.append(ch)
        i += 1
    tok = _unquote_scalar("".join(buf))
    if tok:
        items.append(tok)
    return items


def parse_tool_md_text(text: str) -> tuple[dict[str, Any], str]:
    """Parse minimal YAML-style frontmatter and markdown body from TOOL.md text without external deps."""
    normalized = text.lstrip("\ufeff").replace("\r\n", "\n")
    meta: dict[str, Any] = {}
    body = normalized
    m = re.match(r"^---\s*\n(.*?)\n---\s*(?:\n|$)(.*)$", normalized, re.DOTALL)
    if not m:
        return meta, body.strip()
    front, body = m.group(1), m.group(2).strip()
    current_list_key: str | None = None
    for raw_line in front.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("- ") and current_list_key:
            meta.setdefault(current_list_key, []).append(_unquote_scalar(line[2:]))
            continue
        current_list_key = None
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        key, val = key.strip(), val.strip()
        if not val:
            meta[key] = []
            current_list_key = key
        elif val.startswith("[") and val.endswith("]"):
            inner = val[1:-1].strip()
            meta[key] = _split_inline_list(inner) if inner else []
        else:
            meta[key] = _unquote_scalar(val)
    return meta, body


def parse_tool_md(path: Path) -> tuple[dict[str, Any], str]:
    """Parse minimal YAML-style frontmatter and markdown body from a TOOL.md file."""
    return parse_tool_md_text(path.read_text(encoding="utf-8"))


def _extract_description(meta: dict[str, Any], body: str) -> str:
    desc = str(meta.get("description") or "").strip()
    if not desc and body:
        for ln in body.splitlines():
            s = ln.strip().lstrip("#").strip()
            if s:
                return s
    return desc


def _extract_tags(meta: dict[str, Any]) -> list[str]:
    raw_tags = meta.get("tags") or []
    return [str(t) for t in raw_tags] if isinstance(raw_tags, list) else [str(raw_tags)]


def _inspect_executable(tool_dir: Path, name: str) -> tuple[Path | None, str]:
    """Locate a runnable tool executable within *tool_dir* and return `(path, status_note)`."""
    if not is_valid_tool_name(name):
        return None, ""
    root_resolved = tool_dir.resolve()

    def _safe_file(candidate: Path) -> Path | None:
        if not candidate.is_file():
            return None
        try:
            resolved = candidate.resolve()
        except OSError:
            return None
        if not resolved.is_relative_to(root_resolved):
            return None
        return resolved

    if os.name == "nt":
        exts = (".cmd", ".bat", ".exe", ".ps1", "")
        candidates = [tool_dir / f"{name}{ext}" for ext in exts] + [
            tool_dir / "bin" / f"{name}{ext}" for ext in exts
        ]
        for c in candidates:
            resolved = _safe_file(c)
            if resolved is not None:
                return resolved, ""
        return None, ""

    candidates = [
        tool_dir / name,
        tool_dir / "bin" / name,
    ]
    for c in candidates:
        resolved = _safe_file(c)
        if resolved is not None and os.access(resolved, os.X_OK):
            return resolved, ""
    for c in candidates:
        resolved = _safe_file(c)
        if resolved is not None:
            return None, "not set to executable"
    return None, ""


def _builtin_shim_path(home: Path | None, name: str) -> Path:
    bin_dir = btr_home(home) / "bin"
    return (bin_dir / (f"{name}.cmd" if os.name == "nt" else name)).resolve()


def _discover_builtin_tools(
    home: Path | None = None,
    *,
    ensure_shims: bool = True,
) -> dict[str, ToolEntry]:
    """Load packaged built-in TOOL.md docs via importlib.resources (optionally writing `~/.btr/bin/` shims)."""
    shims: dict[str, Path] = {}
    if ensure_shims:
        try:
            shims = ensure_builtin_shims(home=home)
        except OSError:
            shims = {}
    builtin_root = importlib.resources.files("btr").joinpath("builtin_tools")
    entries: dict[str, ToolEntry] = {}
    for name, _module in BUILTIN_TOOLS:
        doc_res = builtin_root.joinpath(name).joinpath("TOOL.md")
        try:
            text = doc_res.read_text(encoding="utf-8")
            meta, body = parse_tool_md_text(text)
        except (FileNotFoundError, OSError, UnicodeDecodeError, ValueError) as exc:
            print(f"toolbox: warning: failed to load built-in tool {name!r}: {exc}", file=sys.stderr)
            continue
        shim = shims.get(name) or _builtin_shim_path(home, name)
        exe_str = str(shim) if shim.is_file() else ""
        entries[name] = ToolEntry(
            name=name,
            description=_extract_description(meta, body),
            tags=_extract_tags(meta),
            tool_dir=str(shim.parent),
            doc_path=str(doc_res),
            executable=exe_str,
            body=body,
            note="",
        )
    return entries


def discover_tools(
    roots: list[Path] | None = None,
    home: Path | None = None,
    *,
    ensure_shims: bool = False,
) -> list[ToolEntry]:
    """Discover built-in packaged tools plus `<root>/<name>/TOOL.md` entries across configured tool roots."""
    by_name: dict[str, ToolEntry] = {}
    if roots is None:
        by_name.update(_discover_builtin_tools(home=home, ensure_shims=ensure_shims))
        scan_roots = default_tool_roots(home)
    else:
        scan_roots = roots

    for root in scan_roots:
        if not root.is_dir():
            continue
        try:
            children = sorted(root.iterdir())
        except OSError as exc:
            print(f"toolbox: warning: cannot scan {root}: {exc}", file=sys.stderr)
            continue
        for child in children:
            if not child.is_dir() or child.name.startswith("."):
                continue
            doc = child / "TOOL.md"
            if not doc.is_file():
                continue
            try:
                meta, body = parse_tool_md(doc)
            except (OSError, UnicodeDecodeError, ValueError) as exc:
                print(f"toolbox: warning: skipping {doc}: {exc}", file=sys.stderr)
                continue
            name = str(meta.get("name") or child.name).strip()
            if not is_valid_tool_name(name):
                print(f"toolbox: warning: skipping {doc}: invalid tool name {name!r}", file=sys.stderr)
                continue
            exe, note = _inspect_executable(child, name)
            by_name[name] = ToolEntry(
                name=name,
                description=_extract_description(meta, body),
                tags=_extract_tags(meta),
                tool_dir=str(child.resolve()),
                doc_path=str(doc.resolve()),
                executable=str(exe) if exe else "",
                body=body,
                note=note,
            )
    return [by_name[k] for k in sorted(by_name)]


def tool_bin_dirs(roots: list[Path] | None = None, home: Path | None = None) -> list[Path]:
    """Return deduplicated executable parent directories to prepend to PATH (user overrides before ~/.btr/bin)."""
    builtin_bin = (btr_home(home) / "bin").resolve() if roots is None else None
    dirs: list[Path] = []
    seen: set[Path] = set()
    include_builtin_bin = False
    for tool in discover_tools(roots=roots, home=home, ensure_shims=(roots is None)):
        if not tool.executable:
            continue
        parent = Path(tool.executable).parent.resolve()
        if builtin_bin is not None and parent == builtin_bin:
            include_builtin_bin = True
            continue
        if parent not in seen:
            seen.add(parent)
            dirs.append(parent)
    if include_builtin_bin and builtin_bin is not None:
        dirs.append(builtin_bin)
    return dirs


def search_tools(query: str, *, roots: list[Path] | None = None, home: Path | None = None) -> list[dict[str, Any]]:
    """Case-insensitive search across tool name, description, tags, and TOOL.md body."""
    terms = [t.lower() for t in query.strip().split() if t.strip()]
    tools = discover_tools(roots=roots, home=home)
    if not terms:
        return [{"tool": t, "matched_lines": []} for t in tools]
    results: list[dict[str, Any]] = []
    for tool in tools:
        haystack = "\n".join([tool.name, tool.description, " ".join(tool.tags), tool.body]).lower()
        if not all(term in haystack for term in terms):
            continue
        matched_lines: list[str] = []
        for ln in tool.body.splitlines():
            low = ln.lower()
            if any(term in low for term in terms):
                matched_lines.append(ln.strip())
                if len(matched_lines) >= 4:
                    break
        results.append({"tool": tool, "matched_lines": matched_lines})
    return results


def show_tool(name: str, *, roots: list[Path] | None = None, home: Path | None = None) -> ToolEntry | None:
    for tool in discover_tools(roots=roots, home=home, ensure_shims=False):
        if tool.name == name:
            return tool
    return None


def _tool_summary_dict(t: ToolEntry) -> dict[str, Any]:
    d: dict[str, Any] = {
        "name": t.name,
        "description": t.description,
        "tags": t.tags,
        "executable": t.executable,
    }
    if t.note:
        d["note"] = t.note
    return d


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="toolbox",
        description="Discover local CLI tools and runnable usage examples.",
    )
    p.add_argument("--home", default=None, help="Override $BTR_HOME (default: ~/.btr)")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="List available local CLI tools")
    p_list.add_argument("--json", action="store_true", help="Emit JSON output")
    p_list.add_argument("--home", default=argparse.SUPPRESS, help="Override $BTR_HOME (default: ~/.btr)")

    p_search = sub.add_parser("search", help="Search tool names, descriptions, tags, and examples")
    p_search.add_argument("query", help="Search keywords")
    p_search.add_argument("--json", action="store_true", help="Emit JSON output")
    p_search.add_argument("--home", default=argparse.SUPPRESS, help="Override $BTR_HOME (default: ~/.btr)")

    p_show = sub.add_parser("show", aliases=["example"], help="Show usage and examples for a tool")
    p_show.add_argument("name", help="Tool name")
    p_show.add_argument("--json", action="store_true", help="Emit JSON output")
    p_show.add_argument("--home", default=argparse.SUPPRESS, help="Override $BTR_HOME (default: ~/.btr)")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    home_override = Path(args.home) if args.home is not None else None

    if args.cmd == "list":
        tools = discover_tools(home=home_override)
        if args.json:
            print(json.dumps([_tool_summary_dict(t) for t in tools], indent=2, ensure_ascii=False))
        elif not tools:
            print("(no tools discovered)")
        else:
            for t in tools:
                tags = f" [{', '.join(t.tags)}]" if t.tags else ""
                note = f" ({t.note})" if t.note else ""
                print(f"- {t.name}: {t.description}{tags}{note}")
        return 0

    if args.cmd == "search":
        hits = search_tools(args.query, home=home_override)
        if args.json:
            print(json.dumps(
                [
                    {**_tool_summary_dict(h["tool"]), "matched_lines": h["matched_lines"]}
                    for h in hits
                ],
                indent=2, ensure_ascii=False,
            ))
        elif not hits:
            print(f"No tools matched {args.query!r}.")
        else:
            for h in hits:
                t = h["tool"]
                note = f" ({t.note})" if t.note else ""
                print(f"- {t.name}: {t.description}{note}")
                for ln in h["matched_lines"]:
                    print(f"    {ln}")
        return 0

    if args.cmd in ("show", "example"):
        tool = show_tool(args.name, home=home_override)
        if tool is None:
            print(f"toolbox: unknown tool {args.name!r}. Run `toolbox list` to see available tools.", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(asdict(tool), indent=2, ensure_ascii=False))
        else:
            print(f"# {tool.name}")
            if tool.description:
                print(tool.description)
            if tool.executable:
                print(f"Executable: {tool.executable}")
            elif tool.note:
                print(f"Status: {tool.note}")
            print()
            print(tool.body)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
