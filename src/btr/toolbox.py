"""CLI-native, model-agnostic tool discovery registry (`toolbox list | search | show`)."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .config import btr_home, repo_root


@dataclass
class ToolEntry:
    name: str
    description: str
    tags: list[str]
    tool_dir: str
    doc_path: str
    executable: str
    body: str


def default_tool_roots(home: Path | None = None) -> list[Path]:
    """Return ordered tool search roots (later entries override earlier ones by tool name)."""
    roots: list[Path] = []
    builtin = repo_root() / "tools"
    if builtin.is_dir():
        roots.append(builtin.resolve())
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


def parse_tool_md(path: Path) -> tuple[dict[str, Any], str]:
    """Parse minimal YAML-style frontmatter and markdown body from TOOL.md without external deps."""
    text = path.read_text(encoding="utf-8")
    meta: dict[str, Any] = {}
    body = text
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", text, re.S)
    if not m:
        return meta, body.strip()
    front, body = m.group(1), m.group(2).strip()
    current_list_key: str | None = None
    for raw_line in front.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("- ") and current_list_key:
            meta.setdefault(current_list_key, []).append(line[2:].strip().strip("\"'"))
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
            meta[key] = [item.strip().strip("\"'") for item in inner.split(",") if item.strip()] if inner else []
        else:
            meta[key] = val.strip("\"'")
    return meta, body


def _find_executable(tool_dir: Path, name: str) -> Path | None:
    if os.name == "nt":
        exts = (".cmd", ".bat", ".exe", ".ps1", "")
        candidates = [tool_dir / f"{name}{ext}" for ext in exts] + [
            tool_dir / "bin" / f"{name}{ext}" for ext in exts
        ]
        for c in candidates:
            if c.is_file():
                return c.resolve()
        return None
    candidates = [
        tool_dir / name,
        tool_dir / "bin" / name,
    ]
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c.resolve()
    for c in candidates:
        if c.is_file():
            return c.resolve()
    return None


def discover_tools(roots: list[Path] | None = None, home: Path | None = None) -> list[ToolEntry]:
    """Discover all `<root>/<name>/TOOL.md` entries across configured tool roots."""
    scan_roots = roots if roots is not None else default_tool_roots(home)
    by_name: dict[str, ToolEntry] = {}
    for root in scan_roots:
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            doc = child / "TOOL.md"
            if not doc.is_file():
                continue
            meta, body = parse_tool_md(doc)
            name = str(meta.get("name") or child.name).strip()
            desc = str(meta.get("description") or "").strip()
            if not desc and body:
                for ln in body.splitlines():
                    s = ln.strip().lstrip("#").strip()
                    if s:
                        desc = s
                        break
            raw_tags = meta.get("tags") or []
            tags = [str(t) for t in raw_tags] if isinstance(raw_tags, list) else [str(raw_tags)]
            exe = _find_executable(child, name)
            by_name[name] = ToolEntry(
                name=name,
                description=desc,
                tags=tags,
                tool_dir=str(child.resolve()),
                doc_path=str(doc.resolve()),
                executable=str(exe) if exe else "",
                body=body,
            )
    return [by_name[k] for k in sorted(by_name)]


def tool_bin_dirs(roots: list[Path] | None = None, home: Path | None = None) -> list[Path]:
    """Return deduplicated executable parent directories to prepend to PATH."""
    dirs: list[Path] = []
    seen: set[Path] = set()
    for tool in discover_tools(roots=roots, home=home):
        if not tool.executable:
            continue
        parent = Path(tool.executable).parent
        if parent not in seen:
            seen.add(parent)
            dirs.append(parent)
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
    for tool in discover_tools(roots=roots, home=home):
        if tool.name == name:
            return tool
    return None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="toolbox",
        description="Discover local CLI tools and runnable usage examples.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="List available local CLI tools")
    p_list.add_argument("--json", action="store_true", help="Emit JSON output")

    p_search = sub.add_parser("search", help="Search tool names, descriptions, tags, and examples")
    p_search.add_argument("query", help="Search keywords")
    p_search.add_argument("--json", action="store_true", help="Emit JSON output")

    p_show = sub.add_parser("show", aliases=["example"], help="Show usage and examples for a tool")
    p_show.add_argument("name", help="Tool name")
    p_show.add_argument("--json", action="store_true", help="Emit JSON output")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "list":
        tools = discover_tools()
        if args.json:
            print(json.dumps(
                [{"name": t.name, "description": t.description, "tags": t.tags, "executable": t.executable}
                 for t in tools],
                indent=2, ensure_ascii=False,
            ))
        elif not tools:
            print("(no tools discovered)")
        else:
            for t in tools:
                tags = f" [{', '.join(t.tags)}]" if t.tags else ""
                print(f"- {t.name}: {t.description}{tags}")
        return 0

    if args.cmd == "search":
        hits = search_tools(args.query)
        if args.json:
            print(json.dumps(
                [
                    {
                        "name": h["tool"].name,
                        "description": h["tool"].description,
                        "tags": h["tool"].tags,
                        "executable": h["tool"].executable,
                        "matched_lines": h["matched_lines"],
                    }
                    for h in hits
                ],
                indent=2, ensure_ascii=False,
            ))
        elif not hits:
            print(f"No tools matched {args.query!r}.")
        else:
            for h in hits:
                t = h["tool"]
                print(f"- {t.name}: {t.description}")
                for ln in h["matched_lines"]:
                    print(f"    {ln}")
        return 0

    if args.cmd in ("show", "example"):
        tool = show_tool(args.name)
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
            print()
            print(tool.body)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
