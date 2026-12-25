"""CLI-native, model-agnostic tool discovery registry (`toolbox list | search | show`)."""
from __future__ import annotations

import contextlib
import importlib.resources
import json
import os
import re
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated, Any

import cyclopts
import yaml
from cyclopts import Parameter

from .cli_schemas import run_cli_app
from .config import btr_home

BUILTIN_TOOLS: tuple[tuple[str, str], ...] = (
    ("mem", "btr.memory"), ("toolbox", "btr.toolbox"), ("ctx", "btr.ctx"), ("view", "btr.view"), ("btr", "btr"),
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
    return bool(name and name not in (".", "..") and not any(c in name for c in ("/", "\\", "\x00")) and _VALID_TOOL_NAME_RE.fullmatch(name))


def _render_posix_shim(module: str, fallback_python: str) -> str:
    escaped = _POSIX_PARAM_ESCAPE_RE.sub(r"\\\1", fallback_python)
    return f'#!/bin/sh\nexec "${{BTR_PYTHON:-{escaped}}}" -m {module} "$@"\n'


def _render_windows_shim(module: str, fallback_python: str) -> str:
    escaped = fallback_python.replace("%", "%%")
    return f'@echo off\r\nsetlocal\r\nif defined BTR_PYTHON (\r\n  "%BTR_PYTHON%" -m {module} %*\r\n) else (\r\n  "{escaped}" -m {module} %*\r\n)\r\n'


def _write_shim_atomic(target: Path, content: str, *, executable: bool) -> None:
    desired = content.encode("utf-8")
    with contextlib.suppress(OSError):
        if target.is_file() and target.read_bytes() == desired and (not executable or os.name == "nt" or os.access(target, os.X_OK)):
            return
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False) as f:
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


def write_module_shim(bin_dir: Path, name: str, module: str, *, python_executable: str | None = None, windows: bool | None = None) -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    py = python_executable or sys.executable
    use_win = (os.name == "nt") if windows is None else windows
    target = bin_dir / (f"{name}.cmd" if use_win else name)
    _write_shim_atomic(target, _render_windows_shim(module, py) if use_win else _render_posix_shim(module, py), executable=not use_win)
    return target.resolve()


def ensure_builtin_shims(home: Path | None = None, *, python_executable: str | None = None) -> dict[str, Path]:
    bin_dir = btr_home(home) / "bin"
    return {name: write_module_shim(bin_dir, name, mod, python_executable=python_executable) for name, mod in BUILTIN_TOOLS}


def default_tool_roots(home: Path | None = None) -> list[Path]:
    roots: list[Path] = []
    if (user_tools := btr_home(home) / "tools").is_dir():
        roots.append(user_tools.resolve())
    for raw in os.environ.get("BTR_TOOLS_DIRS", "").split(os.pathsep):
        if (s := raw.strip()) and (p := Path(s).expanduser().resolve()).is_dir() and p not in roots:
            roots.append(p)
    return roots


def parse_tool_md_text(text: str) -> tuple[dict[str, Any], str]:
    normalized = text.lstrip("\ufeff").replace("\r\n", "\n")
    m = re.match(r"^---\s*\n(.*?)\n---\s*(?:\n|$)(.*)$", normalized, re.DOTALL)
    if not m:
        return {}, normalized.strip()
    try:
        loaded = yaml.safe_load(m.group(1))
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML frontmatter: {exc}") from exc
    if loaded is None:
        return {}, m.group(2).strip()
    if not isinstance(loaded, dict):
        raise ValueError(f"YAML frontmatter must be a mapping, got {type(loaded).__name__}")
    return {str(k): v for k, v in loaded.items()}, m.group(2).strip()


def parse_tool_md(path: Path) -> tuple[dict[str, Any], str]:
    return parse_tool_md_text(path.read_text(encoding="utf-8"))


def _extract_description(meta: dict[str, Any], body: str) -> str:
    if desc := str(meta.get("description") or "").strip():
        return desc
    return next((s for ln in body.splitlines() if (s := ln.strip().lstrip("#").strip())), "")


def _extract_tags(meta: dict[str, Any]) -> list[str]:
    raw = meta.get("tags") or []
    return [str(t) for t in raw] if isinstance(raw, list) else [str(raw)]


def _inspect_executable(tool_dir: Path, name: str) -> tuple[Path | None, str]:
    if not is_valid_tool_name(name):
        return None, ""
    root_res = tool_dir.resolve()

    def _safe(cand: Path) -> Path | None:
        if not cand.is_file():
            return None
        try:
            r = cand.resolve()
        except OSError:
            return None
        return r if r.is_relative_to(root_res) else None

    if os.name == "nt":
        exts = (".cmd", ".bat", ".exe", ".ps1", "")
        cands = [tool_dir / f"{name}{e}" for e in exts] + [tool_dir / "bin" / f"{name}{e}" for e in exts]
        return next(((r, "") for c in cands if (r := _safe(c)) is not None), (None, ""))
    cands = [tool_dir / name, tool_dir / "bin" / name]
    for c in cands:
        if (r := _safe(c)) is not None and os.access(r, os.X_OK):
            return r, ""
    return (None, "not set to executable") if any(_safe(c) is not None for c in cands) else (None, "")


def _discover_builtin_tools(home: Path | None = None, *, ensure_shims: bool = True) -> dict[str, ToolEntry]:
    shims: dict[str, Path] = {}
    if ensure_shims:
        with contextlib.suppress(OSError):
            shims = ensure_builtin_shims(home=home)
    builtin_root = importlib.resources.files("btr").joinpath("builtin_tools")
    entries: dict[str, ToolEntry] = {}
    for name, _ in BUILTIN_TOOLS:
        doc_res = builtin_root.joinpath(name).joinpath("TOOL.md")
        try:
            meta, body = parse_tool_md_text(doc_res.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, UnicodeDecodeError, ValueError) as exc:
            print(f"toolbox: warning: failed to load built-in tool {name!r}: {exc}", file=sys.stderr)
            continue
        shim = shims.get(name) or (btr_home(home) / "bin" / (f"{name}.cmd" if os.name == "nt" else name)).resolve()
        entries[name] = ToolEntry(
            name=name, description=_extract_description(meta, body), tags=_extract_tags(meta),
            tool_dir=str(shim.parent), doc_path=str(doc_res), executable=str(shim) if shim.is_file() else "", body=body,
        )
    return entries


def discover_tools(roots: list[Path] | None = None, home: Path | None = None, *, ensure_shims: bool = False) -> list[ToolEntry]:
    by_name = _discover_builtin_tools(home=home, ensure_shims=ensure_shims) if roots is None else {}
    for root in (default_tool_roots(home) if roots is None else roots):
        if not root.is_dir():
            continue
        try:
            children = sorted(root.iterdir())
        except OSError as exc:
            print(f"toolbox: warning: cannot scan {root}: {exc}", file=sys.stderr)
            continue
        for child in children:
            if not child.is_dir() or child.name.startswith(".") or not (doc := child / "TOOL.md").is_file():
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
                name=name, description=_extract_description(meta, body), tags=_extract_tags(meta),
                tool_dir=str(child.resolve()), doc_path=str(doc.resolve()), executable=str(exe) if exe else "", body=body, note=note,
            )
    return [by_name[k] for k in sorted(by_name)]


def tool_bin_dirs(roots: list[Path] | None = None, home: Path | None = None) -> list[Path]:
    builtin_bin = (btr_home(home) / "bin").resolve() if roots is None else None
    dirs: list[Path] = []
    seen: set[Path] = set()
    include_builtin = False
    for tool in discover_tools(roots=roots, home=home, ensure_shims=(roots is None)):
        if not tool.executable:
            continue
        parent = Path(tool.executable).parent.resolve()
        if builtin_bin is not None and parent == builtin_bin:
            include_builtin = True
        elif parent not in seen:
            seen.add(parent)
            dirs.append(parent)
    if include_builtin and builtin_bin is not None:
        dirs.append(builtin_bin)
    return dirs


def search_tools(query: str, *, roots: list[Path] | None = None, home: Path | None = None) -> list[dict[str, Any]]:
    terms = [t.lower() for t in query.strip().split() if t.strip()]
    tools = discover_tools(roots=roots, home=home)
    if not terms:
        return [{"tool": t, "matched_lines": []} for t in tools]
    out: list[dict[str, Any]] = []
    for t in tools:
        hay = "\n".join([t.name, t.description, " ".join(t.tags), t.body]).lower()
        if all(term in hay for term in terms):
            matched = [ln.strip() for ln in t.body.splitlines() if any(term in ln.lower() for term in terms)][:4]
            out.append({"tool": t, "matched_lines": matched})
    return out


def show_tool(name: str, *, roots: list[Path] | None = None, home: Path | None = None) -> ToolEntry | None:
    return next((t for t in discover_tools(roots=roots, home=home, ensure_shims=False) if t.name == name), None)


def _tool_summary_dict(t: ToolEntry) -> dict[str, Any]:
    return {"name": t.name, "description": t.description, "tags": t.tags, "executable": t.executable, **({"note": t.note} if t.note else {})}


def build_parser() -> cyclopts.App:
    app = cyclopts.App(name="toolbox", help="Discover local CLI tools and runnable usage examples.", help_format="plaintext")

    @app.command(name="list")
    def _list(*, as_json: Annotated[bool, Parameter(name="--json", negative="")] = False, home: str | None = None) -> int:
        tools = discover_tools(home=Path(home) if home else None)
        if as_json:
            print(json.dumps([_tool_summary_dict(t) for t in tools], indent=2, ensure_ascii=False))
        elif not tools:
            print("(no tools discovered)")
        else:
            for t in tools:
                print(f"- {t.name}: {t.description}{f' [{', '.join(t.tags)}]' if t.tags else ''}{f' ({t.note})' if t.note else ''}")
        return 0

    @app.command
    def search(query: str, *, as_json: Annotated[bool, Parameter(name="--json", negative="")] = False, home: str | None = None) -> int:
        hits = search_tools(query, home=Path(home) if home else None)
        if as_json:
            print(json.dumps([{**_tool_summary_dict(h["tool"]), "matched_lines": h["matched_lines"]} for h in hits], indent=2, ensure_ascii=False))
        elif not hits:
            print(f"No tools matched {query!r}.")
        else:
            for h in hits:
                t = h["tool"]
                print(f"- {t.name}: {t.description}{f' ({t.note})' if t.note else ''}")
                for ln in h["matched_lines"]:
                    print(f"    {ln}")
        return 0

    @app.command(alias="example")
    def show(name: str, *, as_json: Annotated[bool, Parameter(name="--json", negative="")] = False, home: str | None = None) -> int:
        tool = show_tool(name, home=Path(home) if home else None)
        if tool is None:
            print(f"toolbox: unknown tool {name!r}. Run `toolbox list` to see available tools.", file=sys.stderr)
            return 1
        if as_json:
            print(json.dumps(asdict(tool), indent=2, ensure_ascii=False))
        else:
            print("\n".join([f"# {tool.name}", *([tool.description] if tool.description else []), *([f"Executable: {tool.executable}"] if tool.executable else ([f"Status: {tool.note}"] if tool.note else [])), "", tool.body]))
        return 0

    return app


def main(argv: list[str] | None = None) -> int:
    tokens = list(sys.argv[1:] if argv is None else argv)
    if len(tokens) >= 2 and tokens[0] == "--home":
        tokens = [*tokens[2:], tokens[0], tokens[1]]
    elif tokens and tokens[0].startswith("--home="):
        tokens = [*tokens[1:], tokens[0]]
    return run_cli_app(build_parser(), tokens, prog="toolbox")


if __name__ == "__main__":
    raise SystemExit(main())
