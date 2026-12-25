"""Built-in `view` CLI for attaching images and PDFs to the active `btr` turn (zero external deps)."""
from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path
from typing import Annotated

import cyclopts
from cyclopts import Parameter

from .cli_schemas import run_cli_app
from .types import Attachment

__all__ = ["MAX_ATTACHMENT_BYTES", "build_parser", "inspect_media_file", "main"]

MAX_ATTACHMENT_BYTES = 20 * 1024 * 1024  # 20 MiB inlineData cap
_JPEG_SOF = frozenset({0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF})


def _jpeg_dims(data: bytes) -> tuple[int, int] | None:
    i, n = 2, len(data)
    while i + 1 < n:
        if data[i] != 0xFF:
            i += 1
            continue
        while i < n and data[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = data[i]
        i += 1
        if marker in (0xD8, 0xD9) or (0xD0 <= marker <= 0xD7):
            continue
        if i + 2 > n:
            break
        seg_len = struct.unpack(">H", data[i : i + 2])[0]
        if seg_len < 2 or i + seg_len > n:
            break
        if marker in _JPEG_SOF and seg_len >= 7:
            h, w = struct.unpack(">HH", data[i + 3 : i + 7])
            return int(w), int(h)
        i += seg_len
    return None


def _webp_dims(data: bytes) -> tuple[int, int] | None:
    if len(data) < 30:
        return None
    chunk = data[12:16]
    if chunk == b"VP8X":
        return 1 + int.from_bytes(data[24:27], "little"), 1 + int.from_bytes(data[27:30], "little")
    if chunk == b"VP8 " and data[23:26] == b"\x9d\x01\x2a":
        w, h = struct.unpack("<HH", data[26:30])
        return w & 0x3FFF, h & 0x3FFF
    if chunk == b"VP8L" and data[20] == 0x2F:
        bits = int.from_bytes(data[21:25], "little")
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    return None


def _detect_mime_and_dims(path: Path, data: bytes) -> tuple[str, int | None, int | None]:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        dims = tuple(int(v) for v in struct.unpack(">II", data[16:24])) if (len(data) >= 24 and data[12:16] == b"IHDR") else None
        return "image/png", (dims[0] if dims else None), (dims[1] if dims else None)
    if data.startswith(b"\xff\xd8\xff"):
        dims = _jpeg_dims(data)
        return "image/jpeg", (dims[0] if dims else None), (dims[1] if dims else None)
    if data.startswith((b"GIF87a", b"GIF89a")):
        dims = tuple(int(v) for v in struct.unpack("<HH", data[6:10])) if len(data) >= 10 else None
        return "image/gif", (dims[0] if dims else None), (dims[1] if dims else None)
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        dims = _webp_dims(data)
        return "image/webp", (dims[0] if dims else None), (dims[1] if dims else None)
    if data.startswith(b"%PDF-"):
        return "application/pdf", None, None
    raise ValueError(f"unsupported or corrupt media file {path.name!r} (magic bytes must match PNG, JPEG, GIF, WebP, or PDF)")


def inspect_media_file(path: Path, *, max_bytes: int = MAX_ATTACHMENT_BYTES) -> Attachment:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"file not found: {path}")
    size = resolved.stat().st_size
    if size <= 0:
        raise ValueError(f"file is empty: {path}")
    if size > max_bytes:
        raise ValueError(f"file {path.name!r} is {size:,} bytes, exceeding the {max_bytes // (1024 * 1024)} MiB attachment limit")
    with resolved.open("rb") as f:
        mime, w, h = _detect_mime_and_dims(resolved, f.read(min(size, 65536)))
    return Attachment(path=str(resolved), mime_type=mime, size_bytes=size, width=w, height=h)


def _format_size(n: int) -> str:
    return f"{n} B" if n < 1024 else (f"{n / 1024:.1f} KiB" if n < 1024 * 1024 else f"{n / (1024 * 1024):.2f} MiB")


def build_parser() -> cyclopts.App:
    app = cyclopts.App(name="view", help="Attach image or PDF files (PNG, JPEG, GIF, WebP, PDF) for multimodal inspection.", help_format="plaintext")

    @app.default
    def _run(*paths: str, as_json: Annotated[bool, Parameter(name="--json", negative="")] = False) -> int:
        if not paths:
            print("view: provide at least one image/PDF file path", file=sys.stderr)
            raise SystemExit(2)
        try:
            attachments = [inspect_media_file(Path(p)) for p in paths]
        except (FileNotFoundError, ValueError, OSError) as exc:
            print(f"view: {exc}", file=sys.stderr)
            return 1
        att_file = os.environ.get("BTR_ATTACHMENTS_FILE")
        if att_file:
            target = Path(att_file)
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("a", encoding="utf-8") as f:
                    for att in attachments:
                        f.write(json.dumps(att.to_dict(), separators=(",", ":"), ensure_ascii=False) + "\n")
            except OSError as exc:
                print(f"view: failed to queue attachment(s): {exc}", file=sys.stderr)
                return 1
        mm_flag, prov_name = os.environ.get("BTR_PROVIDER_MULTIMODAL", ""), os.environ.get("BTR_PROVIDER_NAME", "")
        if as_json:
            print(json.dumps({"attachments": [a.to_dict() for a in attachments], "queued": bool(att_file), "provider_multimodal": mm_flag != "0"}, separators=(",", ":"), ensure_ascii=False))
            return 0
        for att in attachments:
            dims = f", {att.width}x{att.height}" if att.width is not None and att.height is not None else ""
            print(f"{'Attached' if att_file else 'Inspected'} {att.path} ({att.mime_type}{dims}, {_format_size(att.size_bytes)})")
        if mm_flag == "0":
            print(f"Note: active provider{f' ({prov_name})' if prov_name else ''} is text-only; image bytes require a multimodal provider such as `--provider gemini`.")
        return 0

    return app


def main(argv: list[str] | None = None) -> int:
    return run_cli_app(build_parser(), list(sys.argv[1:] if argv is None else argv), prog="view")


if __name__ == "__main__":
    raise SystemExit(main())
