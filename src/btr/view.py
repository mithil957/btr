"""Built-in `view` CLI for attaching images and PDFs to the active `btr` turn (zero external deps)."""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path

from .types import Attachment

__all__ = [
    "MAX_ATTACHMENT_BYTES",
    "build_parser",
    "inspect_media_file",
    "main",
]

MAX_ATTACHMENT_BYTES = 20 * 1024 * 1024  # 20 MiB inlineData cap

_EXT_TO_MIME: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".pdf": "application/pdf",
}


def _png_dimensions(data: bytes) -> tuple[int, int] | None:
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        return None
    w, h = struct.unpack(">II", data[16:24])
    return int(w), int(h)


def _gif_dimensions(data: bytes) -> tuple[int, int] | None:
    if len(data) < 10 or data[:6] not in (b"GIF87a", b"GIF89a"):
        return None
    w, h = struct.unpack("<HH", data[6:10])
    return int(w), int(h)


def _jpeg_dimensions(data: bytes) -> tuple[int, int] | None:
    if len(data) < 4 or not data.startswith(b"\xff\xd8"):
        return None
    i = 2
    n = len(data)
    sof_markers = {
        0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
        0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
    }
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
        if marker in sof_markers and seg_len >= 7:
            h, w = struct.unpack(">HH", data[i + 3 : i + 7])
            return int(w), int(h)
        i += seg_len
    return None


def _webp_dimensions(data: bytes) -> tuple[int, int] | None:
    if len(data) < 30 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        return None
    chunk = data[12:16]
    if chunk == b"VP8X" and len(data) >= 30:
        w = 1 + int.from_bytes(data[24:27], "little")
        h = 1 + int.from_bytes(data[27:30], "little")
        return w, h
    if chunk == b"VP8 " and len(data) >= 30 and data[23:26] == b"\x9d\x01\x2a":
        w, h = struct.unpack("<HH", data[26:30])
        return w & 0x3FFF, h & 0x3FFF
    if chunk == b"VP8L" and len(data) >= 25 and data[20] == 0x2F:
        bits = int.from_bytes(data[21:25], "little")
        w = (bits & 0x3FFF) + 1
        h = ((bits >> 14) & 0x3FFF) + 1
        return w, h
    return None


def _detect_mime_and_dims(path: Path, data: bytes) -> tuple[str, int | None, int | None]:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        dims = _png_dimensions(data)
        return "image/png", (dims[0] if dims else None), (dims[1] if dims else None)
    if data.startswith(b"\xff\xd8\xff"):
        dims = _jpeg_dimensions(data)
        return "image/jpeg", (dims[0] if dims else None), (dims[1] if dims else None)
    if data.startswith((b"GIF87a", b"GIF89a")):
        dims = _gif_dimensions(data)
        return "image/gif", (dims[0] if dims else None), (dims[1] if dims else None)
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        dims = _webp_dimensions(data)
        return "image/webp", (dims[0] if dims else None), (dims[1] if dims else None)
    if data.startswith(b"%PDF-"):
        return "application/pdf", None, None

    ext_mime = _EXT_TO_MIME.get(path.suffix.lower())
    if ext_mime:
        return ext_mime, None, None
    raise ValueError(
        f"unsupported media format for {path.name!r} (supported: PNG, JPEG, GIF, WebP, PDF)"
    )


def inspect_media_file(path: Path, *, max_bytes: int = MAX_ATTACHMENT_BYTES) -> Attachment:
    """Validate an image or PDF file and extract its MIME type, byte size, and pixel dimensions."""
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"file not found: {path}")
    size = resolved.stat().st_size
    if size <= 0:
        raise ValueError(f"file is empty: {path}")
    if size > max_bytes:
        raise ValueError(
            f"file {path.name!r} is {size:,} bytes, exceeding the {max_bytes // (1024 * 1024)} MiB attachment limit"
        )
    # Read header (or full image up to 64 KiB for JPEG SOF markers) without buffering huge PDFs unnecessarily.
    with resolved.open("rb") as f:
        head = f.read(min(size, 65536))
    mime, w, h = _detect_mime_and_dims(resolved, head)
    return Attachment(
        path=str(resolved),
        mime_type=mime,
        size_bytes=size,
        width=w,
        height=h,
    )


def _format_size(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KiB"
    return f"{n / (1024 * 1024):.2f} MiB"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="view",
        description="Attach image or PDF files (PNG, JPEG, GIF, WebP, PDF) for multimodal inspection on the next turn.",
    )
    p.add_argument("paths", nargs="+", help="One or more image/PDF file paths to inspect")
    p.add_argument("--json", action="store_true", help="Emit compact JSON metadata")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    attachments: list[Attachment] = []
    try:
        for raw_path in args.paths:
            attachments.append(inspect_media_file(Path(raw_path)))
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

    multimodal_flag = os.environ.get("BTR_PROVIDER_MULTIMODAL", "")
    provider_name = os.environ.get("BTR_PROVIDER_NAME", "")

    if args.json:
        payload = {
            "attachments": [a.to_dict() for a in attachments],
            "queued": bool(att_file),
            "provider_multimodal": multimodal_flag != "0",
        }
        print(json.dumps(payload, separators=(",", ":"), ensure_ascii=False))
        return 0

    for att in attachments:
        dims = f", {att.width}x{att.height}" if att.width is not None and att.height is not None else ""
        verb = "Attached" if att_file else "Inspected"
        print(f"{verb} {att.path} ({att.mime_type}{dims}, {_format_size(att.size_bytes)})")

    if multimodal_flag == "0":
        prov_lbl = f" ({provider_name})" if provider_name else ""
        print(
            f"Note: active provider{prov_lbl} is text-only; image bytes require a multimodal provider such as `--provider gemini`."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
