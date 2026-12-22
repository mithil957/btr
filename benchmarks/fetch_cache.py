"""Repeatable cache helper for external Harbor benchmarks (`benchmarks/.cache/`).

Populates/verifies gitignored Linux binaries and the latest local `btr` wheel so Harbor containers
install `btr` + Linux `agy` + isolated Python 3.13 in under a second without re-downloading ~300 MB per task:
  - `benchmarks/.cache/agy/{linux_arm64,linux_amd64[,linux_arm64_musl,linux_amd64_musl]}/agy`
  - `benchmarks/.cache/uv/{linux_arm64,linux_amd64}/uv`
  - `benchmarks/.cache/wheels/btr-*.whl`

Usage:
    uv run python -m benchmarks.fetch_cache --wheel-only
    uv run python -m benchmarks.fetch_cache --check
    uv run python -m benchmarks.fetch_cache [--force] [--musl]
"""
from __future__ import annotations

import argparse
import shutil
import stat
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = REPO_ROOT / "benchmarks" / ".cache"
AGY_CACHE_DIR = CACHE_DIR / "agy"
UV_CACHE_DIR = CACHE_DIR / "uv"
WHEELS_CACHE_DIR = CACHE_DIR / "wheels"

_AGY_INSTALL_SCRIPT_URL = "https://antigravity.google/cli/install.sh"
_UV_RELEASE_URLS: dict[str, str] = {
    "linux_amd64": "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-musl.tar.gz",
    "linux_arm64": "https://github.com/astral-sh/uv/releases/latest/download/uv-aarch64-unknown-linux-musl.tar.gz",
}


def cache_status(cache_dir: Path = CACHE_DIR) -> dict[str, Any]:
    """Inspect which cached Linux `agy`, static `uv`, and `btr` wheel artifacts are present."""
    agy_dir = cache_dir / "agy"
    uv_dir = cache_dir / "uv"
    whl_dir = cache_dir / "wheels"

    agy_present = sorted(
        p.name for p in agy_dir.iterdir() if p.is_dir() and (p / "agy").is_file()
    ) if agy_dir.is_dir() else []
    uv_present = sorted(
        p.name for p in uv_dir.iterdir() if p.is_dir() and (p / "uv").is_file()
    ) if uv_dir.is_dir() else []
    wheels = sorted(p.name for p in whl_dir.glob("btr-*.whl")) if whl_dir.is_dir() else []
    return {
        "cache_dir": str(cache_dir),
        "agy_platforms": agy_present,
        "uv_platforms": uv_present,
        "wheels": wheels,
    }


def rebuild_btr_wheel(
    *,
    repo_root: Path = REPO_ROOT,
    wheels_dir: Path = WHEELS_CACHE_DIR,
) -> Path:
    """Build a fresh non-editable `btr` wheel into `benchmarks/.cache/wheels/`, pruning older wheels."""
    wheels_dir.mkdir(parents=True, exist_ok=True)
    for old in wheels_dir.glob("btr-*.whl"):
        old.unlink(missing_ok=True)
    uv_bin = shutil.which("uv") or "uv"
    subprocess.run(
        [uv_bin, "build", "--wheel", "--out-dir", str(wheels_dir)],
        cwd=str(repo_root),
        check=True,
    )
    built = sorted(wheels_dir.glob("btr-*.whl"))
    if not built:
        raise FileNotFoundError(f"uv build did not produce a btr-*.whl under {wheels_dir}")
    return built[-1]


def _download_uv_binary(plat: str, dest: Path) -> Path:
    url = _UV_RELEASE_URLS[plat]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="btr_uv_dl_") as tmp:
        archive = Path(tmp) / "uv.tar.gz"
        urllib.request.urlretrieve(url, archive)
        with tarfile.open(archive, "r:gz") as tf:
            uv_member = next((m for m in tf.getmembers() if m.isfile() and Path(m.name).name == "uv"), None)
            if uv_member is None:
                raise RuntimeError(f"uv binary not found in archive from {url}")
            extracted = tf.extractfile(uv_member)
            if extracted is None:
                raise RuntimeError(f"could not extract uv binary from {url}")
            dest.write_bytes(extracted.read())
    dest.chmod(dest.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return dest


def _download_agy_binary(plat: str, dest: Path) -> Path:
    """Download Linux `agy` binary for *plat* (`linux_amd64`, `linux_arm64`, or `*_musl`) via official installer metadata."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(_AGY_INSTALL_SCRIPT_URL, timeout=30) as resp:
        script_text = resp.read().decode("utf-8", errors="replace")

    import re

    base_match = re.search(r'(?:BASE_URL|DOWNLOAD_BASE|URL_BASE)="([^"]+)"', script_text)
    ver_match = re.search(r'(?:VERSION|AGY_VERSION)="([^"]+)"', script_text)
    if not base_match:
        raise RuntimeError(
            f"Could not parse download URL from {_AGY_INSTALL_SCRIPT_URL}; "
            f"please download Linux agy manually to {dest}"
        )
    base_url = base_match.group(1).rstrip("/")
    ver = ver_match.group(1) if ver_match else "latest"
    candidate_urls = [
        f"{base_url}/{ver}/agy_{plat}.tar.gz",
        f"{base_url}/agy_{plat}.tar.gz",
        f"{base_url}/{ver}/agy-{plat}.tar.gz",
    ]
    last_err: Exception | None = None
    with tempfile.TemporaryDirectory(prefix="btr_agy_dl_") as tmp:
        for url in candidate_urls:
            try:
                archive = Path(tmp) / "agy.tar.gz"
                urllib.request.urlretrieve(url, archive)
                with tarfile.open(archive, "r:gz") as tf:
                    member = next((m for m in tf.getmembers() if m.isfile() and Path(m.name).name == "agy"), None)
                    if member is None:
                        continue
                    extracted = tf.extractfile(member)
                    if extracted is None:
                        continue
                    dest.write_bytes(extracted.read())
                dest.chmod(dest.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
                return dest
            except Exception as exc:
                last_err = exc
    raise RuntimeError(f"Failed to download agy for {plat}: {last_err}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m benchmarks.fetch_cache",
        description="Build/verify cached btr wheel and Linux agy/uv binaries under benchmarks/.cache/.",
    )
    p.add_argument("--check", action="store_true", help="Print cache status without downloading or building")
    p.add_argument("--wheel-only", action="store_true", help="Only rebuild benchmarks/.cache/wheels/btr-*.whl")
    p.add_argument("--force", action="store_true", help="Re-download binaries even if already cached")
    p.add_argument("--musl", action="store_true", help="Also fetch musl Linux agy variants for Alpine containers")
    args = p.parse_args(argv)

    if args.check:
        status = cache_status()
        print(f"Cache dir:      {status['cache_dir']}")
        print(f"Linux agy:      {', '.join(status['agy_platforms']) or '(none)'}")
        print(f"Linux uv:       {', '.join(status['uv_platforms']) or '(none)'}")
        print(f"btr wheels:     {', '.join(status['wheels']) or '(none)'}")
        return 0

    whl = rebuild_btr_wheel()
    print(f"Built wheel: {whl}")
    if args.wheel_only:
        return 0

    uv_plats = ["linux_arm64", "linux_amd64"]
    for plat in uv_plats:
        target = UV_CACHE_DIR / plat / "uv"
        if target.is_file() and not args.force:
            print(f"Cached uv ok:  {target}")
            continue
        print(f"Downloading uv ({plat}) -> {target}")
        _download_uv_binary(plat, target)

    agy_plats = ["linux_arm64", "linux_amd64"]
    if args.musl:
        agy_plats.extend(["linux_arm64_musl", "linux_amd64_musl"])
    for plat in agy_plats:
        target = AGY_CACHE_DIR / plat / "agy"
        if target.is_file() and not args.force:
            print(f"Cached agy ok: {target}")
            continue
        print(f"Downloading agy ({plat}) -> {target}")
        _download_agy_binary(plat, target)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
