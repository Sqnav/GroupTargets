"""Store planned PNGs in episode folders before or after image capture."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
from runtime_layout import canonical as _layout_path
from runtime_layout import directory
import re
import zlib

PREVIEW_NAME = "trajectory_plan.png"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def check_episode(episode: str) -> None:
    if re.fullmatch(r"episode_[0-9]{6,}", episode) is None:
        raise ValueError("Expected an episode_NNNNNN name")


def check_real_path(path: Path) -> None:
    path = _layout_path(path)
    if any(item.is_symlink() for item in (path, *path.parents)):
        raise ValueError(f"Preview paths must not contain symbolic links: {path}")


def png_digest(path: Path) -> str:
    check_real_path(path)
    if not path.is_file():raise ValueError(f"Preview must be a regular file: {path}")
    raw = path.read_bytes()
    if not raw.startswith(PNG_SIGNATURE):raise ValueError(f"Preview is not a PNG: {path}")
    # Verify PNG chunk checksums and then actually decode its pixels. A magic
    # signature alone is insufficient to authorize reuse of an output folder.
    from PIL import Image
    try:
        offset = len(PNG_SIGNATURE)
        while True:
            if offset + 12 > len(raw):raise ValueError("Missing or truncated PNG chunk")
            size = int.from_bytes(raw[offset:offset+4], "big")
            kind = raw[offset+4:offset+8]
            end = offset + 8 + size
            if end + 4 > len(raw):raise ValueError("Truncated PNG payload")
            expected = int.from_bytes(raw[end:end+4], "big")
            if zlib.crc32(raw[offset+4:end]) & 0xffffffff != expected:
                raise ValueError("PNG chunk checksum mismatch")
            if kind == b"IEND":
                if size:raise ValueError("Invalid PNG end chunk")
                break
            offset = end + 4
        with Image.open(io.BytesIO(raw)) as image:
            if image.format != "PNG":raise ValueError("Not PNG")
            image.verify()
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            if min(image.size) < 1:raise ValueError("Empty PNG")
    except Exception as exc:
        raise ValueError(f"Invalid planned PNG: {path}: {exc}") from exc
    return hashlib.sha256(raw).hexdigest()


def is_preview_only_output(folder: Path) -> bool:
    """Recognize exactly one real, fully decodable trajectory_plan.png."""
    try:
        folder = Path(folder)
        check_real_path(folder)
        if not folder.is_dir():return False
        entries = list(folder.iterdir())
        if len(entries) != 1 or entries[0].name != PREVIEW_NAME:return False
        png_digest(entries[0])
        return True
    except Exception:
        return False


def completed_capture(root: Path, episode: str, data_dir: Path | None = None) -> Path | None:
    """Use existing complete captures only; failed/absent outputs remain untouched."""
    check_episode(episode)
    folder = (data_dir if data_dir is not None else directory(root, "data")) / episode
    check_real_path(folder)
    if not folder.exists():return None
    if not folder.is_dir():raise ValueError(f"Capture output is not a directory: {folder}")
    metadata, records = folder / "metadata.json", folder / "frames.jsonl"
    check_real_path(metadata);check_real_path(records)
    if not metadata.is_file() or not records.is_file():return None
    try:document = json.loads(metadata.read_text())
    except (OSError, ValueError):return None
    return folder if isinstance(document, dict) and document.get("status") == "complete" else None


def preview_destination(root: Path, episode: str, *, data_dir: Path | None = None) -> Path:
    check_episode(episode)
    destination = (data_dir if data_dir is not None else directory(root, "data")) / episode / PREVIEW_NAME
    check_real_path(destination)
    return destination


def ensure_preview_directory(root: Path, episode: str) -> Path:
    """Create the plan's output directory without accepting unknown contents."""
    destination = preview_destination(root, episode)
    folder = destination.parent
    if folder.exists():
        if not folder.is_dir():raise FileExistsError(f"Not an episode directory: {folder}")
        if (any(folder.iterdir()) and not is_preview_only_output(folder)
                and completed_capture(root, episode) is None):
            raise FileExistsError(f"Refusing unrecognized or incomplete episode output: {folder}")
    else:
        folder.mkdir(parents=True, exist_ok=False)
    return destination


def commit_png(source: Path, destination: Path) -> dict:
    """Move using an exclusive hard link; never overwrite a different PNG."""
    digest = png_digest(source)
    check_real_path(destination)
    if source.absolute() == destination.absolute():
        return dict(status="already_present", sha256=digest, output=str(destination))
    # Publication never overwrites or implicitly creates a parent directory.
    if not destination.parent.is_dir():raise FileNotFoundError(destination.parent)
    try:
        os.link(source, destination, follow_symlinks=False)
        status = "moved"
    except FileExistsError:
        if png_digest(destination) != digest:
            raise FileExistsError(f"Different planned PNG already exists; both files preserved: {destination}")
        status = "deduplicated"
    if png_digest(destination) != digest:
        raise RuntimeError(f"Preview changed during publication; source retained: {source}")
    source.unlink()
    return dict(status=status, sha256=digest, output=str(destination))


def relocate_plan_preview(root: Path, episode: str, *, data_dir: Path | None = None,
                          plan_path: Path | None = None) -> dict:
    """Compatibility migration of old staged PNGs; new plots never use staging."""
    check_episode(episode)
    canonical = directory(root, "plans") / f"{episode}.json"
    if plan_path is not None and plan_path.absolute() != canonical.absolute():
        return dict(episode=episode, status="external_plan", output=None)
    if data_dir is not None and data_dir.absolute() != directory(root, "data").absolute():
        return dict(episode=episode, status="external_data", output=None)
    check_real_path(canonical)
    if not canonical.is_file():
        return dict(episode=episode, status="missing_plan", output=None)
    source = directory(root, "previews/trajectories") / f"{episode}_plan.png"
    check_real_path(source)
    destination = preview_destination(root, episode, data_dir=data_dir)
    if not source.exists():
        if destination.exists():
            return dict(episode=episode, status="already_present", sha256=png_digest(destination), output=str(destination))
        return dict(episode=episode, status="missing_preview", output=str(destination))
    # Validate old bytes before creating any plan-only output directory.
    png_digest(source)
    ensure_preview_directory(root, episode)
    return dict(episode=episode, source=str(source), **commit_png(source, destination))
