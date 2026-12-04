"""Archive owned failed captures while retaining their original planned PNG.

Callers must first establish that the failed output belongs to their run and is
eligible for archival. This helper preserves all original files in an exclusive
archive and restores only a fully validated PNG to the original episode path.
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile

from plan_preview_paths import (PREVIEW_NAME, check_real_path, is_preview_only_output,
                                png_digest)


def archive_capture_output(source: Path, archive_parent: Path, *, prefix: str | None = None) -> dict:
    source, archive_parent = Path(source), Path(archive_parent)
    check_real_path(source)
    check_real_path(archive_parent)
    if not source.is_dir():
        raise ValueError(f'Capture output must be a real directory: {source}')
    if is_preview_only_output(source):
        return dict(status='preview_only', source=str(source), archive=None,
                    preview_restored=False, preview_sha256=png_digest(source / PREVIEW_NAME))
    metadata_path = source / 'metadata.json'
    # An existing complete capture is never an archive candidate, even if a
    # caller accidentally retained an old capture-owned marker.
    if not metadata_path.is_symlink():
        try:
            metadata = json.loads(metadata_path.read_text())
        except (OSError, ValueError):
            metadata = {}
        if isinstance(metadata, dict) and metadata.get('status') == 'complete':
            raise FileExistsError(f'Refusing to archive a complete capture: {source}')
    preview_bytes = preview_sha256 = preview_stat = None
    preview = source / PREVIEW_NAME
    try:
        preview_sha256 = png_digest(preview)
        preview_bytes = preview.read_bytes()
        preview_stat = preview.stat()
        if hashlib.sha256(preview_bytes).hexdigest() != preview_sha256:
            raise RuntimeError(f'Planned PNG changed during validation: {preview}')
    except (OSError, ValueError):
        # Corrupt/unknown/symlink images are preserved inside the archive, but
        # cannot turn the original path into an eligible preview-only output.
        preview_bytes = preview_sha256 = preview_stat = None
    check_real_path(archive_parent)
    archive_parent.mkdir(parents=True, exist_ok=True)
    destination = Path(tempfile.mkdtemp(prefix=prefix or source.name + '_', dir=archive_parent))
    try:
        source.rename(destination)
    except BaseException:
        destination.rmdir()
        raise
    if preview_bytes is not None:
        if png_digest(destination / PREVIEW_NAME) != preview_sha256:
            raise RuntimeError(f'Archived planned PNG changed; original evidence retained: {destination}')
        check_real_path(source)
        # Neither a concurrently created episode nor a different PNG is ever
        # overwritten. The complete original output remains in the archive if
        # this exclusive restoration fails.
        source.mkdir(exist_ok=False)
        with (source / PREVIEW_NAME).open('xb') as handle:
            handle.write(preview_bytes)
        os.utime(source / PREVIEW_NAME, ns=(preview_stat.st_atime_ns, preview_stat.st_mtime_ns))
        if png_digest(source / PREVIEW_NAME) != preview_sha256:
            raise RuntimeError(f'Planned PNG restoration failed; original retained: {destination}')
    return dict(status='archived', source=str(source), archive=str(destination),
                preview_restored=preview_bytes is not None, preview_sha256=preview_sha256)
