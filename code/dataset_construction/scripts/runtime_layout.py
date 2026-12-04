"""Explicit source, published-data and output locations; no filesystem aliases.

Historical path translation is only for reading immutable source records.
Current callers use directory() to construct the real location directly.
"""
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[3]
SOURCE = WORKSPACE / "code/dataset_construction"
RESULTS = WORKSPACE / "results/joint_processing/dataset_construction"
DIRECTORIES = {
    "data": WORKSPACE / "data",
    "plans": WORKSPACE / "data/plans",
    **{name: RESULTS / name for name in (
        "batches", "logs", "reports", "runtime", "previews",
        "formation_visualizations", "camera_center_branch_20261126", ".regeneration.lock")},
}
LEGACY_LOCATIONS = {SOURCE / name: target for name, target in DIRECTORIES.items()}


def canonical(path):
    path = Path(path).absolute()
    previous_results=WORKSPACE/'results/dataset_construction'
    if path.is_relative_to(previous_results):path=RESULTS/path.relative_to(previous_results)
    # Historical paths occur in immutable plans and source receipts.
    for old_root in (WORKSPACE, WORKSPACE.parent / "WM"):
        for name in ("dataset_construction", "echo_processing", "uav_detection", "radar_vision_localization", "wam"):
            old = old_root / name
            if path.is_relative_to(old):
                path = WORKSPACE / "code" / name / path.relative_to(old)
                break
    for alias, target in LEGACY_LOCATIONS.items():
        if path.is_relative_to(alias):
            path = target / path.relative_to(alias)
            break
    return path


def directory(root, relative):
    """Real default directory, or the same subdirectory of an isolated batch."""
    root = canonical(root)
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts or not relative.parts:
        raise ValueError('Expected a relative project location')
    if root == SOURCE and relative.parts[0] in DIRECTORIES:
        return DIRECTORIES[relative.parts[0]].joinpath(*relative.parts[1:])
    return root / relative


def equivalent(first, second):
    return canonical(first) == canonical(second)


def under(path, parent):
    return canonical(path).is_relative_to(canonical(parent))


def python_executable():
    return str(WORKSPACE / ".venv/bin/python")
