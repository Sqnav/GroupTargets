"""Exact, audited relocation identities for existing G1/G2/OOF artifacts.

Actual old/new source SHA values are recorded separately in configs/path_migration.json.
Only the exact reviewed relocated bytes receive the historical logical identity.
Any later algorithm edit produces a different identity and invalidates reuse.
Data, weights, predictions and their SHA values are never remapped or rewritten.
"""
from source_identity import source_identity
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _mapping():
    value=json.loads((ROOT/'configs/path_migration.json').read_text())
    if value['schema']!='world_model_source_relocation_v1' or value['compatibility_sha256']!=_sha(__file__):
        raise ValueError('World-model source relocation contract changed; audit compatibility before reuse')
    return value['sources']


def source_name(path):
    path=Path(path).resolve()
    try:key=str(path.relative_to(ROOT))
    except ValueError:return str(path)
    row=_mapping().get(key)
    return row['old_path'] if row else str(path)


def source_sha(path):
    path=Path(path).resolve();actual=_sha(path)
    try:key=str(path.relative_to(ROOT))
    except ValueError:return actual
    row=_mapping().get(key)
    fallback = row['old_sha256'] if row and actual==row['new_sha256'] else actual
    return source_identity(path, fallback, actual_sha256=actual)


def source_key(path):
    """Stable module key for byte-verified historical source identities."""
    path=Path(path).resolve()
    row=_mapping().get(str(path.relative_to(ROOT)))
    if row:
        return str(Path(row['old_path']).relative_to(ROOT.parent/'multimodal_fusion/world_model'))
    return str(path.relative_to(ROOT))


def core_files(recursive=False):
    # Scan actual sources so additions/deletions invalidate prior completions.
    src=ROOT/'src'
    paths=list(src.rglob('*.py') if recursive else src.glob('*.py'))
    paths.append(ROOT/'scripts/run_state.py')
    if recursive:
        paths.extend(p for p in (ROOT/'scripts').glob('*.py')
                     if p.name not in ('__init__.py','workflow.py','source_compatibility.py','run_state.py'))
    return sorted(paths)
