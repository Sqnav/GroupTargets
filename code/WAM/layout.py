"""WAM locations and exact compatibility for the audited directory move.

Science fingerprints retain the old logical source paths only while every
runtime source matches the migration manifest. Actual execution sources and
the manifest itself are recorded separately. A new or changed file restores
the complete actual source fingerprint instead of hiding the change.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path


PACKAGE = Path(__file__).resolve().parent
PROJECT = PACKAGE.parents[1]
CONFIGS = PACKAGE / 'configs'
DOCS = PACKAGE / 'docs'
SCRIPTS = PACKAGE / 'scripts'
SRC = PACKAGE / 'src'
RESULTS = PROJECT / 'results/joint_processing/WAM'
DATA = PROJECT / 'data'
SPLITS = PROJECT / 'code/uav_vision/configs/dataset_split.json'
DEFAULT_OUTPUT = RESULTS / 'gt_native'

MIGRATION_SCHEMA = 'wam_exact_source_move_v1'
LEGACY_SOURCES = {
    '__init__.py': 'eb15fbe934f2047fd089674dca8b4afe0591f419c07274a0e6630333bbf0f782',
    '__main__.py': '8892f459aa49d277c0373b53421f0afa0b9dc80811476ff030df7a997444e015',
    'controller.py': 'fdc84438652a29b3f9e6e31465013619013e7ee96526ef1ccd482144a8ebc3c2',
    'data.py': '3334f31f9c773d36925f1b5dfb4f592257c4230f837b5f83750f593758c2726f',
    'geometry.py': 'c35709bdb5a7160841ed2d90e91d7f44051fbaef7c93c065eabd0333ced12a78',
    'model.py': '23c785deaa32b34efb41a0bdabd759c7aee6a4c52dfc1d8406d39dfd7a1de76e',
    'planner.py': '87ed6371a5d14686191cf5470774284f948e797ad64e6b62044d232b79543ba0',
    'wan.py': '339bf808c1f381c3ff88ba9c7edf7dc9ed4237e319123f3001e3994333123d67',
    'workflow.py': '5eb31d6ca782d482afa5569f4841c45814624a94fb4b13f588f661a3b72dd9c9',
}
SOURCE_MOVES = {
    name: ('scripts/workflow.py' if name == 'workflow.py' else
           name if name.startswith('__') else 'src/' + name)
    for name in LEGACY_SOURCES
}
LEGACY_WORKFLOW_50_SHA = '2862002fa73518370f6eb49d6725af6f59272ad0234ed8907dce930ea9cd0e4f'
EXPECTED_RUNTIME = frozenset(SOURCE_MOVES.values()) | {
    'layout.py', 'scripts/__init__.py', 'src/__init__.py',
}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _runtime_sources(package):
    package = Path(package).resolve()
    paths = set(package.glob('*.py'))
    for name in ('scripts', 'src'):
        paths.update((package / name).rglob('*.py'))
    return {str(path.resolve()): _sha(path) for path in sorted(paths) if path.is_file()}


def _manifest_path(package):
    return Path(package).resolve() / 'configs/source_migration.json'


def _audited_manifest(package, actual=None):
    package = Path(package).resolve()
    actual = _runtime_sources(package) if actual is None else actual
    relative = {Path(path).relative_to(package).as_posix(): value for path, value in actual.items()}
    if set(relative) != EXPECTED_RUNTIME:
        return None
    try:
        manifest = json.loads(_manifest_path(package).read_text())
    except (OSError, ValueError, TypeError):
        return None
    expected_files = {name: dict(previous_sha256=value, current_path=SOURCE_MOVES[name])
                      for name, value in LEGACY_SOURCES.items()}
    if not isinstance(manifest, dict) or manifest.get('schema') != MIGRATION_SCHEMA:
        return None
    if manifest.get('files') != expected_files:
        return None
    if manifest.get('current_sources_sha256') != relative:
        return None
    if manifest.get('equivalent_previous_sha256') != {'workflow.py': [LEGACY_WORKFLOW_50_SHA]}:
        return None
    return manifest


def source_bindings(package=PACKAGE):
    """Logical science sources for the exact move, otherwise all actual code.

    ``package`` exists for isolated tests and package relocation; production
    callers normally use the module-level default.
    """
    package = Path(package).resolve()
    actual = _runtime_sources(package)
    if _audited_manifest(package, actual) is None:
        return actual
    return {str(package / name): value for name, value in LEGACY_SOURCES.items()}


def execution_sources(package=PACKAGE):
    """Actual runtime paths/SHA and migration-manifest SHA for audit records."""
    result = _runtime_sources(package)
    manifest = _manifest_path(package)
    if manifest.is_file():
        result[str(manifest)] = _sha(manifest)
    return result


def bindings_match(previous, current, package=PACKAGE):
    """Allow only exact binding equality or the proven epoch-default revision.

    Data sources, scope, model configuration and all other fields must remain
    equal. The sole extra legacy SHA is the exact workflow before the approved
    default changed from 50 to 5 epochs. Unknown historical source changes are
    never normalized.
    """
    if not isinstance(previous, dict) or not isinstance(current, dict):
        return False
    if previous == current:
        return True
    package = Path(package).resolve()
    if _audited_manifest(package) is None:
        return False
    before = previous.get('sources_sha256')
    after = current.get('sources_sha256')
    if not isinstance(before, dict) or not isinstance(after, dict):
        return False
    canonical = {str(package / name): value for name, value in LEGACY_SOURCES.items()}
    code_keys = {key for key in after if Path(key).is_relative_to(package)}
    if code_keys != set(canonical) or any(after[key] != value for key, value in canonical.items()):
        return False
    workflow = str(package / 'workflow.py')
    if before.get(workflow) != LEGACY_WORKFLOW_50_SHA:
        return False
    normalized = deepcopy(previous)
    normalized['sources_sha256'][workflow] = LEGACY_SOURCES['workflow.py']
    return normalized == current
