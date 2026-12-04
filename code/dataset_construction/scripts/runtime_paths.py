"""Optional per-worker isolation; default paths preserve the serial interface."""
import json,os,re
from pathlib import Path
SOURCE_ROOT=Path(__file__).resolve().parents[1]
from runtime_layout import canonical as _layout_path, equivalent as _layout_equal, under as _layout_under, python_executable as _layout_python
from runtime_layout import directory


def _real(path):
    path=_layout_path(path)
    if any(p.is_symlink() for p in (path,*path.parents)):raise ValueError('Runtime paths cannot contain symbolic links')
    return path.resolve()

def _dataset_root():
    value=os.environ.get('CGT_DATASET_ROOT')
    if value is None:return SOURCE_ROOT
    if not value or not Path(value).is_absolute():raise ValueError('CGT_DATASET_ROOT must be an absolute initialized dataset root')
    root=_real(value);marker=_real(root/'planning_workspace.json')
    if (root==SOURCE_ROOT or SOURCE_ROOT.is_relative_to(root) or
            (root.is_relative_to(SOURCE_ROOT) and not _layout_under(root, directory(SOURCE_ROOT,'batches')))):
        raise ValueError('CGT_DATASET_ROOT must select an independent batch root')
    contract=json.loads(marker.read_text())
    if (not isinstance(contract,dict) or type(contract.get('version')) is not int or contract['version']!=1 or
            contract.get('mode') not in ('isolated_plan_only','isolated_render_qualified_planning') or contract.get('status')!='ready' or
            not _layout_equal(contract.get('source_root'), SOURCE_ROOT) or not _layout_equal(contract.get('output_root'), root)):
        raise ValueError('Runtime dataset root differs from its frozen planning workspace')
    if (contract.get('mode')=='isolated_render_qualified_planning'
            and os.environ.get('CGT_RENDER_QUALIFIED_PLANNING')=='1'):
        # This marker is an explicit new-mode authorization for candidate RGB
        # rendering. It never masquerades as completed isolated production.
        for name in ('configs','logs','runtime','data','reports','plans'):_real(root/name)
        return root
    production=json.loads(_real(root/'production_workspace.json').read_text())
    if (not isinstance(production,dict) or production.get('mode')!='isolated_production' or
            production.get('status')!='ready' or not _layout_equal(production.get('source_root'), SOURCE_ROOT) or
            not _layout_equal(production.get('output_root'), root)):
        raise ValueError('Runtime dataset root lacks its matching ready production workspace')
    for name in ('configs','logs','runtime','data','reports','plans'):_real(root/name)
    return root

ROOT=_dataset_root()

def scoped_root(root=None):
    result=ROOT if root is None else _real(root)
    if ROOT!=SOURCE_ROOT and result!=ROOT:raise ValueError('Runtime output root differs from CGT_DATASET_ROOT')
    return result

def require_batch_path(path,subdir):
    result=_real(path)
    if ROOT!=SOURCE_ROOT and not result.is_relative_to(_real(ROOT/subdir)):
        raise ValueError('Isolated capture path escaped its batch '+subdir)
    return result
def worker_id():
    value=os.environ.get('CGT_WORKER_ID','')
    if value and not re.fullmatch(r'gpu[0-9]+',value):raise ValueError('Invalid CGT_WORKER_ID')
    return value

def log_dir(root=None):
    root=scoped_root(root)
    return _real(directory(root,'logs')/worker_id()) if worker_id() else _real(directory(root,'logs'))

def settings_path(root=None):
    root=scoped_root(root)
    return _real(root/'configs/workers'/worker_id()/'airsim_settings.json') if worker_id() else _real(root/'configs/airsim_settings.json')

def user_dir(root=None):
    root=scoped_root(root)
    return _real(directory(root,'runtime/workers')/worker_id()) if worker_id() else _real(directory(root,'runtime/unreal_user'))
