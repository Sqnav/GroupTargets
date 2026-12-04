"""Local, verified color atlases for the project's private City10 runtime."""
from runtime_paths import log_dir
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_appearance(verify_runtime=False):
    path = ROOT/'configs/uav_appearance.json'
    if not path.exists():
        return {'enabled': False}
    profile = json.loads(path.read_text())
    if not profile.get('enabled'):
        if profile.get('mode')!='original_black':return {'enabled': False}
        scene=Path(profile['scene_script']).resolve(strict=True)
        if not scene.is_relative_to(ROOT):raise ValueError('Original black assets must use the project-owned scene')
        if verify_runtime:
            record=json.loads((log_dir()/'owned_sim.json').read_text())
            if record.get('appearance_profile')!='original_black' or str(scene) not in record['command']:
                raise RuntimeError('Restart City10 to load original black assets')
            log=Path(record['ue_log']).read_text(errors='replace')
            if any('UAVAppearance_P.pak' in line and line.rstrip().endswith(' mounted') for line in log.splitlines()):
                raise RuntimeError('Appearance patch is mounted; original black assets required')
        return profile
    for file, digest in [(profile['patch_pak'],profile['patch_pak_sha256']),
                         *[(a['texture'],a['sha256']) for a in profile['assets'].values()]]:
        local = Path(file).resolve(strict=True)
        if not local.is_relative_to(ROOT):
            raise ValueError('Appearance resources must be inside dataset_construction')
        if hashlib.sha256(local.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Appearance resource changed: {local}')
    scene = Path(profile['scene_script']).resolve(strict=True)
    if not scene.is_relative_to(ROOT):
        raise ValueError('Use the project-owned private scene')
    if verify_runtime:
        record = json.loads((log_dir()/'owned_sim.json').read_text())
        if record.get('appearance_profile') != profile['profile'] or str(scene) not in record['command']:
            raise RuntimeError('Restart City10 with launch_city10.py to load the configured color patch')
        log = Path(record['ue_log']).read_text(errors='replace')
        if not any(Path(profile['patch_pak']).name in line and
                   ('Mounted Pak file' in line or line.rstrip().endswith(' mounted'))
                   for line in log.splitlines()):
            raise RuntimeError('City10 log does not confirm mounting the UAV color patch')
    return profile


def apply_appearance(client, actor, asset, profile):
    if not profile.get('enabled'):
        return
    if asset not in profile['assets']:
        raise ValueError(f'No validated color palette for {asset}')
    if not client.simIsPause():
        raise RuntimeError('Pause the scene before applying an asset palette')
    if not client.simSetObjectMaterialFromTexture(actor,profile['assets'][asset]['texture'],0):
        raise RuntimeError(f'Failed to apply {asset} palette to {actor}')
