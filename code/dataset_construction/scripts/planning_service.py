#!/usr/bin/env python3
"""One serial planner per worker; retain only immutable geometry between requests."""
import argparse
from collections import OrderedDict
from contextlib import redirect_stderr, redirect_stdout
import gc
import hashlib
import json
import os
from pathlib import Path
import signal
import threading
import time
import traceback

SOURCE = Path(__file__).resolve().parents[1]
GROUND = Path('/data7/ysq/OurVLN/Plandataset/map')


class ResourceChanged(RuntimeError):
    """The process must stop instead of using stale loaded code or geometry."""


class PlannerResources:
    def __init__(self):
        self.identities = {}
        self.fields = OrderedDict()
        self.ground = None
        self.counts = dict(field_loads=0, field_hits=0, ground_loads=0, ground_hits=0)
        self.sources = tuple(sorted((SOURCE/'scripts').rglob('*.py')))
        for path in self.sources:
            self.watch(path)
        # Per-request station/echo config is read afresh by main(), never cached.
        for path in sorted((SOURCE/'configs').glob('*.json')):
            if path.name != 'echo_config.json':
                self.watch(path)
        for name in ('city_10_vertices_swapped.npy', 'city_10_face_indices.npy'):
            self.watch(GROUND/name)
        catalog = json.loads((SOURCE/'configs/visibility_mesh_sources.json').read_text())
        for asset in catalog['assets']:
            self.watch(asset['source_vertex_map'])
        self.source_sha256 = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in self.sources}
        self.check()

    @staticmethod
    def identity(path):
        try:
            st = path.stat()
            # Small source/config files are content checked as well: some
            # filesystems can coalesce timestamps of rapid same-size writes.
            digest = (hashlib.sha256(path.read_bytes()).hexdigest()
                      if path.suffix in ('.py', '.json') or path.name.endswith('_meta.npy') else None)
            return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, digest)
        except OSError as exc:
            raise ResourceChanged(f'Planning resource unavailable: {path}') from exc

    def watch(self, path):
        path = Path(path).absolute()
        identity = self.identity(path)
        if path in self.identities and self.identities[path] != identity:
            raise ResourceChanged(f'Planning resource changed: {path}')
        self.identities[path] = identity
        return path

    def check(self):
        if tuple(sorted((SOURCE/'scripts').rglob('*.py'))) != self.sources:
            raise ResourceChanged('Planning source inventory changed')
        for path in tuple(self.identities):
            self.watch(path)

    def distance_field(self, path):
        from pose_policy import DistanceField
        path = self.watch(path)
        self.watch(str(path).replace('.npy', '_meta.npy'))
        if path in self.fields:
            self.counts['field_hits'] += 1
            self.fields.move_to_end(path)
            return self.fields[path]
        field = DistanceField(path)
        for array in (field.grid, field.minimum, field.maximum):
            array.setflags(write=False)
        self.check()
        self.fields[path] = field
        self.counts['field_loads'] += 1
        if len(self.fields) > 2:
            self.fields.popitem(last=False)
        return field

    def ground_surface(self):
        if self.ground is not None:
            self.counts['ground_hits'] += 1
            return self.ground
        from station_ground import get_ground_surface
        ground = get_ground_surface()
        for array in (ground.triangles, ground.low, ground.high):
            array.setflags(write=False)
        for ids, tree, _ in ground.indices:
            ids.setflags(write=False)
            tree.data.setflags(write=False)
        self.check()
        self.ground = ground
        self.counts['ground_loads'] += 1
        return ground

    def statistics(self):
        from group_visibility import _mesh_cached
        return dict(self.counts, field_entries=len(self.fields),
                    mesh_cache=_mesh_cached.cache_info()._asdict())


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(path)


def serve(directory, owner_pid):
    directory = Path(directory)
    from plan_preview_paths import check_real_path
    check_real_path(directory)
    if owner_pid != os.getppid():
        raise ResourceChanged('Planning service owner is not its parent')
    stopped = threading.Event()

    def watch_parent():
        while not stopped.wait(.5):
            if os.getppid() != owner_pid:
                os.kill(os.getpid(), signal.SIGTERM)
                return

    threading.Thread(target=watch_parent, daemon=True).start()
    try:
        resources = PlannerResources()
        from group_planner import main
        save(directory/'resources.json', dict(pid=os.getpid(), source_sha256=resources.source_sha256,
             resource_stat_identities={str(p): v for p, v in resources.identities.items()}))
        last_id = None
        while True:
            request_path = directory/'request.json'
            if not request_path.exists():
                time.sleep(.05)
                continue
            request = json.loads(request_path.read_text())
            if request['id'] == last_id:
                time.sleep(.05)
                continue
            last_id = request['id']
            log = Path(request['log'])
            check_real_path(log)
            started = time.time()
            code = 0
            error = None
            with log.open('a', buffering=1) as stream, redirect_stdout(stream), redirect_stderr(stream):
                try:
                    resources.check()
                    # All request RNG, arguments, station config and search state
                    # are constructed afresh by the original planner entry point.
                    result = main(request['argv'], resources=resources)
                    code = 0 if result is None else int(result)
                except ResourceChanged as exc:
                    code, error = 78, str(exc)
                    traceback.print_exc()
                except KeyboardInterrupt:
                    code, error = 130, 'Planning interrupted'
                except SystemExit as exc:
                    code = exc.code if isinstance(exc.code, int) else 1
                    error = str(exc)
                except Exception as exc:
                    code, error = 1, str(exc)
                    traceback.print_exc()
                finally:
                    try:
                        resources.check()
                    except ResourceChanged as exc:
                        code, error = 78, str(exc)
                        traceback.print_exc()
            # Release cyclic per-search objects; keep bounded readonly caches.
            gc.collect()
            save(directory/'result.json', dict(id=last_id, returncode=code, error=error,
                 pid=os.getpid(), started_unix=started, finished_unix=time.time(),
                 cache=resources.statistics()))
            if code in (78, 130):
                return code
    finally:
        stopped.set()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serve', type=Path, required=True)
    parser.add_argument('--owner-pid', type=int, required=True)
    args = parser.parse_args()
    raise SystemExit(serve(args.serve, args.owner_pid))
