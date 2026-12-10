"""Parallel frozen candidate extraction for an isolated temporal experiment."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', required=True, help='Visible CUDA indices supplied by runtime_resources')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--start', type=int, default=1)
    parser.add_argument('--end', type=int, default=1000)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[3]
    names = list(range(args.start, args.end + 1))
    devices = args.gpus.split(',')
    total = sum(len(list((project / 'data' / f'episode_{i:06d}' / 'rgb').glob('frame_*.png'))) for i in names)
    args.output.mkdir(parents=True, exist_ok=True)
    logs = args.output.parent / 'extraction_logs'
    logs.mkdir(exist_ok=True)
    lock = threading.Lock()
    with tqdm(total=total, desc='Frozen low-score candidates total', unit='frame') as progress:
        def worker(index):
            episodes = names[index::len(devices)]
            if not episodes:
                return 0
            command = [sys.executable, '-B', '-u', '-m', 'uav_vision.scripts.temporal_candidates',
                       '--output', str(args.output), '--device', f'cuda:{devices[index]}',
                       '--episodes', ','.join(map(str, episodes)), '--official-cache',
                       str(project / 'results/uav_vision/detection/frame_features_cache')]
            last = 0
            with (logs / f'worker_{index}.log').open('a') as log:
                child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, env=dict(os.environ))
                try:
                    for line in child.stdout:
                        log.write(line)
                        log.flush()
                        try:
                            event = json.loads(line)
                        except ValueError:
                            continue
                        if event.get('event') == 'temporal_candidate_episode':
                            with lock:
                                progress.update(event['frames'] - last)
                                last = event['frames']
                    code = child.wait()
                    if code:
                        raise RuntimeError(f'Candidate worker {index} failed ({code}); see {log.name}')
                finally:
                    if child.poll() is None:
                        child.terminate()
                        child.wait()
            return last
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
            counts = list(pool.map(worker, range(len(devices))))
        if sum(counts) != total:
            raise ValueError('Candidate extraction frame coverage differs')
    print(json.dumps(dict(status='complete', frames=total, episodes=len(names), output=str(args.output))))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
