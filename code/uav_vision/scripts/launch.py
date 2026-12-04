"""One job lock; auto-selected visible GPUs perform extraction and DDP training."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import torch
from .train import arguments,configuration


def main(argv=None):
    # The shared scheduler supplies both CUDA_VISIBLE_DEVICES and --gpus.
    # Consume the latter here; train workers use LOCAL_RANK within that mapping.
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--gpus')
    allocation,remaining=parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    if allocation.gpus is not None and allocation.gpus != os.environ.get('CUDA_VISIBLE_DEVICES'):
        raise SystemExit('调度器 --gpus 与 CUDA_VISIBLE_DEVICES 不一致，请通过 run_training.sh 启动')
    args=arguments(remaining);config=configuration(args)
    output=Path(config['output']);output.mkdir(parents=True,exist_ok=True)
    with (output/'.training.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f'此输出目录已有训练/特征提取进程运行：{output}')
        count=torch.cuda.device_count() if args.device=='cuda' else 0
        if args.device=='cuda' and count==0:raise SystemExit('未发现可用 CUDA GPU')
        if count>1:
            command=[sys.executable,'-m','torch.distributed.run','--standalone',f'--nproc_per_node={count}',
                '-m','uav_vision.scripts.train',*remaining]
        else:command=[sys.executable,'-m','uav_vision.scripts.train',*remaining]
        print(f'Frozen ROI extraction + depth head training; GPU count={count}',flush=True)
        # Retain the lock in the direct worker/torchrun so a killed launcher cannot allow a duplicate job.
        return subprocess.call(command,pass_fds=(lock.fileno(),))


if __name__=='__main__':raise SystemExit(main())
