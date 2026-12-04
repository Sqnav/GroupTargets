"""Apply launch-time GPU scheduling without changing training mathematics."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from . import dinov3_training as training


class LeasedProcesses:
    """The common scheduler replaces the old 'any process means busy' rule."""
    def __getattr__(self,name):return getattr(subprocess,name)
    def check_output(self,command,**kwargs):
        if (os.environ.get('CGT_GPU_LEASED')=='1' and '--query-compute-apps=gpu_uuid,pid' in command):
            return '' if kwargs.get('text') else b''
        return subprocess.check_output(command,**kwargs)


def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--gpus')
    parser.add_argument('--config',type=Path,default=training.ROOT/'configs/dinov3_config.json')
    options,remaining=parser.parse_known_args()
    if '--queue' not in remaining:
        sys.argv=[sys.argv[0],'--config',str(options.config),*remaining]
        return training.main()
    if remaining!=['--queue']:
        parser.error('Training queue accepts --config and resource options; set training parameters in the config')
    config=training.read(options.config)
    if options.gpus is None:
        raise ValueError('Start training through run_training.sh for automatic GPU selection')
    config['gpus']=options.gpus.split(',')
    output=Path(config['output']);output.mkdir(parents=True,exist_ok=True)
    with (output/'.launcher.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        launch=output/'launch_config.json';training.write(launch,config)
        selection=json.loads(os.environ.get('CGT_RESOURCE_SELECTION','{}'))
        training.write(output/'resource_selection.json',dict(selection,launcher_sha256=training.sha256(__file__)))
        training.subprocess=LeasedProcesses()
        return training.coordinator(launch)


if __name__=='__main__':raise SystemExit(main())
