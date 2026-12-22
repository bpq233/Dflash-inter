"""Wait for both dedicated 3090s before replacing the queue process with the trainer."""
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

RUN = 'dflash-front15-qwen3-vllm'
root = Path('checkpoints')/RUN
logs = Path('logs')/RUN


def main():
    with (logs/'train.lock').open('a') as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.set_inheritable(fd.fileno(), True)
        latest = json.loads((root/'latest.json').read_text())
        assert (Path(latest['checkpoint'])/'training.pt').is_file()
        step = latest['step']
        def status(name):
            with (logs/'events.jsonl').open('a') as out:
                print(json.dumps(dict(kind='status', step=step, status=name, time=time.time())),file=out)
        def stop(*_):
            status('stopped')
            sys.exit(0)
        signal.signal(signal.SIGTERM,stop)
        signal.signal(signal.SIGINT,stop)
        (logs.parent/(RUN+'.pid')).write_text(str(os.getpid())+'\n')
        status('waiting_for_gpus')
        print('Waiting for GPUs 0,1 for',latest,flush=True)
        while True:
            try:
                res = subprocess.check_output(['nvidia-smi','-i','0,1','--query-gpu=name,memory.used',
                                                '--format=csv,noheader,nounits'],text=True,timeout=6)
                cards = res.strip().splitlines()
                if len(cards)==2 and all('RTX 3090' in c and int(c.split(',')[-1]) < 512 for c in cards):
                    break
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            time.sleep(5)
        os.environ.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES='0,1',OMP_NUM_THREADS='4',
                          CUDA_HOME='/usr/local/cuda-12.9', VLLM_NO_USAGE_STATS='1',
                          PYTORCH_ALLOC_CONF='expandable_segments:True')
        print('Both GPUs free. Loading the Qwen3 and DFlash checkpoints.',flush=True)
        os.execv(sys.executable,[sys.executable,'-u','-m','scripts.train_dflash','--run',RUN,
                                  '--resume',latest['checkpoint'],*sys.argv[1:]])


if __name__=='__main__':
    main()
