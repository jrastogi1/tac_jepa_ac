"""Launch one simulator per assigned GPU and enforce a common wall-clock budget."""
import argparse,json,os,socket,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--workers',type=int,default=2)
p.add_argument('--deadline',type=float,required=True)
p.add_argument('--max-updates',type=int,default=0)
p.add_argument('--rollout',type=int,default=128)
a=p.parse_args()
if not 1<=a.workers<=3:p.error('Use one to three workers')
a.output.mkdir(parents=True,exist_ok=False)
devices=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
if not devices[0] or len(devices)<a.workers:raise RuntimeError('Explicit assigned CUDA_VISIBLE_DEVICES required')
with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
children=[];files=[];failure=None
try:
 for rank in range(a.workers):
  env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=devices[rank],RANK=str(rank),WORLD_SIZE=str(a.workers),MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
  log=(a.output/f'worker-{rank}.log').open('w');files.append(log)
  cmd=[sys.executable,str(Path(__file__).with_name('train_parallel_ppo.py')),'--output',str(a.output),'--deadline',str(a.deadline),'--rollout',str(a.rollout),'--max-updates',str(a.max_updates)]
  children.append(subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT))
 while True:
  codes=[c.poll() for c in children]
  if any(c is not None and c!=0 for c in codes):raise RuntimeError(f'Worker failure: {codes}')
  if all(c is not None for c in codes):break
  if time.time()>a.deadline+45:raise TimeoutError('Workers exceeded checkpoint/shutdown grace period')
  time.sleep(1)
finally:
 for child in children:
  if child.poll()is None:child.terminate()
 for child in children:
  try:child.wait(timeout=10)
  except subprocess.TimeoutExpired:child.kill();child.wait()
 for f in files:f.close()
