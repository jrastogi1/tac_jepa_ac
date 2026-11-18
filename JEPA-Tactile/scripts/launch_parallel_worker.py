"""Coordinate one assigned GPU per Slurm array task via shared rendezvous files."""
import argparse,json,os,socket,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--rank',type=int,required=True)
p.add_argument('--world',type=int,default=2)
p.add_argument('--address',required=True)
p.add_argument('--deadline',type=float,required=True)
a=p.parse_args()
if not 1<=a.world<=3 or not 0<=a.rank<a.world:p.error('Invalid rank/world')
if not os.environ.get('CUDA_VISIBLE_DEVICES'):raise RuntimeError('Assigned GPU required')
# Each rank publishes its time limit so the shared run ends before either job.
parent=a.output.parent;parent.mkdir(parents=True,exist_ok=True)
ready=parent/f'{a.output.name}.rank-{a.rank}.json'
ready.write_text(json.dumps(dict(deadline=a.deadline)))
metadata=a.output/'rendezvous.json'
if a.rank==0:
 a.output.mkdir(exist_ok=False)
 while not all((parent/f'{a.output.name}.rank-{r}.json').exists()for r in range(a.world)):
  if time.time()>a.deadline-120:raise TimeoutError('Peer GPU job did not start')
  time.sleep(1)
 deadline=min(json.loads((parent/f'{a.output.name}.rank-{r}.json').read_text())['deadline']for r in range(a.world))
 with socket.socket()as s:s.bind(('',0));port=s.getsockname()[1]
 temp=metadata.with_suffix('.tmp');temp.write_text(json.dumps(dict(host=a.address,port=port,deadline=deadline)));temp.replace(metadata)
else:
 while not metadata.exists():
  if time.time()>a.deadline-120:raise TimeoutError('Leader GPU job did not start')
  time.sleep(1)
info=json.loads(metadata.read_text())
env=os.environ.copy();env.update(RANK=str(a.rank),WORLD_SIZE=str(a.world),MASTER_ADDR=info['host'],MASTER_PORT=str(info['port']),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
# Smoke and main share the same ranks and deadline; separate rendezvous ports.
for stage,rollout,max_updates in (('smoke',8,1),('train',128,0)):
 out=a.output/stage
 if a.rank==0:out.mkdir(exist_ok=False)
 else:
  while not out.exists():time.sleep(.1)
 cmd=[sys.executable,str(Path(__file__).with_name('train_parallel_ppo.py')),'--output',str(out),'--deadline',str(info['deadline']),'--rollout',str(rollout),'--max-updates',str(max_updates)]
 env['MASTER_PORT']=str(info['port']+(stage=='train'))
 with (out/f'worker-{a.rank}.log').open('w')as log:
  child=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
  try:
   while child.poll()is None:
    if time.time()>info['deadline']+45:raise TimeoutError('Worker exceeded deadline grace period')
    time.sleep(1)
   if child.returncode:raise RuntimeError(f'{stage} worker {a.rank} failed: {child.returncode}')
  finally:
   if child.poll()is None:
    child.terminate()
    try:child.wait(timeout=10)
    except subprocess.TimeoutExpired:child.kill();child.wait()
