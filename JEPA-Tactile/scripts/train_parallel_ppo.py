"""Synchronous parallel simulator rollouts with one shared privileged-critic PPO."""
import argparse,json,os,sys,time,hashlib
from datetime import timedelta
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--deadline',type=float,required=True)
p.add_argument('--rollout',type=int,default=128)
p.add_argument('--max-updates',type=int,default=0)
a=p.parse_args();rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE'])
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':2,'multi_gpu':False},experience=str(ROOT/'configs/physics-headless.kit'))
try:
 import numpy as np
 import torch
 import torch.distributed as dist
 from dataclasses import asdict
 from jepa_tactile.learning.experiment import create_env
 from jepa_tactile.learning.ppo import Policy,actor_observation,privileged_observation,update
 from jepa_tactile.learning.ppo_parallel import pool_rollouts,sync_policy
 torch.set_num_threads(1);torch.manual_seed(42);np.random.seed(42+rank)
 dist.init_process_group('gloo',timeout=timedelta(minutes=20))
 env=create_env('grasp',ROOT/'configs/grasp-ppo-staged.json')
 policy=Policy(True).cuda();sync_policy(policy)
 # All policies start identically, while rollout sampling and resets differ.
 torch.manual_seed(42+rank*100003)
 optimizer=torch.optim.Adam(policy.parameters(),lr=3e-4) if rank==0 else None
 config=dict(baseline='ppo_privileged_critic_parallel_staged',task='grasp',critic='privileged',
  workers=world,rollout_per_worker=a.rollout,epochs=4,minibatch=64,seed=42,environment=asdict(env.cfg),
  actor_inputs='current tactile force and proprioception only',reward='staged',fresh_initialization=True,
  deadline_unix=a.deadline,steps_semantics='total environment transitions across workers',
  source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'jepa_tactile/learning/ppo.py',ROOT/'jepa_tactile/learning/ppo_parallel.py',ROOT/'jepa_tactile/manipulation.py',ROOT/'jepa_tactile/grasp_transport_env.py']})
 if rank==0:(a.output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
 start=time.time();total_steps=0;iteration=0;all_episodes=[];updates=[]
 seed=42+rank*1000000;episode=0;ep_steps=0;ep_return=0.;ep_success=False
 obs,_=env.reset(seed=seed)
 def atomic_json(path,value):
  tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)
 def checkpoint():
  tmp=a.output/'policy.tmp'
  torch.save(dict(policy=policy.state_dict(),optimizer=optimizer.state_dict(),steps=total_steps,
   task='grasp',critic='privileged',environment=asdict(env.cfg),config=config,updates=iteration),tmp)
  tmp.replace(a.output/'policy.pt')
 if rank==0:checkpoint()
 while True:
  run=torch.tensor([int(time.time()<a.deadline-15 and (not a.max_updates or iteration<a.max_updates)) if rank==0 else 0])
  dist.broadcast(run,src=0)
  if not run.item():break
  rows=[];episodes=[];reward_sums={}
  for local_step in range(a.rollout):
   if time.time()>=a.deadline-10:break
   with torch.no_grad():
    actor=torch.as_tensor(actor_observation(obs),device='cuda:0').unsqueeze(0)
    privileged=torch.as_tensor(privileged_observation(env,'grasp'),device='cuda:0').unsqueeze(0)
    action,raw,logp=policy.act(actor);value=policy.value(actor,privileged)
   obs,reward,term,trunc,info=env.step(action[0].cpu().numpy())
   ep_steps+=1;ep_return+=reward;ep_success|=bool(info['success'])
   for k,v in info['privileged_reward_terms'].items():reward_sums[k]=reward_sums.get(k,0.)+v
   with torch.no_grad():
    next_value=policy.value(torch.as_tensor(actor_observation(obs),device='cuda:0').unsqueeze(0),torch.as_tensor(privileged_observation(env,'grasp'),device='cuda:0').unsqueeze(0)) if not term else torch.zeros(1,device='cuda:0')
   rows.append(dict(actor=actor[0].cpu().numpy(),privileged=privileged[0].cpu().numpy(),raw=raw[0].cpu().numpy(),logp=np.float32(logp.item()),value=np.float32(value.item()),next_value=np.float32(next_value.item()),reward=np.float32(reward),terminated=np.bool_(term),ended=np.bool_(term or trunc)))
   if term or trunc:
    result=dict(rank=rank,seed=seed+episode,steps=ep_steps,episode_return=ep_return,success=ep_success,terminated=bool(term),truncated=bool(trunc))
    episodes.append(result);print(json.dumps(result),flush=True)
    episode+=1;ep_steps=0;ep_return=0.;ep_success=False;obs,_=env.reset(seed=seed+episode)
   if (local_step+1)%32==0:print(json.dumps(dict(rank=rank,iteration=iteration,rollout_steps=local_step+1)),flush=True)
  payload=dict(rollout={k:np.asarray([r[k]for r in rows]) for k in rows[0]} if rows else {'reward':np.array([])},episodes=episodes,reward_sums=reward_sums)
  gathered=[None]*world if rank==0 else None
  dist.gather_object(payload,gathered,dst=0)
  if rank==0:
   n=sum(len(x['rollout']['reward'])for x in gathered)
   if n:
    batch=pool_rollouts([x['rollout']for x in gathered],'cuda:0')
    metrics=update(policy,optimizer,batch,epochs=4,minibatch=64)
    total_steps+=n;iteration+=1;all_episodes.extend(e for x in gathered for e in x['episodes'])
    sums={k:sum(x['reward_sums'].get(k,0.)for x in gathered)for k in gathered[0]['reward_sums']}
    record=dict(update=iteration,steps=total_steps,elapsed_seconds=time.time()-start,aggregate_steps_per_second=total_steps/(time.time()-start),worker_steps=[len(x['rollout']['reward'])for x in gathered],reward_sums=sums,**metrics)
    updates.append(record);checkpoint()
    atomic_json(a.output/'status.json',dict(completed=False,**record))
    with (a.output/'updates.jsonl').open('a')as f:f.write(json.dumps(record)+'\n')
    with (a.output/'episodes.jsonl').open('a')as f:
     for x in gathered:
      for e in x['episodes']:f.write(json.dumps(e)+'\n')
    print(json.dumps(record),flush=True)
  sync_policy(policy)
  # All ranks must agree on loop count even though only rank zero optimizes.
  counter=torch.tensor([iteration]);dist.broadcast(counter,src=0);iteration=int(counter.item())
 if rank==0:
  checkpoint();atomic_json(a.output/'results.json',dict(config=config,steps=total_steps,updates=updates,episodes=all_episodes,success_rate=sum(e['success']for e in all_episodes)/len(all_episodes)if all_episodes else None,evaluation=False))
  atomic_json(a.output/'status.json',dict(completed=True,steps=total_steps,updates=iteration,elapsed_seconds=time.time()-start,stop_reason='max_updates'if a.max_updates and iteration>=a.max_updates else 'wall_clock_budget'))
 dist.barrier();dist.destroy_process_group();env.close()
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
# Artifacts and communication are finalized; avoid Kit teardown deadlocks.
sys.stdout.flush();sys.stderr.flush();os._exit(0)
