"""BC-retained privileged-critic PPO with success-gated pregrasp reset curriculum."""
import argparse,json,sys,os,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--dataset',type=Path,default=ROOT/'data/pregrasp-can-bc-v1');p.add_argument('--transport-data',type=Path,nargs='*',default=[]);p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,default=10000);p.add_argument('--rollout',type=int,default=128);p.add_argument('--max-level',type=int,default=6);p.add_argument('--resume',action='store_true')
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=a.resume)
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},experience=str(ROOT/'configs/physics-headless.kit'))
try:
 import numpy as np,torch
 from dataclasses import asdict
 from jepa_tactile.learning.experiment import create_env
 from jepa_tactile.learning.bc_policy import load_policy
 from jepa_tactile.learning.bc_ppo import warm_update
 from jepa_tactile.learning.ppo import actor_observation,privileged_observation
 from jepa_tactile.learning.pregrasp_curriculum import curriculum_reset,RETREATS
 from jepa_tactile.pregrasp import opposing_contact
 torch.set_num_threads(2);torch.manual_seed(43);rng=np.random.default_rng(43)
 env=create_env('grasp',ROOT/'configs/grasp-ppo-staged.json')
 env.object_contacts.cfg.track_friction_forces=False
 checkpoint=torch.load(a.checkpoint,map_location='cuda:0',weights_only=False);policy=load_policy(checkpoint,'cuda:0')
 if json.loads(json.dumps(checkpoint['environment']))!=json.loads(json.dumps(asdict(env.cfg))):raise ValueError('Checkpoint environment mismatch')
 optimizer=torch.optim.Adam([{'params':list(policy.actor.parameters())+[policy.log_std],'lr':1e-5},{'params':policy.critic.parameters(),'lr':3e-4}])
 with np.load(a.dataset/'train.npz')as z:base_demo={k:z[k].copy()for k in ('observations','actions')}
 manifest=json.loads((a.dataset/'train-manifest.json').read_text());training_groups=set(e['group']for e in manifest)
 validation_groups=set(e['group']for e in json.loads((a.dataset/'validation-manifest.json').read_text()))
 assert not(training_groups&validation_groups)
 if a.resume:optimizer.load_state_dict(checkpoint['optimizer'])
 config=dict(initial_checkpoint=str(a.checkpoint),dataset=str(a.dataset),transport_data=[str(x)for x in a.transport_data],steps=a.steps,rollout=a.rollout,actor_lr=optimizer.param_groups[0]['lr'],critic_lr=optimizer.param_groups[1]['lr'],full_rollout_kl_limit=.03,optimizer_step_backtracking=True,bc_retention_weight=10.,critic_only_updates=2,reset_retreats=RETREATS,max_level=a.max_level,advance_rule='>=70% lift success over last 20 training episodes at current effective level',actor_inputs='current tactile/proprioception only',training_groups=sorted(training_groups),validation_excluded_from_updates=True,policy_class='ResidualJointPolicy',unused_friction_diagnostic_enabled=False)
 (a.output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
 previous=json.loads((a.output/'results.json').read_text())if a.resume else {}
 start_step=int(checkpoint['steps'])if a.resume else 0
 results=previous.get('episodes',[]);updates=previous.get('updates',[]);rows=[];level=int(checkpoint.get('curriculum_level',0))if a.resume else 0;episode=len(results);episode_steps=0;episode_return=0.;lift_success=False;task_success=False;grip=[];update_count=len(updates);start=time.time()-previous.get('elapsed_seconds',0.)
 def sample_path():
  entry=manifest[int(rng.integers(len(manifest)))];path=Path(entry['path'])
  if not path.exists():path=a.dataset/'demonstrations'/path.name
  return path,entry['group']
 def reset():
  global current_sample,current_group,effective_level,initial_z
  current_sample,current_group=sample_path();observation,_,effective_level=curriculum_reset(env,current_sample,level)
  initial_z=float(env.object.data.root_pos_w[0,2]);return observation
 def demo_batch():
  arrays={k:[v]for k,v in base_demo.items()};count=0
  if a.transport_data:
   for path in [p for source in a.transport_data for p in sorted((source/'accepted').glob('*.npz'))]:
    if not path.with_suffix('.json').exists():continue
    with np.load(path,allow_pickle=False)as z:
     meta=json.loads(str(z['metadata']))
     if not meta.get('task_success')or meta.get('family')not in training_groups:raise ValueError('Invalid/held-out transport demonstration')
     for k in arrays:arrays[k].append(z[k].copy())
     count+=1
  return {k:torch.as_tensor(np.concatenate(v),device='cuda:0')for k,v in arrays.items()},count
 def save(completed=False):
  temporary=a.output/'policy.tmp';torch.save(dict(policy=policy.state_dict(),optimizer=optimizer.state_dict(),policy_class='ResidualJointPolicy',task='grasp',critic='privileged',environment=asdict(env.cfg),config=config,steps=step+1,curriculum_level=level),temporary);temporary.replace(a.output/'policy.pt')
  report=dict(completed=completed,steps=step+1,curriculum_level=level,episodes=results,updates=updates,elapsed_seconds=time.time()-start,training_lift_success_rate=float(np.mean([x['lift_success']for x in results]))if results else None,training_task_success_rate=float(np.mean([x['task_success']for x in results]))if results else None)
  temporary=a.output/'results.tmp';temporary.write_text(json.dumps(report,indent=2)+'\n');temporary.replace(a.output/'results.json')
 obs=reset()
 for step in range(start_step,a.steps):
  with torch.no_grad():
   actor=torch.as_tensor(actor_observation(obs),device='cuda:0').unsqueeze(0);privileged=torch.as_tensor(privileged_observation(env,'grasp'),device='cuda:0').unsqueeze(0)
   action,raw,logp=policy.act(actor);value=policy.value(actor,privileged)
  obs,reward,term,trunc,info=env.step(action[0].cpu().numpy());episode_steps+=1;episode_return+=reward;task_success|=bool(info['success'])
  pos=env.object.data.root_pos_w[0].cpu().numpy();palm=env.robot.data.body_pos_w[0,env.palm_index].cpu().numpy()
  opposing,_,_,_=opposing_contact(env.object_contacts.data.force_matrix_w[0,0].cpu().numpy())
  if float(pos[2])-initial_z>=.04 and opposing:grip.append((pos-palm).copy());grip=grip[-5:]
  else:grip=[]
  if len(grip)==5 and max(np.linalg.norm(x-grip[-1])for x in grip)<.035:lift_success=True
  ended=bool(term or trunc or episode_steps>=min(60+20*level,200))
  with torch.no_grad():
   next_value=policy.value(torch.as_tensor(actor_observation(obs),device='cuda:0').unsqueeze(0),torch.as_tensor(privileged_observation(env,'grasp'),device='cuda:0').unsqueeze(0))if not term else torch.zeros(1,device='cuda:0')
  rows.append(dict(actor=actor[0],privileged=privileged[0],raw=raw[0],logp=logp[0],value=value[0],next_value=next_value[0],reward=torch.tensor(reward,device='cuda:0'),terminated=torch.tensor(bool(term),device='cuda:0'),ended=torch.tensor(ended,device='cuda:0')))
  if ended:
   result=dict(episode=episode,sample=str(current_sample),group=current_group,requested_level=level,effective_level=effective_level,steps=episode_steps,episode_return=episode_return,lift_success=lift_success,task_success=task_success)
   results.append(result);print(json.dumps(result),flush=True)
   recent=[x for x in results if x['requested_level']==level and x['effective_level']==level][-20:]
   if level<a.max_level and len(recent)==20 and np.mean([x['lift_success']for x in recent])>=.7:
    level+=1;print(json.dumps(dict(curriculum_advanced_to=level,retreat_m=RETREATS[level])),flush=True)
   episode+=1;episode_steps=0;episode_return=0.;lift_success=False;task_success=False;grip=[];obs=reset()
  if len(rows)>=a.rollout or step+1==a.steps:
   batch={k:torch.stack([r[k]for r in rows])for k in rows[0]};demonstrations,transport_count=demo_batch()
   metrics=warm_update(policy,optimizer,batch,demonstrations,critic_only=update_count<2)
   update_count+=1;updates.append(dict(step=step+1,update=update_count,transport_demonstrations=transport_count,curriculum_level=level,**metrics));rows.clear();save();print(json.dumps(updates[-1]),flush=True)
 save(completed=True);env.close()
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
