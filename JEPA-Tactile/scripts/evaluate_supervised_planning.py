"""Fixed-model CEM cost ablation and new-contact-penalty action ranking."""
import argparse,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},experience=str(ROOT/'configs/physics-headless.kit'))
try:
 import numpy as np,torch
 from scipy.stats import spearmanr
 from jepa_tactile.reorientation.env import ReorientationEnv
 from jepa_tactile.reorientation.models import load
 from jepa_tactile.reorientation.supervised_diagnostics import AngularCost,EventHead,angle,event_labels,binary_metrics
 torch.set_num_threads(2);torch.manual_seed(3300);r=ROOT/'runs/jepa-supervised-diagnostics-v1';started=time.monotonic();refs=np.load(ROOT/'data/reorientation-goals-v1/references.npz');bank=torch.load(ROOT/'data/reorientation-goals-v1/initial-states.pt',map_location='cuda:0',weights_only=False)
 with np.load(ROOT/'data/reorientation-shared-v1/transitions.npz')as f:valid=np.intersect1d(np.unique(f['grasp_id'][f['split']=='test']),np.flatnonzero(refs['valid']));train=f['observations'][f['split']=='train']
 count=len(valid);population=64;source=np.repeat(valid,population);n=len(source);env=ReorientationEnv(n);goalq=refs['goal_quaternion'][source];goalhist=torch.as_tensor(refs['goal_history'][source],device='cuda:0');models=[]
 for seed in (1,2,3):
  m,ck=load(ROOT/f'runs/action-temporal-jepa-v1/models/seed-{seed}/jepa_action_k1/model.pt','cuda:0');m.requires_grad_(False)
  with torch.no_grad():m.energy_scale=float((2*m.encode(torch.as_tensor(train,device='cuda:0')).var(0).mean()).clamp_min(1e-6))
  cost=torch.load(r/f'cost/seed-{seed}/action-k1/head.pt',map_location='cuda:0',weights_only=False);h=AngularCost().to('cuda:0');h.load_state_dict(cost['head']);h.eval().requires_grad_(False)
  event=torch.load(r/f'event/seed-{seed}/action-k1/head.pt',map_location='cuda:0',weights_only=False);e=EventHead().to('cuda:0');e.load_state_dict(event['head']);e.eval().requires_grad_(False);models.append((seed,m,h,e,event['extra']))
 def predicted_cost(mode,m,h,e,extra,z,g,actions):
  pred,logit=m.dynamics(z,actions);distance=(pred-g).square().mean(-1)/m.energy_scale;penalty=2*torch.sigmoid(-logit)
  if mode=='learned_orientation_cost':return h(pred,g)/15+penalty
  if mode=='no_contact_penalty':return distance
  if mode=='new_event_penalty':
   probability=(e(z,actions)*extra['platt_scale']+extra['platt_bias']).sigmoid();return distance+2*probability.max(-1).values
  return distance+penalty
 def rank_metrics(cost,truth):
  cost=cost.reshape(count,population);truth=truth.reshape(count,population);cor=[];reg=[]
  for c,t in zip(cost,truth):cor.append(float(spearmanr(c,t).statistic)if c.std()>1e-9 and t.std()>1e-9 else 0.);reg.append(float(t[c.argmin()]-t.min()))
  return dict(action_ranking_spearman=float(np.mean(cor)),best_action_regret_degrees=float(np.mean(reg)),per_grasp_correlation=cor,per_grasp_regret=reg)
 # Actual candidate outcomes are shared by every cost/penalty condition.
 actions=np.random.default_rng(3300).uniform(-1,1,(count,population,4)).astype(np.float32);actions[:,0]=0;flat=actions.reshape(n,4);env.restore(bank,source);before=env.observe();old=env.score_state()['state'].cpu().numpy();after=env.step(flat);sc=env.score_state();new=sc['state'].cpu().numpy();physical_error=angle(new[:,3:7],goalq);truth=physical_error+45*(~sc['retained'].cpu().numpy());rows=[];candidate=[];arrays={}
 for seed,m,h,e,extra in models:
  with torch.no_grad():
   z=m.encode(before);g=m.encode(goalhist);pred,logit=m.dynamics(z,torch.as_tensor(flat,device='cuda:0'));target_angle=angle(new[:,3:7],refs['actual_goal_quaternion'][source]);actual_cost=h(m.encode(after),g).cpu().numpy();predicted_angle=h(pred,g).cpu().numpy()
   for mode in ('latent_distance','learned_orientation_cost','no_contact_penalty','new_event_penalty'):
    cost=predicted_cost(mode,m,h,e,extra,z,g,torch.as_tensor(flat,device='cuda:0')).cpu().numpy();rows.append(dict(seed=seed,mode=mode,**rank_metrics(cost,truth)));arrays[f'{seed}__{mode}']=cost
   oracle_cost=physical_error/15+2*torch.sigmoid(-logit).cpu().numpy();rows.append(dict(seed=seed,mode='angular_oracle_fixed_contact',**rank_metrics(oracle_cost,truth)))
   for mode,value in [('head_on_actual_next_embedding',actual_cost),('head_on_predicted_next_embedding',predicted_angle),('constant_15_degree_task_prior',np.full_like(target_angle,15))]:candidate.append(dict(seed=seed,mode=mode,angular_mae_degrees=float(np.abs(value-target_angle).mean()),angular_spearman=float(spearmanr(value,target_angle).statistic)if np.ptp(value)>1e-8 else None,**rank_metrics(value,physical_error)))
 np.savez_compressed(a.output/'counterfactuals.npz',actions=flat,grasp_id=source,physical_error=physical_error,physical_cost=truth,initial_states=old,next_states=new,before_history=before.cpu().numpy(),after_history=after.cpu().numpy(),**arrays)
 (a.output/'ranking.json').write_text(json.dumps(dict(rows=rows,candidate_head_accuracy=candidate,grasps=valid.tolist(),population=population,goal_reference_orientation_gap_degrees=angle(refs['actual_goal_quaternion'][valid],refs['goal_quaternion'][valid]).tolist()),indent=2)+'\n')
 # All three B conditions use the same branch/execute CEM protocol, 64/3/8.
 controls=[];group_ids=torch.arange(count,device='cuda:0')*population
 for seed,m,h,e,extra in models:
  for mode in ('latent_distance','learned_orientation_cost','angular_oracle_fixed_contact'):
   env.restore(bank,source);initial=env.snapshot();current={k:v[group_ids].clone()for k,v in initial.items()};origin=current['object_state'][:,:3].cpu().numpy().copy();dropped=np.zeros(count,bool)
   for step in range(50):
    gen=torch.Generator(device='cuda:0').manual_seed(3300+step);hist=current['history'];goal=torch.as_tensor(refs['goal_history'][valid],device='cuda:0')
    with torch.no_grad():z=m.encode(hist);g=m.encode(goal)
    mean=torch.zeros(count,4,device='cuda:0');std=torch.ones_like(mean)*.6
    for iteration in range(3):
     proposals=(mean[:,None]+std[:,None]*torch.randn(count,population,4,device='cuda:0',generator=gen)).clamp(-1,1);proposals[:,0]=mean;proposals[:,1]=0
     with torch.no_grad():
      if mode!='angular_oracle_fixed_contact':cost=predicted_cost(mode,m,h,e,extra,z[:,None].expand(-1,population,-1),g[:,None],proposals)
      else:
       # Encoder/dynamics weights and the predicted contact term remain fixed.
       # Privileged forward angular costs require measured simulator outcomes.
       _,ll=m.dynamics(z[:,None].expand(-1,population,-1),proposals);branch=torch.arange(count,device='cuda:0').repeat_interleave(population);env.restore(current,branch,warmup=0);env.step(proposals.reshape(n,4));state=env.score_state()['state'].cpu().numpy();angular=torch.as_tensor(angle(state[:,3:7],goalq).reshape(count,population),device='cuda:0',dtype=torch.float32);cost=angular/15+2*torch.sigmoid(-ll)
      ids=cost.topk(8,dim=1,largest=False).indices;elite=proposals.gather(1,ids[:,:,None].expand(-1,-1,4));mean=elite.mean(1);std=elite.std(1).clamp_min(.05)
    # Same final mean action and physical execution protocol in every condition.
    branch=torch.arange(count,device='cuda:0').repeat_interleave(population);env.restore(current,branch,warmup=0);env.step(mean.repeat_interleave(population,0));snap=env.snapshot();current={k:v[group_ids].clone()for k,v in snap.items()};pos=current['object_state'][:,:3].cpu().numpy();dropped|=np.linalg.norm(pos-origin,axis=1)>=env.cfg['drop_distance']
   final=current['object_state'].cpu().numpy();errors=angle(final[:,3:7],refs['goal_quaternion'][valid]);retained=np.linalg.norm(final[:,:3]-origin,axis=1)<env.cfg['drop_distance'];success=(errors<=5)&retained&~dropped;episodes=[dict(grasp_id=int(grasp),episode=i,success=bool(success[i]),final_error_degrees=float(errors[i]),dropped=bool(dropped[i]),retained=bool(retained[i]))for i,grasp in enumerate(valid)];row=dict(seed=seed,mode=mode,success_rate=float(success.mean()),final_orientation_error_degrees=float(errors.mean()),drop_rate=float(dropped.mean()),episodes=episodes);controls.append(row);(a.output/'partial-control.json').write_text(json.dumps(controls,indent=2)+'\n');print(json.dumps({k:v for k,v in row.items()if k!='episodes'}),flush=True)
 report=dict(rows=controls,ranking_rows=rows,candidate_head_accuracy=candidate,grasps=valid.tolist(),planner=dict(population=64,iterations=3,elites=8,horizon=1,max_steps=50),cost_scale='Head degrees /15; original contact penalty weight 2 retained for B',contact_conditions='C compares original penalty, no penalty, and 2*max calibrated event risk; encoder/dynamics/latent goal fixed',limits='Latent versus learned cost is a pure cost-head replacement. The privileged angular oracle measures actual next simulator orientation, so it additionally has privileged forward outcome information; it is a diagnostic ceiling, not a pure learned-dynamics cost-head ablation. All three CEM controls use the same state-branching/execution protocol; PhysX caches are not restored bitwise.',elapsed_seconds=time.monotonic()-started)
 (a.output/'results.json').write_text(json.dumps(report,indent=2)+'\n');env.close()
except BaseException:
 import traceback;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
