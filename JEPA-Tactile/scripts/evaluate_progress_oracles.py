"""Privileged physical CEM upper bound and corrected full-history tactile oracle."""
import argparse,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));from jepa_tactile.reorientation.progress_paths import progress_run;p=argparse.ArgumentParser(description=__doc__);p.add_argument('--smoke',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},experience=str(ROOT/'configs/physics-headless.kit'))
try:
 import numpy as np,torch
 from jepa_tactile.reorientation.env import ReorientationEnv
 from jepa_tactile.reorientation.models import load
 from jepa_tactile.reorientation.progress import restore_causal,relative_goal,angular_error
 torch.set_num_threads(2);torch.manual_seed(3300);r=progress_run(ROOT);protocol=json.loads((r/'protocol.json').read_text());refs=np.load(ROOT/'data/reorientation-goals-v1/references.npz');valid=np.intersect1d(protocol['grasp_groups']['test'],np.flatnonzero(refs['valid']));B=len(valid);P=64;source=np.repeat(valid,P);bank=torch.load(ROOT/'runs/reorientation-bootstrap-v2/stable-grasps.pt',map_location='cuda:0',weights_only=False);env=ReorientationEnv(B*P);first=torch.arange(B,device='cuda:0')*P;donor=torch.arange(B,device='cuda:0').repeat_interleave(P);rows=[];started=time.monotonic()
 for seed in ((1,)if a.smoke else(1,2,3)):
  model,_=load(ROOT/protocol['models'][f'{seed}/action-k1']['path'],'cuda:0');model.requires_grad_(False)
  with torch.no_grad():
   old=np.load(ROOT/'data/reorientation-shared-v1/transitions.npz');model.energy_scale=float((2*model.encode(torch.as_tensor(old['observations'][old['split']=='train'],device='cuda:0')).var(0).mean()).clamp_min(1e-6))
  for horizon in ((1,)if a.smoke else(1,3,5)):
   for mode in (('physical-angular','actual-future-tactile','predicted-future-tactile')if horizon==1 else('physical-angular',)):
    env.restore(bank,source);snap=env.snapshot();current={k:v[first].clone()for k,v in snap.items()};initial=current['object_state'].cpu().numpy();origin=initial[:,:3].copy();goalq=relative_goal(initial[:,3:7],15);goal_repeat=np.repeat(goalq,P,axis=0);goalhist=torch.as_tensor(refs['goal_history'][valid],device='cuda:0');dropped=np.zeros(B,bool);steps=0;decisions=0;queries=0;trace=[]
    while steps<(5 if a.smoke else 50):
     k=horizon if (5 if a.smoke else 50)-steps>=horizon else 1;generator=torch.Generator(device='cuda:0').manual_seed(3300+steps);mean=torch.zeros(B,4,device='cuda:0');std=torch.ones_like(mean)*.6
     with torch.no_grad():z=model.encode(current['history']);g=model.encode(goalhist)
     for iteration in range(3):
      candidates=(mean[:,None]+std[:,None]*torch.randn(B,P,4,device='cuda:0',generator=generator)).clamp(-1,1);candidates[:,0]=mean;candidates[:,1]=0
      with torch.no_grad():
       if mode=='predicted-future-tactile':
        pred,logit=model.dynamics(z[:,None].expand(-1,P,-1),candidates);cost=model.energy(pred,g[:,None],logit)
       else:
        restore_causal(env,current,donor);virtual_drop=np.repeat(dropped,P)
        for t in range(k):
         observed=env.step(candidates.reshape(B*P,4));score=env.score_state();state=score['state'].cpu().numpy();virtual_drop|=np.linalg.norm(state[:,:3]-np.repeat(origin,P,axis=0),axis=1)>=env.cfg['drop_distance'];queries+=B*P
        if mode=='physical-angular':cost=torch.as_tensor((angular_error(state[:,3:7],goal_repeat)+45*virtual_drop).reshape(B,P),device='cuda:0',dtype=torch.float32)
        else:
         actual=model.encode(observed);hard=torch.where(score['contacts']>=2,20.,-20.);cost=model.energy(actual,g.repeat_interleave(P,0),hard).reshape(B,P)
       ids=cost.topk(8,dim=1,largest=False).indices;elite=candidates.gather(1,ids[:,:,None].expand(-1,-1,4));mean=elite.mean(1);std=elite.std(1).clamp_min(.05)
     restore_causal(env,current,donor);decisions+=1
     for t in range(k):
      env.step(mean.repeat_interleave(P,0));snap=env.snapshot();state=snap['object_state'][first].cpu().numpy();dropped|=np.linalg.norm(state[:,:3]-origin,axis=1)>=env.cfg['drop_distance'];steps+=1;trace.append(dict(step=steps,mean_error_degrees=float(angular_error(state[:,3:7],goalq).mean()),drop_rate=float(dropped.mean())))
     current={key:value[first].clone()for key,value in snap.items()}
    error=angular_error(state[:,3:7],goalq);retained=np.linalg.norm(state[:,:3]-origin,axis=1)<env.cfg['drop_distance'];success=(error<=5)&retained&~dropped;episodes=[dict(episode=i,grasp_id=int(valid[i]),success=bool(success[i]),final_error_degrees=float(error[i]),goal_progress_degrees=float(15-error[i]),retained=bool(retained[i]),dropped=bool(dropped[i]),physical_actions=steps,planning_decisions=decisions)for i in range(B)];row=dict(seed=seed,mode=mode,horizon=horizon,success_rate=float(success.mean()),final_orientation_error_degrees=float(error.mean()),drop_rate=float(dropped.mean()),actual_goal_progress_degrees=float((15-error).mean()),virtual_simulator_transition_queries=queries,episodes=episodes,trace=trace,privileged=mode!='predicted-future-tactile');rows.append(row);(a.output/'partial-results.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps({key:value for key,value in row.items()if key not in ('episodes','trace')}),flush=True)
 (a.output/'results.json').write_text(json.dumps(dict(rows=rows,grasp_ids=valid.tolist(),history_restoration='Correct restore_causal preserves all genuine measured history frames; zero-warmup history-clearing defect is corrected',physical_budget=50,candidates=64,iterations=3,elites=8,goal='Matched +15 degree world-Y relative to reset pose; physical source and signed command match progress controls',caveat='Oracle and corrected tactile-oracle controls use snapshot branch-and-execute; physical caches are not restored bitwise. These are separately reported privileged diagnostics, not ordinary continuous rollouts. Angular oracle seed labels represent simulator repeats, not trained parameters.',elapsed_seconds=time.monotonic()-started),indent=2)+'\n');env.close()
except BaseException:
 import traceback;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
