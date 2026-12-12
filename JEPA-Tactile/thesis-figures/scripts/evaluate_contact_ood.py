"""Evaluate new controllers on the existing paired hard-OOD contact bank.

Four independent workers each process one disjoint episode shard. Existing
per-episode outputs are left intact, so a failed job can be resumed.
"""
import argparse, json, os, time
from pathlib import Path
import h5py
import numpy as np
import torch

ROOT=(Path(__file__).resolve().parents[2] / "runs/tactile-pusht")
OUT=ROOT/'thesis-contact-ood-2026-12-07'
FAST=(Path(__file__).resolve().parents[2] / "data/tactile-pusht")
RUNTIME=(Path(__file__).resolve().parents[2] / "data/tactile-pusht-lewam")

def read(p): return json.loads(Path(p).read_text())
def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(x,indent=2)+'\n'); os.replace(tmp,p)

def run(worker, smoke=False):
 from benchmarks.tactile_pusht.source import save_json
 from benchmarks.tactile_pusht.heldout_diagnostics import decorate
 from benchmarks.tactile_pusht.generalization_rollout import evaluate_episode
 from benchmarks.tactile_pusht.fair_baselines import BehavioralCloning, ChunkPolicy
 from benchmarks.tactile_pusht.evaluate import visual_goal_inputs
 from benchmarks.tactile_pusht.train import load_model
 from benchmarks.tactile_lewam.model import WorldAction, load_native
 from benchmarks.tactile_lewam.rollout import episode
 torch.set_num_threads(2)
 torch.manual_seed(42)
 cfg=read(Path(__file__).resolve().parents[2] / "benchmarks/tactile_pusht/config.json"); cfg['device']='cuda'
 stats=read(ROOT/'replay/validation.json')['normalization']
 contact=read(ROOT/'pusht-heldout-diagnostics/contact-bank.json')['rows']
 standard=read(ROOT/'truly-heldout-eval/bank.json')
 assert len(contact)==len(standard)==100
 assert all(a['episode']==b['episode']==i and a['goal_row']==b['goal_row'] for i,(a,b) in enumerate(zip(contact,standard)))
 data=ROOT/'truly-heldout-eval/heldout_100.h5'
 lo,hi=worker*25,(worker+1)*25
 if smoke: hi=lo+1
 checks=[('lewam-dagger-12k',ROOT/'lewam-curriculum-dagger-12k/checkpoints/step-12000.pt'),('lewam-dagger-27k',ROOT/'lewam-curriculum-dagger-27k/checkpoints/step-27000.pt'),('lewam-dagger-integration-15k',ROOT/'lewam-curriculum-dagger-integration2k-15k/checkpoints/step-15000.pt')]
 with h5py.File(data,'r') as ds:
  for name,path in checks:
   native,model_cfg=load_native(RUNTIME); model=WorldAction(native,model_cfg,stats)
   model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'],strict=True)
   model=model.eval().requires_grad_(False).cuda()
   for row in contact[lo:hi]:
    target=OUT/'evaluations/contact'/name/f"episode-{row['episode']:03}.json"
    if target.exists(): continue
    result=episode(model,ds,row,'best_of_k','blind',42+row['episode'],execute=5,budget=50)
    result=decorate(result,row,50,None); write(target,result)
    print(name,row['episode'],result['success'],round(result['wall_seconds'],2),flush=True)
   del model, native
   torch.cuda.empty_cache()
  teacher=load_model(FAST,cfg,stats,'cuda',ROOT/'teacher-joint/best.pt').eval().requires_grad_(False)
  policy=BehavioralCloning(cfg['model'],stats,25).eval().cuda()
  policy.load_state_dict(torch.load(ROOT/'pusht-extended-training-dagger/checkpoints/deterministic-dagger/step-26000.pt',map_location='cpu',weights_only=True)['model'])
  with torch.inference_mode():
   for condition,rows in [('original',standard),('contact',contact)]:
    for row in rows[lo:hi]:
     target=OUT/'evaluations'/condition/'deterministic-dagger-26k'/f"episode-{row['episode']:03}.json"
     if target.exists(): continue
     rgb=ds['pixels'][row['goal_row']][None]; g=np.asarray(row['goal_state'],dtype=np.float32)[None,[0,1,5,6]]
     goal=teacher.encode(visual_goal_inputs(rgb,g,cfg['model'],'cuda'))
     planner=ChunkPolicy(policy,10,stats['action'])
     item={**row,'start':row['step'],'budget':50,'seed':42+row['episode'],'goals':[{'row':row['goal_row'],'state':row['goal_state']}]}
     result=evaluate_episode(ds,policy,[goal],planner,cfg,stats,item,{},'blind')
     result=decorate(result,row,50,None); write(target,result)
     print(condition,'deterministic-dagger-26k',row['episode'],result['success'],round(result['wall_seconds'],2),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--worker',type=int,required=True,choices=range(4));p.add_argument('--smoke',action='store_true');a=p.parse_args();run(a.worker,a.smoke)
