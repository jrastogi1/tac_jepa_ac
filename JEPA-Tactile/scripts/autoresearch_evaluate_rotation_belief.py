"""Continuous tactile deployment with an explicit magnitude-aware SO(3) goal."""
import argparse
import json
import os
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--checkpoint',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--split',choices=['validation','test'],default='validation')
p.add_argument('--repeats',type=int,default=3)
p.add_argument('--planner',choices=['cem','library'],default='cem')
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False)
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},experience=str(ROOT/'configs/physics-headless.kit'))
try:
    import numpy as np
    import torch
    from jepa_tactile.reorientation.env import ReorientationEnv
    from jepa_tactile.reorientation.models import load
    from jepa_tactile.reorientation.progress import relative_goal,angular_error
    from jepa_tactile.reorientation.rotation_belief import RotationBelief,rotation_error
    torch.set_num_threads(2)
    checkpoint=torch.load(a.checkpoint,map_location='cuda:0',weights_only=False)
    model=RotationBelief(checkpoint['dim']).cuda().eval().requires_grad_(False)
    model.load_state_dict(checkpoint['model'])
    encoder,_=load(ROOT/checkpoint['metrics']['encoder'],'cuda:0')
    encoder.requires_grad_(False)
    protocol=json.loads((ROOT/'runs/reorientation-progress-v1/protocol.json').read_text())
    ids=np.repeat(protocol['grasp_groups'][a.split],a.repeats)
    bank=torch.load(ROOT/'runs/reorientation-bootstrap-v2/stable-grasps.pt',map_location='cuda:0',weights_only=False)
    env=ReorientationEnv(len(ids))
    rows=[]
    trajectories={}
    with torch.no_grad():
        for angle in (15,-15,30,-30):
            env.restore(bank,ids)
            initial=env.score_state()['state'].cpu().numpy().copy()
            target=relative_goal(initial[:,3:7],angle)
            goal=torch.zeros(len(ids),3,device='cuda:0')
            goal[:,1]=angle/30
            hidden=None
            def observe(history,previous):
                z=encoder.encode(history)
                if checkpoint['metrics']['action_only']:
                    z=torch.zeros_like(z)
                return model.observe(z[:,None],previous[:,None],hidden)
            b,hidden=observe(env.observe(),torch.zeros(len(ids),4,device='cuda:0'))
            belief=b[:,0]
            dropped=np.zeros(len(ids),bool)
            states=[]
            actions=[]
            estimates=[]
            force_history=[env.observe().cpu().numpy().copy()]
            previous_action=torch.zeros(len(ids),4,device='cuda:0')
            for step in range(0,50,5):
                generator=torch.Generator(device='cuda:0').manual_seed(3300+step)
                mean=torch.zeros(len(ids),4,device='cuda:0')
                std=torch.ones_like(mean)*.6
                for iteration in range(1 if a.planner=='library' else 3):
                    proposal=(mean[:,None]+std[:,None]*torch.randn(len(ids),64,4,device='cuda:0',generator=generator)).clamp(-1,1)
                    proposal[:,0]=mean
                    proposal[:,1]=0
                    if a.planner=='library':
                        proposal=torch.rand(len(ids),64,4,device='cuda:0',generator=generator)*2-1
                        proposal[:,0]=0
                        proposal[:,1]=previous_action
                        for joint in range(4):
                            proposal[:,2+2*joint]=0
                            proposal[:,2+2*joint,joint]=.6
                            proposal[:,3+2*joint]=0
                            proposal[:,3+2*joint,joint]=-.6
                    seq=proposal[:,:,None].expand(-1,-1,5,-1).reshape(-1,5,4)
                    future,contact,_=model.predict(belief[:,None].expand(-1,64,-1).reshape(-1,128),seq,5)
                    score=rotation_error(future,goal[:,None].expand(-1,64,-1).reshape(-1,3))+5*torch.sigmoid(-contact)
                    if a.planner=='library':
                        ids_best=score.reshape(len(ids),64).argmin(1)
                        mean=proposal[torch.arange(len(ids),device='cuda:0'),ids_best]
                        break
                    elite_ids=score.reshape(len(ids),64).topk(8,largest=False).indices
                    elite=proposal.gather(1,elite_ids[:,:,None].expand(-1,-1,4))
                    mean=elite.mean(1)
                    std=elite.std(1).clamp_min(.05)
                previous_action=mean
                for _ in range(5):
                    observed=env.step(mean)
                    force_history.append(observed.cpu().numpy().copy())
                    b,hidden=observe(observed,mean)
                    belief=b[:,0]
                    state=env.score_state()['state'].cpu().numpy().copy()
                    dropped|=np.linalg.norm(state[:,:3]-initial[:,:3],axis=1)>=env.cfg['drop_distance']
                    states.append(state)
                    actions.append(mean.cpu().numpy().copy())
                    estimates.append(model.current(belief).cpu().numpy()*30)
            errors=angular_error(state[:,3:7],target)
            success=(errors<=5)&~dropped
            row=dict(goal_degrees=angle,success_rate=float(success.mean()),error_degrees=float(errors.mean()),
                drop_rate=float(dropped.mean()),episodes=[dict(grasp_id=int(g),success=bool(s),error_degrees=float(e),dropped=bool(d))
                for g,s,e,d in zip(ids,success,errors,dropped)])
            rows.append(row)
            print(json.dumps({k:v for k,v in row.items() if k!='episodes'}),flush=True)
            trajectories[f'{angle}__initial']=initial
            trajectories[f'{angle}__goal']=target
            trajectories[f'{angle}__states']=np.asarray(states)
            trajectories[f'{angle}__actions']=np.asarray(actions)
            trajectories[f'{angle}__estimated_rotvec']=np.asarray(estimates)
            trajectories[f'{angle}__forces']=np.asarray(force_history)
            (a.output/'partial.json').write_text(json.dumps(rows,indent=2)+'\n')
    np.savez_compressed(a.output/'trajectories.npz',grasp_id=ids,**trajectories)
    (a.output/'results.json').write_text(json.dumps(dict(rows=rows,split=a.split,checkpoint=str(a.checkpoint),
        tactile_only=True,pose_supervised_training=True,goal_magnitude_input=True,steps=50,
        unique_grasps=sorted(set(ids.tolist())),planner=a.planner),indent=2)+'\n')
    env.close()
except BaseException:
    import traceback
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
