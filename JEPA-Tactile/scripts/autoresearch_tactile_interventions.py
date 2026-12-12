"""Matched continuous policy evaluation with tactile-feedback interventions."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--checkpoint',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--repeats',type=int,default=3)
p.add_argument('--matched-reset',action='store_true')
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False)
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},experience=str(ROOT/'configs/physics-headless.kit'))
try:
    import numpy as np
    import torch
    from jepa_tactile.reorientation.env import ReorientationEnv
    from jepa_tactile.reorientation.progress import restore_causal
    from jepa_tactile.reorientation.tactile_ppo import load_actor,goal_quaternion,quaternion_error
    actor,settings=load_actor(a.checkpoint,'cuda:0')
    torch.set_num_threads(2)
    protocol=json.loads((ROOT/'runs/reorientation-progress-v1/protocol.json').read_text())
    grasps=protocol['grasp_groups']['validation']
    ids=np.repeat(grasps,4*a.repeats)
    angles=np.tile(np.repeat([15.,-15.,30.,-30.],a.repeats),len(grasps))
    donors=(np.arange(len(ids))+4*a.repeats)%len(ids)
    assert np.all(ids[donors]!=ids) and np.array_equal(angles[donors],angles)
    bank=torch.load(ROOT/'runs/reorientation-bootstrap-v2/stable-grasps.pt',map_location='cuda:0',weights_only=False)
    env=ReorientationEnv(len(ids),config=settings['physics'])
    goal=torch.zeros(len(ids),3,device='cuda:0')
    goal[:,1]=torch.as_tensor(angles/30,device='cuda:0',dtype=torch.float32)
    rows=[]
    if a.matched_reset:
        env.restore(bank,ids)
        canonical={key:value.clone() for key,value in env.snapshot().items()}
        torch.save({key:value.cpu() for key,value in canonical.items()},a.output/'canonical-states.pt')
    with torch.no_grad():
        for mode in (('normal','zero','frozen','shuffle','normal_repeat') if a.matched_reset else ('normal','zero','frozen','shuffle')):
            if a.matched_reset:
                restore_causal(env,canonical,np.arange(len(ids)))
                torch.testing.assert_close(env.score_state()['state'],canonical['object_state'],atol=3e-5,rtol=1e-5)
            else:
                env.restore(bank,ids)
            initial=env.score_state()['state'].clone()
            target=goal_quaternion(initial[:,3:7],goal)
            frozen=env.observe().clone()
            hidden=None
            previous=torch.zeros(len(ids),4,device='cuda:0')
            dropped=torch.zeros(len(ids),dtype=torch.bool,device='cuda:0')
            states=[]
            actions=[]
            forces=[frozen.cpu().numpy()]
            for step in range(50):
                observation=env.observe()
                if mode=='zero': observation=torch.zeros_like(observation)
                elif mode=='frozen': observation=frozen
                elif mode=='shuffle': observation=observation[donors]
                mean,hidden=actor(observation[:,None],previous[:,None],goal[:,None],hidden)
                if step%settings.get('decision_interval',1)==0:
                    previous=mean[:,0]
                observed=env.step(previous)
                state=env.score_state()['state'].clone()
                dropped|=(state[:,:3]-initial[:,:3]).norm(dim=-1)>=.1
                states.append(state.cpu().numpy())
                actions.append(previous.cpu().numpy())
                forces.append(observed.cpu().numpy())
            error=quaternion_error(state[:,3:7],target)
            success=(error<=5)&~dropped
            per_goal=[]
            for angle in (15.,-15.,30.,-30.):
                select=torch.as_tensor(angles==angle,device='cuda:0')
                per_goal.append(dict(goal_degrees=angle,success=float(success[select].float().mean()),
                    error=float(error[select].mean()),drops=float(dropped[select].float().mean())))
            rows.append(dict(mode=mode,success=float(success.float().mean()),goals=per_goal))
            np.savez_compressed(a.output/f'{mode}.npz',initial=initial.cpu().numpy(),goal=target.cpu().numpy(),
                states=np.asarray(states),actions=np.asarray(actions),forces=np.asarray(forces),grasp_id=ids,angles=angles)
            print(json.dumps(rows[-1]),flush=True)
    (a.output/'results.json').write_text(json.dumps(dict(rows=rows,checkpoint=str(a.checkpoint),
        checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),split='validation',
        reset_mode='Identical measured state/history snapshots; zero warmup with corrected causal restoration' if a.matched_reset else 'Independent ten-step warmup at each condition',
        repeats=a.repeats,unique_grasps=grasps,shuffle_donors=donors.tolist(),
        interpretation='Zero/frozen inputs are interventions outside the natural distribution. Shuffle exchanges measured histories across different grasps with matched goal/repeat. '
        'These diagnose sensor dependence; they do not prove observability or cross-task generalization. PhysX reset caches are not bitwise restored.'),indent=2)+'\n')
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
