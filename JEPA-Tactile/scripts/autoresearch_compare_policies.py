"""Compare frozen policies on the same measured validation resets, without branches."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--manifest',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
manifest=json.loads(a.manifest.read_text())
a.output.mkdir(parents=True,exist_ok=False)
(a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
(a.output/'source.py').write_text(Path(__file__).read_text())
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},experience=str(ROOT/'configs/physics-headless.kit'))
try:
    import numpy as np
    import torch
    from jepa_tactile.reorientation.env import ReorientationEnv
    from jepa_tactile.reorientation.progress import restore_causal
    from jepa_tactile.reorientation.tactile_ppo import load_actor,goal_quaternion,quaternion_error
    torch.set_num_threads(2)
    torch.manual_seed(manifest['seed'])
    protocol=json.loads((ROOT/'runs/reorientation-progress-v1/protocol.json').read_text())
    grasps=protocol['grasp_groups']['validation']
    repeats=manifest['repeats']
    ids=np.repeat(grasps,4*repeats)
    angles=np.tile(np.repeat([15.,-15.,30.,-30.],repeats),len(grasps))
    _,settings=load_actor(ROOT/manifest['policies'][0]['checkpoint'],'cuda:0')
    env=ReorientationEnv(len(ids),config=settings['physics'])
    bank=torch.load(ROOT/'runs/reorientation-bootstrap-v2/stable-grasps.pt',map_location='cuda:0',weights_only=False)
    env.restore(bank,ids)
    canonical={key:value.clone() for key,value in env.snapshot().items()}
    torch.save({key:value.cpu() for key,value in canonical.items()},a.output/'canonical-states.pt')
    requested=torch.zeros(len(ids),3,device='cuda:0')
    requested[:,1]=torch.as_tensor(angles/30,device='cuda:0',dtype=torch.float32)
    rows=[]
    with torch.no_grad():
        for entry in manifest['policies']:
            path=ROOT/entry['checkpoint']
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            actor,current_settings=load_actor(path,'cuda:0')
            assert current_settings['physics']==settings['physics']
            assert current_settings['decision_interval']==settings['decision_interval']
            restore_causal(env,canonical,np.arange(len(ids)))
            initial=env.score_state()['state'].clone()
            torch.testing.assert_close(initial,canonical['object_state'],atol=3e-5,rtol=1e-5)
            target=goal_quaternion(initial[:,3:7],requested)
            hidden=None
            previous=torch.zeros(len(ids),4,device='cuda:0')
            states=[];actions=[];forces=[env.observe().cpu().numpy()]
            dropped=torch.zeros(len(ids),dtype=torch.bool,device='cuda:0')
            for step in range(50):
                mean,hidden=actor(env.observe()[:,None],previous[:,None],requested[:,None],hidden)
                if step%settings['decision_interval']==0:previous=mean[:,0]
                observed=env.step(previous)
                state=env.score_state()['state'].clone()
                dropped|=(state[:,:3]-initial[:,:3]).norm(dim=-1)>=.1
                states.append(state.cpu().numpy());actions.append(previous.cpu().numpy());forces.append(observed.cpu().numpy())
            error=quaternion_error(state[:,3:7],target)
            success=(error<=5)&~dropped
            row=dict(name=entry['name'],checkpoint=entry['checkpoint'],checkpoint_sha256=digest,
                success=float(success.float().mean()),error=float(error.mean()),drops=float(dropped.float().mean()),goals=[])
            for g in (15.,-15.,30.,-30.):
                selected=torch.as_tensor(angles==g,device='cuda:0')
                row['goals'].append(dict(goal_degrees=g,success=float(success[selected].float().mean()),
                    error=float(error[selected].mean()),drops=float(dropped[selected].float().mean())))
            np.savez_compressed(a.output/f'{entry["name"]}.npz',initial=initial.cpu().numpy(),goal=target.cpu().numpy(),
                states=np.asarray(states),actions=np.asarray(actions),forces=np.asarray(forces),grasp_id=ids,angles=angles)
            assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
            rows.append(row)
            print(json.dumps(row),flush=True)
    (a.output/'results.json').write_text(json.dumps(dict(rows=rows,split='validation',repeats=repeats,
        reset_mode='Identical measured state/history snapshots; no trajectory branches during execution',
        limitations='One training seed and ten reused validation grasp clusters. Physical caches are not bitwise restored; repeated reference estimates residual variation. Final checkpoints were predeclared for this comparison.'),indent=2)+'\n')
    env.close()
except BaseException:
    import traceback
    traceback.print_exc()
    sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
