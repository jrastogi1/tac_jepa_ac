"""CPU contract checks for temporal memory, causal teacher and collector outputs."""
import ast,sys,tempfile,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from jepa_tactile.learning.recurrent_bc import RecurrentPolicy,load
from jepa_tactile.learning.full_teacher import FullTeacher,fit_touch_footprint
from jepa_tactile.manipulation import GraspTransportConfig

torch.set_num_threads(2);torch.manual_seed(9)
bounds=np.array([[-3.,3.]]*22,dtype=np.float32)
model=RecurrentPolicy(bounds)
x=torch.randn(2,12,1176)*.1
with torch.no_grad():model.head.weight.normal_(std=.02)
whole,state=model(x)
hidden=None;outputs=[]
for t in range(12):
    out,hidden=model(x[:,t:t+1],hidden);outputs.append(out)
assert torch.allclose(whole,torch.cat(outputs,dim=1),atol=1e-6)
assert torch.allclose(state,hidden,atol=1e-6)
assert not torch.allclose(model(x[:,:1])[0],model(x[:,:1],state)[0])
assert torch.isfinite(whole).all() and whole.abs().max()<=1
# Search proposals must not depend on seed, hidden pose, reward or task diagnostics.
cfg=GraspTransportConfig.load(ROOT/'configs/full-demonstrations-pilot.json')
a=FullTeacher(bounds,cfg,[.03,.03,.05]);b=FullTeacher(bounds,cfg,[.03,.03,.05])
assert np.array_equal(a.cells,b.cells)
# Sensor hits and misses constrain a known-radius footprint without hidden pose.
map_xy=np.stack(np.meshgrid(np.linspace(.54,.66,17),np.linspace(-.06,.06,17)),axis=-1).reshape(-1,2)
known_center=np.array([.612,-.014]);inside=np.linalg.norm(map_xy-known_center,axis=1)<=.03
inferred=fit_touch_footprint(map_xy[inside],map_xy[~inside],.03,[.6,0.])
assert np.linalg.norm(inferred-known_center)<.003

# Contact inspection must be pure with respect to the localization history:
# logging/evaluation frequency must not change the teacher's action labels.
proprio=np.zeros(69,dtype=np.float32);proprio[47]=1;proprio[44:47]=[.48,-.07,.85]
empty={'proprioception':proprio,'tactile_force':np.zeros((368,3),dtype=np.float32)}
a.centers=[[.6,0.]]
a.contacts(empty);a.contacts(empty)
assert a.centers==[[.6,0.]]
# Multiple touches are required before committing a position estimate. The
# accumulated contact footprint has a known center and remains frozen during
# the subsequent robot approach, independently of later unrelated contacts.
a.phase='localize';a.act(empty,np.array(cfg.goal_position))
assert a.estimate is None and len(a.probe_targets)==9
assert a.localize_stage==0 and a.clear_height>proprio[46]
assert np.array_equal(a.probe_palm[:2],proprio[44:46])
angles=np.linspace(0,2*np.pi,16,endpoint=False)
a.probe_points=np.column_stack((.6+.03*np.cos(angles),.03*np.sin(angles),np.full(16,.75))).tolist()
a.positive_samples=np.asarray(a.probe_points)[:,:2].tolist()
a.negative_samples=[[.64,0.],[.56,0.],[.6,.04],[.6,-.04]]
a.probe_index=8;a.localize_stage=4
at_probe={k:v.copy() for k,v in empty.items()}
at_probe['proprioception'][44:47]=a.probe_targets[-1]
a.act(at_probe,np.array(cfg.goal_position))
assert np.allclose(a.estimate[:2],[.6,0.],atol=1e-6)
frozen=a.estimate.copy();target=a.localize_target.copy()
a.centers=[[.8,.1]];a.probe_points=[[.77,.1,.72]]
a.act(empty,np.array(cfg.goal_position))
assert np.array_equal(a.estimate,frozen) and np.array_equal(a.localize_target,target)
# A late supervision signal can reach the first observation through the GRU.
temporal=x[:1].clone().requires_grad_();late,_=model(temporal)
late[0,-1].square().sum().backward()
assert temporal.grad[0,0].abs().sum()>0

# A brief loss of thumb taxels during a supported lift must not open the
# hand. Only sustained loss of all tactile contact triggers recovery.
from scipy.spatial.transform import Rotation
lift_obs={'proprioception':np.zeros(69,dtype=np.float32),
          'tactile_force':np.zeros((368,3),dtype=np.float32)}
lift_obs['proprioception'][44:47]=[.55,-.05,.85]
quat=Rotation.from_euler('y',np.pi/2).as_quat()
lift_obs['proprioception'][47:51]=quat[[3,0,1,2]]
patch=next(p for p in b.layout.patches if p.body=='link_3')
lift_obs['tactile_force'][patch.start:patch.stop,2]=.2
b.phase='lift';b.age=20;b.grasp_palm=np.array([.55,-.05,.75]);b.lift_start=np.array([.55,-.05,.80])
b.act(lift_obs,np.array(cfg.goal_position));assert b.phase=='lift'
lift_obs['tactile_force'].fill(0)
for _ in range(4):b.act(lift_obs,np.array(cfg.goal_position))
assert b.phase=='lift'
b.act(lift_obs,np.array(cfg.goal_position));assert b.phase=='explore' and b.recoveries==1
source=ast.parse((ROOT/'jepa_tactile/learning/full_teacher.py').read_text())
assert not any(isinstance(n,ast.Attribute) and n.attr in ('object','root_pos_w','root_state_w','evaluator') for n in ast.walk(source))
with tempfile.TemporaryDirectory() as temporary:
    base=Path(temporary)
    path=base/'model.pt';torch.save(dict(policy=model.state_dict(),hidden=128),path)
    restored=load(path)
    assert torch.allclose(restored(x)[0],whole)
    # Exercise actual sequence trainer and validation split handling on fixture data.
    data=base/'fixture';(data/'accepted').mkdir(parents=True)
    for i,split in enumerate(('train','validation')):
        np.savez_compressed(data/'accepted'/f'{i}.npz',observations=x[0].numpy(),actions=whole[0].detach().numpy(),
                            phases=np.array(['explore']*6+['grasp']*6),bounds=bounds,
                            metadata=np.array(json.dumps(dict(split=split,success=True))))
    subprocess.run([sys.executable,str(ROOT/'scripts/train_recurrent_bc.py'),'--data',str(data),'--output',str(base/'run'),'--epochs','2','--updates','2','--window','4'],check=True)
    assert (base/'run/bc.pt').exists()
    subprocess.run([sys.executable,str(ROOT/'scripts/train_recurrent_bc.py'),'--data',str(data),
                    '--output',str(base/'warmstart'),'--epochs','1','--updates','1',
                    '--init-checkpoint',str(base/'run/bc.pt')],check=True)
    assert (base/'warmstart/bc.pt').exists()
print('PASS: streaming memory, reset, bounds, serialization, teacher isolation and sequence training; fixture data is not demonstrations')
