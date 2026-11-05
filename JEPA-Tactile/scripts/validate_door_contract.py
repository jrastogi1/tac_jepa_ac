"""CPU checks of published thresholds, staged rewards, latch and SDF topology."""
import json,sys
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from jepa_tactile.door import DoorConfig,DoorLatch,DoorEvaluator,PaperDoorReward
c=DoorConfig.load(root/'configs/door-xela.json');l=DoorLatch(c);e=DoorEvaluator(c)
assert np.isclose(c.control_dt,.1) and c.spawn_half_range==[.55,.20]
assert not l.update(np.deg2rad(59),0)
assert l.update(np.deg2rad(61),0)
assert l.update(0,np.deg2rad(10))
assert not l.update(0,0)
assert not e.update(0,np.deg2rad(60))['success'],'Opening without prior handle turn counted'
assert not e.update(np.deg2rad(61),0)['success']
assert e.update(0,np.deg2rad(51))['success']
e.reset();assert not e.rotated and not e.success
r=PaperDoorReward(c);tips=np.zeros((4,3));pos=np.array([.5,0,.5]);r.reset(tips,pos)
_,terms=r.update(tips,pos,0,1.,np.zeros(22),False,False)
assert terms['door_progress']==0 and terms['rotated_bonus']==0
_,terms=r.update(tips,pos,1.1,1.,np.zeros(22),True,True)
assert terms['rotated_bonus']==1 and terms['opened_bonus']==1
_,terms=r.update(tips,pos,1.1,1.,np.zeros(22),True,True)
assert terms['rotated_bonus']==0 and terms['opened_bonus']==0
s=Usd.Stage.Open(str(root/'assets/generated/dextouch-door.usda'))
assert len([p for p in s.Traverse()if p.HasAPI(UsdPhysics.ArticulationRootAPI)])==1
assert len([p for p in s.Traverse()if p.IsA(UsdPhysics.RevoluteJoint)])==2
meshes=[]
for p in s.Traverse():
    if not p.IsA(UsdGeom.Mesh):continue
    m=UsdGeom.Mesh(p);v=np.array(m.GetPointsAttr().Get());f=np.array(m.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
    edge=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1)
    assert (np.unique(edge,axis=0,return_counts=True)[1]==2).all()
    assert UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get()=='sdf'
    meshes.append(str(p.GetPath()))
assert len(meshes)==3
report={'status':'passed','published_thresholds_degrees':[60,50],'random_half_ranges_m':c.spawn_half_range,
        'closed_sdf_meshes':meshes,'passive_joints':2,'reward_and_reset_semantics':'passed'}
(root/'logs/door-contract-validation.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
