"""CPU checks of signed rotation, reset, published ranges and concave SDF mesh."""
import json,sys
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from jepa_tactile.valve import ValveConfig,ValveEvaluator,PaperValveReward
c=ValveConfig.load(root/'configs/valve-xela.json');e=ValveEvaluator(c)
assert c.spawn_half_range==[.3,.3] and np.isclose(c.control_dt,.1)
assert np.isclose(c.success_angle,np.deg2rad(135))
for start in (-3.,0.,3.):
    e.reset(start)
    for angle in np.linspace(start,start+2*np.pi,100):assert not e.update(angle)['success']
    assert np.isclose(e.clockwise,-2*np.pi)
    e.reset(start)
    for angle in np.linspace(start,start-np.deg2rad(134),100):assert not e.update(angle)['success']
    assert e.update(start-np.deg2rad(136))['success']
    e.reset(start)
    for angle in [start+.2,start,start+.2,start]*10:assert not e.update(angle)['success']
    assert abs(e.clockwise)<1e-12
# Wrapped readings must produce the same progress as a continuous joint.
e.reset(-3.)
for q in np.linspace(-3.,-3.-2*np.pi,200):e.update((q+np.pi)%(2*np.pi)-np.pi)
assert np.isclose(e.clockwise,2*np.pi) and e.success
e.reset(2.8);assert not e.success and e.clockwise==0
r=PaperValveReward(c);tips=np.zeros((4,3));center=np.ones(3);r.reset(tips,center)
for a,expected in [(0.,0.),(.2,.2),(.1,0.),(.2,0.),(.3,.1)]:
    _,terms=r.update(tips,center,a,np.zeros(22),False)
    assert np.isclose(terms['rotation_progress'],expected)
_,terms=r.update(tips,center,2.4,np.zeros(22),True);assert terms['success_bonus']==1
_,terms=r.update(tips,center,2.4,np.zeros(22),True);assert terms['success_bonus']==0
s=Usd.Stage.Open(str(root/'assets/generated/dextouch-valve.usda'))
j=UsdPhysics.RevoluteJoint(s.GetPrimAtPath('/Valve/valve_joint'))
assert j.GetAxisAttr().Get()=='Z'
assert np.isneginf(j.GetLowerLimitAttr().Get()) and np.isposinf(j.GetUpperLimitAttr().Get())
assert len([p for p in s.Traverse()if p.IsA(UsdPhysics.RevoluteJoint)])==1
for name in ('Handle','Mount'):
    p=s.GetPrimAtPath(f'/Valve/{name}/geometry');m=UsdGeom.Mesh(p)
    f=np.array(m.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
    edges=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1)
    assert (np.unique(edges,axis=0,return_counts=True)[1]==2).all()
    assert UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get()=='sdf'
    assert not m.GetPrim().GetAttribute('physxSDFMeshCollision:sdfResolution').Get()<128
report={'status':'passed','clockwise_success_degrees':135,'random_half_ranges_m':[.3,.3],
        'reset_relative_wrapped_rotation':'passed','reverse_and_oscillation_rejection':'passed',
        'reward_best_progress_and_bonus':'passed','closed_sdf_bodies':2,'continuous_joint':True}
(root/'logs/valve-contract-validation.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
