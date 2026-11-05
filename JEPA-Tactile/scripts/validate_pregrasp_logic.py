"""CPU tests of opposing contact and sustained-lift data acceptance."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from jepa_tactile.pregrasp import opposing_contact,accepted,candidate
f=np.zeros((17,3));f[1]=[1,0,0];f[13]=[-1,0,0]
assert opposing_contact(f)[0]
f[13]=[1,0,0];assert not opposing_contact(f)[0]
f[:]=0;f[0]=[1,0,0];f[13]=[-1,0,0];assert not opposing_contact(f)[0]
assert accepted([.05]*5,[True]*5,[.01]*5)
assert not accepted([.05]*4+[.01],[True]*5,[.01]*5)
assert not accepted([.05]*5,[True]*4+[False],[.01]*5)
assert not accepted([.05]*5,[True]*5,[.04]*5)
c=candidate(np.random.default_rng(0),0,.034);c['id']='anchor'
perturbed=candidate(np.random.default_rng(1),0,.034,c)
assert perturbed['parent']=='anchor' and np.linalg.norm(perturbed['offset']-c['offset'])<.02
print('PASS: contact opposition/palm exclusion, sustained lift, drift rejection, candidate perturbations')
from jepa_tactile.layout import XelaLayout
from jepa_tactile.manipulation import ArmKinematics
from jepa_tactile.pregrasp import pose,plan_lift,fit_hand_to_cylinder
layout=XelaLayout()
joints={j.get('name'):j for j in layout.urdf.findall('joint')}
bounds=np.array([[float(joints[f'joint_{i}'].find('limit').get(k))for k in ('lower','upper')]for i in range(16)])
seed=np.array([0,.7,.9,.8]*3+[.68,.76,.72,1.22])
center=np.array([.089,.045,.015])
q=fit_hand_to_cylinder(layout,seed,center,[1,0,0],.034,bounds)
assert np.isfinite(q).all() and (q>=bounds[:,0]).all() and (q<=bounds[:,1]).all()
p=next(p for p in layout.patches if p.body=='link_15'and 'aftc'in p.name)
t=layout.fk(q)[p.body];tip=t[:3,:3]@p.positions_body.mean(0)+t[:3,3]
assert np.linalg.norm((tip-center)[1:])<.034
kin=ArmKinematics();target=pose([.516,.037,.795],[0,90,0])
path=plan_lift(kin,target,kin.metadata['initial_arm_joint_positions'],np.tile([-2*np.pi,2*np.pi],(6,1)),0.,.06)
assert abs(np.diff(path,axis=0)).max()<.3
for i,q in enumerate(path):
 xyz=kin.palm(q,0.)[:3,3]
 assert np.linalg.norm(xyz-(target[:3,3]+[0,0,.06*i/(len(path)-1)]))<.002
print('PASS: bounded cylinder-pad fitting and continuous verified IK lift path')
