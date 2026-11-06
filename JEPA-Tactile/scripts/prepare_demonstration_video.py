"""Reconstruct render poses from a saved successful can transport demonstration.

This is an offline visualization of recorded data, not a new physics rollout.
Object and palm poses are measured; other links use pinned robot forward kinematics.
"""
import argparse,json,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdPhysics
from jepa_tactile.layout import XelaLayout
from jepa_tactile.manipulation import ArmKinematics
from jepa_tactile.usd_scene import render_only
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('sample',type=Path);p.add_argument('--name',default='successful-can-demonstration');a=p.parse_args()
z=np.load(a.sample,allow_pickle=False);meta=json.loads(str(z['metadata']))
if not meta.get('task_success'):raise ValueError('Select an accepted successful transport demonstration')
cfg=json.loads((a.sample.parent.parent/'config.json').read_text())['environment']
proprio=z['proprio'];objects=z['object_states'];assert len(proprio)==len(objects)==len(z['actions'])+1
stage=Usd.Stage.Open(str(ROOT/'assets/generated/grasp-transport-scene.usd'))
bodies={p.GetName():str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
layout=XelaLayout();kin=ArmKinematics();names=['base_link']+[j['child'] for j in kin.metadata['arm_joints']]+['palm_link']+[f'link_{i}'for i in range(16)]+['Object','Table']
def transform(state):
 t=np.eye(4);t[:3,:3]=Rotation.from_quat(np.asarray(state)[[4,5,6,3]]).as_matrix();t[:3,3]=state[:3];return t
def pose(t):
 q=Rotation.from_matrix(t[:3,:3]).as_quat();return np.r_[t[:3,3],q[[3,0,1,2]]]
frames=[];errors=[]
for obs,obj in zip(proprio,objects):
 t=transform(z['pregrasp_robot_root_state']);current={'base_link':t.copy()}
 for angle,j in zip(obs[:6],kin.metadata['arm_joints']):
  r=np.eye(4);r[:3,:3]=Rotation.from_rotvec(np.eye(3)['XYZ'.index(j['axis'])]*angle).as_matrix()
  t=t@np.asarray(j['parent_from_joint'])@r@np.linalg.inv(j['child_from_joint']);current[j['child']]=t.copy()
 palm=transform(obs[44:57]);errors.append(float(np.linalg.norm((t@np.asarray(kin.metadata['mount_wrist_from_palm']))[:3,3]-palm[:3,3])))
 current['palm_link']=palm;fk=layout.fk(obs[6:22])
 for i in range(16):current[f'link_{i}']=palm@fk[f'link_{i}']
 current['Object']=transform(obj);current['Table']=transform(z['pregrasp_table_root_state'])
 frames.append([pose(current[n])for n in names])
assert max(errors)<.002,('FK differs from recorded palm',max(errors))
render_only(stage);stage.Export(str(ROOT/f'assets/generated/{a.name}-display.usd'))
phases=np.array(['pregrasp']+meta['phases']);fps=1/(cfg['physics_dt']*cfg['decimation'])
np.savez_compressed(ROOT/f'logs/{a.name}-trajectory.npz',paths=np.array([bodies[n]for n in names]),poses=np.asarray(frames),time_s=np.arange(len(frames))/fps,object_position=objects[:,:3],phase=phases,fps=fps)
report=dict(success=True,environment_config=cfg,goal=cfg['goal_position'],video_label='Saved can expert demonstration',source=str(a.sample),source_sha256=hashlib.sha256(a.sample.read_bytes()).hexdigest(),visualization='Recorded object/palm poses and joint FK; no new physics simulation',max_fk_palm_error_m=max(errors),scope='Privileged pregrasp initialization, closing, lift and transport while held; no search or released placement')
(ROOT/f'logs/{a.name}.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(frames=len(frames),fps=fps,report=report),indent=2))
