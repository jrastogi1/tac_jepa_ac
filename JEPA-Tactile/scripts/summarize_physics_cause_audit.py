"""Rescore frozen audit rollouts and summarize crossed effects and rule-outs."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--root',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
def load(path):return json.loads(path.read_text())
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
summary=dict(training=False,checkpoints_unchanged={},policy_matrix={},variants={},matched_dynamics={})
for name in ['old-policy.pt','native-policy.pt','native-fork-policy.pt']:
 summary['checkpoints_unchanged'][name]=digest(a.root/'inputs'/name)
for name,folder in [('Isaac Lab','lab-policies'),('Isaac Gym','gym-v2')]:
 rows=load(a.root/folder/'policy-results.json')['rows']
 with np.load(a.root/folder/'policies.npz') as f:
  current=Rotation.from_quat(f['states'][:,-1,3:7][:,[1,2,3,0]])
  goal=Rotation.from_quat(f['target'][:,[1,2,3,0]])
  error=np.degrees((current.inv()*goal).magnitude())
  dropped=(np.linalg.norm(f['states'][:,:,:3]-f['initial'][:,None,:3],axis=-1)>=.1).any(1)
  assert np.array_equal(dropped,f['dropped'])
  assert np.array_equal((error<=5)&~dropped,f['success'])
 for policy in ['old','native','native-fork']:
  summary['policy_matrix'].setdefault(policy,{})[name]={bank:dict(mean_success=float(np.mean([r['success'] for r in rows if r['policy']==policy and r['bank']==bank])),
      repeats=[r['success'] for r in rows if r['policy']==policy and r['bank']==bank]) for bank in ['old','native']}
summary['independent_scipy_scoring_passed']=True
old_props=load(a.root/'lab-mechanics/runtime-properties.json')
old_matrix=np.array(old_props['canonical_joint_mass_matrix'])
for name in ['mechanics-baseline','resolved-mass','body-frame-inertia','exclude-adjacent','zero-joint-friction']:
 folder=a.root/name
 if not (folder/'completion.json').exists():continue
 props=load(folder/'runtime-properties.json');rows=load(folder/'policy-results.json')['rows']
 item=dict(mean_success={policy:{bank:float(np.mean([r['success'] for r in rows if r['policy']==policy and r['bank']==bank])) for bank in ['old','native']} for policy in ['old','native','native-fork']})
 if 'canonical_joint_mass_matrix' in props:
  m=np.array(props['canonical_joint_mass_matrix'])
  item['generalized_mass_matrix_relative_error']=float(np.linalg.norm(m-old_matrix)/np.linalg.norm(old_matrix))
  item['unloaded_joint_configuration_max_error']=float(np.max(np.abs(np.array(props['mechanics_joint_pos'])-old_props['mechanics_joint_pos'])))
 ni=[props['body_names'].index(n) for n in old_props['body_names']]
 item['max_link_frame_position_difference_m']=float(np.linalg.norm(np.array(props['link_positions'])[ni]-old_props['link_positions'],axis=-1).max())
 item['contact_probe']=props.get('self_contact_probe')
 summary['variants'][name]=item
with np.load(a.root/'lab/open-loop.npz') as f:o={k:f[k] for k in f.files}
with np.load(a.root/'gym-v2/open-loop.npz') as f:n={k:f[k] for k in f.files}
for key in ['bank','grasp_id','warmup','recipe','actions']:assert np.array_equal(o[key],n[key])
mask=(o['warmup']==0)&(o['bank']!='free')
summary['matched_dynamics']['initial_state_max_error']=float(np.abs(o['states'][mask,0]-n['states'][mask,0]).max())
summary['matched_dynamics']['initial_joint_max_error']=float(np.abs(o['joints'][mask,0]-n['joints'][mask,0]).max())
for bank in ['old','native']:
 item={}
 for warmup in [0,10]:
  mask=(o['bank']==bank)&(o['warmup']==warmup)
  rot=Rotation.from_quat(o['states'][mask,-1,3:7][:,[1,2,3,0]]).inv()*Rotation.from_quat(n['states'][mask,-1,3:7][:,[1,2,3,0]])
  q=np.degrees(rot.magnitude())
  initrot=Rotation.from_quat(o['states'][mask,0,3:7][:,[1,2,3,0]]).inv()*Rotation.from_quat(n['states'][mask,0,3:7][:,[1,2,3,0]])
  item[str(warmup)]=dict(episodes=int(mask.sum()),final_orientation_difference_degrees_quantiles=np.quantile(q,[.5,.95,1]).tolist(),
      final_position_difference_m_quantiles=np.quantile(np.linalg.norm(o['states'][mask,-1,:3]-n['states'][mask,-1,:3],axis=-1),[.5,.95,1]).tolist(),
      initial_orientation_difference_degrees_quantiles=np.quantile(np.degrees(initrot.magnitude()),[.5,.95,1]).tolist(),
      initial_joint_max_difference=float(np.abs(o['joints'][mask,0]-n['joints'][mask,0]).max()))
 summary['matched_dynamics'][bank]=item
old_policy=summary['policy_matrix']['old']
summary['controlled_effects_percentage_points']=dict(
 bank_change_in_original_engine=100*(old_policy['Isaac Lab']['old']['mean_success']-old_policy['Isaac Lab']['native']['mean_success']),
 engine_change_on_original_bank=100*(old_policy['Isaac Lab']['old']['mean_success']-old_policy['Isaac Gym']['old']['mean_success']),
 engine_and_bank_change=100*(old_policy['Isaac Lab']['old']['mean_success']-old_policy['Isaac Gym']['native']['mean_success']))
summary['limitations']='Validation only; one training seed; two physical repeats; finite grasp cohorts; effects interact and are not additive; no test-based model selection or retraining.'
a.output.write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({k:summary[k] for k in ['policy_matrix','variants','matched_dynamics','controlled_effects_percentage_points']},indent=2))
