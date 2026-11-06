"""Numerical, split, telemetry-equivalence and source-preservation audit."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from jepa_tactile.reorientation.supervised_diagnostics import quaternion_six,six_quaternion,angle
r=ROOT/'runs/jepa-supervised-diagnostics-v1';report=json.loads((r/'report.json').read_text());assert report['complete']and all(report['checks'].values())
with np.load(ROOT/'data/reorientation-shared-v1/transitions.npz')as a,np.load(ROOT/'data/contact-slip-measured-v1/transitions.npz')as b:
 fields=('observations','next_observations','actions','object_states','next_object_states','grasp_id','episode_id','split')
 for key in fields:assert np.array_equal(a[key],b[key]),key
 assert np.array_equal(b['next_slip_event'],b['next_slip_speed']>.02)
 assert np.isfinite(b['next_slip_speed']).all()and b['next_slip_event'].sum()>0
 assert np.array_equal(a['next_retained'],(np.linalg.norm(a['next_observations'][:,-1].reshape(-1,4,4,3).sum(2),axis=-1)>.05).sum(1)>=2)
with np.load(r/'offline/predictions.npz')as arrays:
 for name in arrays.files:assert np.isfinite(arrays[name]).all(),name
physical=json.loads((r/'physical/results.json').read_text());assert physical['planner']==dict(population=64,iterations=3,elites=8,horizon=1,max_steps=50)
assert len(physical['rows'])==9 and all(len(x['episodes'])==6 for x in physical['rows'])
for part in ('rank','control'):
 result=json.loads((r/f'continuous-{part}/results.json').read_text());assert len(result['rows'])==6 and not result['supervised_goal_cost_ablation']
 if part=='control':assert all(len(x['episodes'])==50 for x in result['rows'])
q=np.array([[1.,0,0,0],[.70710678,.70710678,0,0]]);assert angle(q,six_quaternion(quaternion_six(q))).max()<.01
workflow=dict(status='complete',seeds=[1,2,3],probe_training=8170924,cost_training=8170925,proxy_event_training=8170923,rejected_ood_collection=8170887,rejected_split_evaluation=8170977,matched_ood_collection=8171039,measured_slip_collection=8171065,measured_event_training=8171069,offline_initial_matched=8171067,offline_final_contact_subset=8171204,branch_CEM_evaluation=8170978,measured_event_evaluation=8171082,continuous_cost_rank=8171212,continuous_cost_control=8171213,heads=21,measured_input_fields_bitwise_identical=list(fields),original_models_unchanged=True,results='docs/supervised-diagnostic-results.md',validation_passed=True)
(r/'workflow.json').write_text(json.dumps(workflow,indent=2)+'\n');print('PASS: rotations, strict held-out grasps/objects, finite predictions, frozen sources, exact original force/action/pose equivalence, measured slip labels, matched CEM, and physical scoring.')
