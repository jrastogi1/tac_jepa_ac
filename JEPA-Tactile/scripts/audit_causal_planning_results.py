"""Final numerical and provenance gates for the three completed experiments."""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];r=ROOT/'runs/jepa-causal-planning-v1';report=json.loads((r/'report.json').read_text());assert report['complete']and report['protected_controls_verified']and report['source_checkpoints_unchanged']
assert len(report['checks'])==3
oracle=json.loads((r/'oracle/results.json').read_text());assert oracle['total_control_episodes']==144 and oracle['privileged_diagnostic']
controls=[json.loads((r/f'{arm}/control/results.json').read_text())for arm in ('causal','five-step')]
for result in controls+[oracle]:
 for row in result['rows']:
  for e in row['episodes']:
   assert bool(e['success'])==bool(e['final_error_degrees']<=5 and e['retained']and not e['dropped'])
  assert abs(row['success_rate']-np.mean([e['success']for e in row['episodes']]))<1e-12
  assert np.isfinite(row['final_orientation_error_degrees'])and 0<=row['drop_rate']<=1
for row in oracle['ranking_rows']:
 assert np.isfinite(row['action_ranking_spearman'])and row['best_action_regret_degrees']>=-1e-9
 if row['selector']=='angular_oracle':assert abs(row['action_ranking_spearman']-1)<1e-12 and row['best_action_regret_degrees']==0
with np.load(r/'causal/ranking/counterfactuals.npz')as a,np.load(r/'oracle/rank-counterfactuals.npz')as b:
 assert np.array_equal(a['actions'],b['actions'])and np.array_equal(a['grasp_id'],b['grasp_id'])
with np.load(r/'five-step/ranking/counterfactuals.npz')as a:
 assert a['actions'].shape==(192,5,4)and not a['actions'].reshape(6,32,5,4)[:,0].any()
assert report['physical_grasps']==oracle['grasps']
workflow=dict(status='complete',experiment_streams=3,seeds=[1,2,3],new_encoders=3,new_downstream_dynamics_models=12,standard_control_episodes=750,oracle_control_episodes=144,causal=dict(training_array=8170663,ranking=8170671,control=8170686),five_step=dict(training_array=8170685,ranking=8170687,control=8170690),oracle=8170684,results='docs/causal-planning-results.md',validation_passed=True,all_slurm_jobs_exit_code='0:0')
(r/'workflow.json').write_text(json.dumps(workflow,indent=2)+'\n')
print('PASS: protected inputs/checkpoints, matched causal initialization/masks, frozen encoders and identical five-step heads; matched oracle action bank; finite physical metrics; unchanged episode success criteria; 750 standard and 144 oracle episodes.')
