"""Separate fixed-subset pilot, paired demo-subset study, constant prior and corrections."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));from jepa_tactile.reorientation.progress_paths import progress_run
from jepa_tactile.reorientation.progress_statistics import mean_sd,paired_episodes
r=progress_run(ROOT);pilot=json.loads((r/'bc-control/results.json').read_text())['rows'];small=json.loads((r/'bc-subset-control/results.json').read_text())['rows'];full=max(x['demonstrations']for x in pilot);rows=small+[x for x in pilot if x['demonstrations']==full];corrected=json.loads((r/'bc-corrected-control/results.json').read_text())['rows'];constant=json.loads((r/'bc-constant-control/results.json').read_text())['rows'];table={};pilot_table={};mapping={};paired={};controls=[]
for h in (1,3,5):controls+=json.loads((r/f'control-h{h}/results.json').read_text())['rows']
for dataset,target in [(rows+constant,table),(pilot,pilot_table)]:
 for kind,budget in sorted({(x['kind'],x['demonstrations'])for x in dataset}):
  rr=[x for x in dataset if x['kind']==kind and x['demonstrations']==budget];key=f'{kind}__demos{budget}';target[key]={f:mean_sd([x[f]for x in rr])for f in ('success_rate','final_orientation_error_degrees','drop_rate','actual_goal_progress_degrees')}
  if target is table:mapping[key]=rr
corrected_table={}
for kind in ('action-k1','mae','raw'):
 rr=[x for x in corrected if x['kind']==kind];corrected_table[kind]={f:mean_sd([x[f]for x in rr])for f in ('success_rate','final_orientation_error_degrees','drop_rate','actual_goal_progress_degrees')};paired[kind+' corrected minus reference-only']=paired_episodes(rr,mapping[f'{kind}__demos{full}'])
 for h,risk in [(1,0.),(5,5.)]:
  progress=[x for x in controls if x['method']==kind+'--current'and x['horizon']==h and x['risk_weight']==risk];paired[kind+f' BC-full minus progress-h{h}-risk{risk}']=paired_episodes(mapping[f'{kind}__demos{full}'],progress)
for budget in sorted({x['demonstrations']for x in rows}):
 new=mapping[f'action-k1__demos{budget}']
 for kind in ('mae','raw','constant-action'):paired[f'action-k1 minus {kind}, demos {budget}']=paired_episodes(new,mapping[f'{kind}__demos{budget}'])
report=dict(results=table,pilot_fixed_subset_results=pilot_table,corrected_results=corrected_table,paired_differences=paired,reference_demonstrations=full,correction_states=corrected[0]['corrective_states'],sample_efficiency_protocol='Small budgets 4/8 use three seed-specific nested training-only subsets, shared across backbones. Full budget uses all 19 demonstrations and the original full-pool models. Fixed-subset pilot is preserved separately; its non-monotonic test curve triggered this exploratory subset-sensitivity check.',constant_baseline='Mean expert action from exactly the same training-demo subset, held fixed for all 50 steps; no tactile state or test labels. At full budget, seed labels are physical repeats.',correction_protocol='Predeclared seed-1 full-budget action-JEPA student visits training-grasp states; one-step measured angular teacher labels 76 states, changing 18 actions beyond the replay tolerance. Augmented training uses equal original/corrective minibatch halves and the same 2000 updates.',ordinary_control_episodes=sum(len(x['episodes'])for x in pilot+small+constant+corrected),limitations=['Only 19 unique training grasps have validated positive-goal reference demonstrations; no negative-goal demonstrations.','References are constant synergy commands; heterogeneous but successful teacher styles can make MSE imitation non-monotonic with demonstration count.','Progress models use counterfactual labels on 46 training grasps, whereas BC uses the restricted 19-grasp teacher pool; BC-versus-CEM is not an equal-label-budget algorithm comparison.','Three subset/training seeds and six held-out physical grasps provide limited precision.','Corrective labels optimize local angular outcomes, not certified full successful recovery trajectories.'])
(r/'bc-summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
