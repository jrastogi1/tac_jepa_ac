"""Summarize all matched horizons, risk ablations, backbones and physical oracles."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));from jepa_tactile.reorientation.progress_paths import progress_run
from jepa_tactile.reorientation.progress_statistics import mean_sd,paired_episodes
r=progress_run(ROOT);rows=[]
for h in (1,3,5):
 for prefix in ('control','control-extra'):rows+=json.loads((r/f'{prefix}-h{h}/results.json').read_text())['rows']
keys=sorted({(x['horizon'],x['method'],x['risk_weight'])for x in rows});table={};mapping={}
for h,method,risk in keys:
 rr=[x for x in rows if(x['horizon'],x['method'],x['risk_weight'])==(h,method,risk)];key=f'{method}__h{h}__risk{risk}';mapping[key]=rr;table[key]={f:mean_sd([x[f]for x in rr])for f in ('success_rate','final_orientation_error_degrees','drop_rate','actual_goal_progress_degrees')}
comparisons={};baseline=mapping['baseline__h1__risk0.0']
for key,rr in mapping.items():
 if key!='baseline__h1__risk0.0':comparisons[key+' minus legacy']=paired_episodes(rr,baseline)
for h in (1,3,5):
 for risk in (0.,5.):
  new=f'action-k1--current__h{h}__risk{risk}'
  for old in (f'mae--current__h{h}__risk{risk}',f'raw--current__h{h}__risk{risk}',f'random--current__h{h}__risk{risk}',f'jepa--current__h{h}__risk{risk}',f'action-k1--memory-full__h{h}__risk{risk}'):
   comparisons[new+' minus '+old]=paired_episodes(mapping[new],mapping[old])
  if risk==0:comparisons[new+f' minus action-only--current__h{h}__risk0.0']=paired_episodes(mapping[new],mapping[f'action-only--current__h{h}__risk0.0'])
 for method in ('action-k1--current','mae--current','raw--current','jepa--current','random--current','action-k1--memory-full'):
  comparisons[f'{method}__h{h}__risk5.0 minus risk0.0']=paired_episodes(mapping[f'{method}__h{h}__risk5.0'],mapping[f'{method}__h{h}__risk0.0'])
for method in ('action-k1--current','mae--current','raw--current','jepa--current','random--current','action-k1--memory-full'):
 for risk in (0.,5.):
  for horizon in (3,5):comparisons[f'{method}__h{horizon}__risk{risk} minus h1']=paired_episodes(mapping[f'{method}__h{horizon}__risk{risk}'],mapping[f'{method}__h1__risk{risk}'])
oracle=json.loads((r/'oracles/results.json').read_text());otable={}
for h,mode in sorted({(x['horizon'],x['mode'])for x in oracle['rows']}):
 rr=[x for x in oracle['rows']if x['horizon']==h and x['mode']==mode];otable[f'{mode}__h{h}']={f:mean_sd([x[f]for x in rr])for f in ('success_rate','final_orientation_error_degrees','drop_rate','actual_goal_progress_degrees')}
report=dict(results=table,paired_differences=comparisons,oracle_results=otable,independent_physical_grasps=6,episodes_per_model=50,ordinary_control_episodes=sum(len(x['episodes'])for x in rows),oracle_episodes=sum(len(x['episodes'])for x in oracle['rows']),uncertainty='10,000 paired crossed resamples over three training seeds and six matched grasp clusters; episode repeats stay inside their grasp cluster. Exploratory intervals, no multiplicity correction.',oracle_caveat=oracle['caveat'])
(r/'control-summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(ordinary_episodes=report['ordinary_control_episodes'],oracle_results=otable,primary_h5_comparisons={k:v for k,v in comparisons.items()if k.startswith('action-k1--current__h5__risk5.0')}),indent=2))
