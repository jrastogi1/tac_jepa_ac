"""Validation-only model selection, paired ranking uncertainty and control decision gate."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));from jepa_tactile.reorientation.progress_paths import progress_run
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--phase',choices=['features','memory'],required=True);a=p.parse_args();r=progress_run(ROOT);evaluation=json.loads((r/f'evaluation-{a.phase}/results.json').read_text());rows=evaluation['rows'];relative=evaluation['relative_angle_rows'];SEEDS=[1,2,3];selected={}
for kind,form in sorted({(x['kind'],x['form'])for x in rows}):
 scores={}
 for objective in ('regression','regression-ranking'):
  candidates=[x for x in rows if x['domain']=='validation'and x['kind']==kind and x['form']==form and x['objective']==objective];scores[objective]=float(np.mean([x['spearman']for x in candidates]))
 objective=max(scores,key=scores.get);key=kind+'--'+form;selected[key]=dict(kind=kind,form=form,objective=objective,validation_spearman=scores[objective],validation_loss_comparison=scores,paths={str(s):str((r/f'models/seed-{s}/{kind}--{form}--{objective}/model.pt').relative_to(ROOT))for s in SEEDS},tactile_only=form!='proprio')

def ci(matrix):
 x=np.asarray(matrix,float);rng=np.random.default_rng(947);ss=rng.integers(len(x),size=(10000,len(x)));gg=rng.integers(x.shape[1],size=(10000,x.shape[1]));samples=x[ss[:,:,None],gg[:,None,:]].mean((1,2));return dict(difference=float(x.mean()),paired_95_interval=np.percentile(samples,[2.5,97.5]).tolist())
def ms(v):return dict(mean=float(np.mean(v)),seed_sd=float(np.std(v,ddof=1)))
tables={};effects={};angle_table={};grasp_count={}
for domain in ('validation','test','unseen-large','unseen-aspect'):
 tables[domain]={};effects[domain]={};angle_table[domain]={}
 for key,choice in selected.items():
  rr=[x for x in rows if x['domain']==domain and x['kind']==choice['kind']and x['form']==choice['form']and x['objective']==choice['objective']];tables[domain][key]={};effects[domain][key]={};grasp_count[domain]=len({x['grasp_id']for x in rr})
  aa=[x for x in relative if x['domain']==domain and x['kind']==choice['kind']and x['form']==choice['form']and x['objective']==choice['objective']];angle_table[domain][key]=ms([x['mean_absolute_error_degrees']for x in aa])
  for h in (1,3,5):
   hh=[x for x in rr if x['horizon']==h];values={}
   for field in ('spearman','regret_degrees','zero_regret_degrees','random_regret_degrees','utility_regret_degrees','selected_progress_degrees','selected_retained','noise_tolerant_top_accuracy','prediction_mae_degrees'):
    values[field]=ms([np.mean([x[field]for x in hh if x['seed']==s])for s in SEEDS])
   clear=[x['top_action_accuracy']for x in hh if x['top_action_accuracy']is not None];values['clearly_separated_top_accuracy']=float(np.mean(clear))if clear else None;values['clearly_separated_state_goal_pairs']=len(clear)//3;tables[domain][key][str(h)]=values
   grasps=sorted({x['grasp_id']for x in hh});effects[domain][key][str(h)]={}
   for name,field in [('zero','zero_regret_degrees'),('random','random_regret_degrees')]:
    matrix=[[np.mean([x[field]-x['regret_degrees']for x in hh if x['seed']==s and x['grasp_id']==g])for g in grasps]for s in SEEDS];effects[domain][key][str(h)][name+'_minus_model_regret']=ci(matrix)
   effects[domain][key][str(h)]['spearman_minus_constant']=ci([[np.mean([x['spearman']for x in hh if x['seed']==s and x['grasp_id']==g])for g in grasps]for s in SEEDS])
# Compare every selected formulation with state-blind action/goal prediction or
# with the current-tactile JEPA formulation using the same counterfactual rows.
paired={}
references=[]
if a.phase=='features':references=[('action-only--current',selected['action-only--current'])]
else:
 feature_selection=json.loads((r/'ranking-features.json').read_text())['selection'];feature_rows=json.loads((r/'evaluation-features/results.json').read_text())['rows'];rows+=feature_rows;references=[('action-k1--current',feature_selection['action-k1--current'])]
for key,choice in selected.items():
 for comparator,oldchoice in references:
  if key==comparator:continue
  pair={}
  for h in (1,3,5):
   n=[x for x in rows if x['domain']=='test'and x['kind']==choice['kind']and x['form']==choice['form']and x['objective']==choice['objective']and x['horizon']==h];old={(x['seed'],x['state'],x['goal_degrees']):x for x in rows if x['domain']=='test'and x['kind']==oldchoice['kind']and x['form']==oldchoice['form']and x['objective']==oldchoice['objective']and x['horizon']==h};gs=sorted({x['grasp_id']for x in n});pair[str(h)]={}
   for field in ('spearman','regret_degrees'):
    matrix=[[np.mean([x[field]-old[x['seed'],x['state'],x['goal_degrees']][field]for x in n if x['seed']==s and x['grasp_id']==g])for g in gs]for s in SEEDS];pair[str(h)][field]=ci(matrix)
  paired[key+' minus '+comparator]=pair
passed=[]
for key,choice in selected.items():
 if not choice['tactile_only']or choice['kind']=='action-only':continue
 for h in (1,3,5):
  e=effects['test'][key][str(h)];good=e['zero_minus_model_regret']['paired_95_interval'][0]>0 and e['random_minus_model_regret']['paired_95_interval'][0]>0 and e['spearman_minus_constant']['paired_95_interval'][0]>0
  if good:passed.append(dict(model=key,horizon=h))
report=dict(phase=a.phase,selection=selected,results=tables,paired_baseline_effects=effects,paired_formulation_effects=paired,relative_angle_results=angle_table,independent_test_grasps=grasp_count,control_gate=dict(passed=bool(passed),qualified=passed,criterion='Positive paired 95% lower bounds for regret improvement over both zero and random actions and Spearman over constant prediction, on nominal held-out grasps. Selection itself uses validation only.'),uncertainty='10,000 paired crossed resamples over three training seeds and independent grasp clusters; both signed goals and repeated prefix states remain within their grasp cluster. Exploratory intervals, no multiplicity correction.')
(r/f'ranking-{a.phase}.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(phase=a.phase,selection=selected,control_gate=report['control_gate'],test=tables['test'],relative_angle_test=angle_table['test']),indent=2))
