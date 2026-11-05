"""Audit completed reorientation experiments and generate figures and results."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--experiment',type=Path,default=ROOT/'runs/reorientation-v3');a=p.parse_args();root=a.experiment
KINDS=['raw','random','ae','mae','jepa','jepa_shuffled'];names=dict(raw='Raw tactile',random='Random encoder',ae='AE',mae='MAE',jepa='JEPA',jepa_shuffled='JEPA shuffled')
metrics=[json.loads(p.read_text())for p in sorted(root.glob('size-*/seed-*/*/metrics.json'))]
def read(stage):
 path=root/stage/'results.json';return json.loads(path.read_text())if path.exists()else None
stages={name:read(name)for name in ['ranking','control','generalization-size','generalization-friction','generalization-noise','generalization-missing','ranking-supervised-goal','control-supervised-goal']}
expected={'ranking':72,'control':72,'generalization-size':18,'generalization-friction':18,'generalization-noise':18,'generalization-missing':18,'ranking-supervised-goal':18,'control-supervised-goal':18}
complete=len(metrics)==72 and all(stages[k]and len(stages[k]['rows'])==n for k,n in expected.items())
baseline=read('physical-baselines')
audit=dict(models=len(metrics),expected_models=72,stage_rows={k:len(v['rows'])if v else 0 for k,v in stages.items()},complete=complete,encoder_ablation_matches=[])
for size in [2500,5000,10000,20000]:
 for seed in [1,2,3]:
  group=[m for m in metrics if m['training_transitions']==size and m['seed']==seed]
  if len(group)==6:
   hashes={m['initial_encoder_sha256']for m in group if m['kind']!='raw'};assert len(hashes)==1
   j=next(m for m in group if m['kind']=='jepa');s=next(m for m in group if m['kind']=='jepa_shuffled');assert j['encoder_sha256']==s['encoder_sha256']
   audit['encoder_ablation_matches'].append(dict(size=size,seed=seed,encoder_sha256=j['encoder_sha256']))
def aggregate(rows,field,size=20000):
 return {kind:dict(mean=float(np.mean(v)),seed_std=float(np.std(v,ddof=1))if len(v)>1 else 0.,seeds=len(v))for kind in KINDS if (v:=[r[field]for r in rows if r['kind']==kind and r['training_transitions']==size])}
summary={}
for stage,d in stages.items():
 if not d:continue
 fields=['action_ranking_spearman','best_action_regret_degrees','contact_retention_accuracy']if stage.startswith('ranking')else ['success_rate','final_orientation_error_degrees','drop_rate']
 summary[stage]={field:aggregate(d['rows'],field)for field in fields};summary[stage]['diagnostics']=d['diagnostics']
paired_domains={}
if stages['control']:
 for condition in ['generalization-size','generalization-friction','generalization-noise','generalization-missing']:
  if not stages[condition]:continue
  paired_domains[condition]=[]
  for row in stages[condition]['rows']:
   nominal=next(r for r in stages['control']['rows']if r['kind']==row['kind']and r['seed']==row['seed']and r['training_transitions']==20000)
   groups=sorted(set(e['grasp_id']for e in nominal['episodes'])&set(e['grasp_id']for e in row['episodes']))
   def rate(r):return float(np.mean([np.mean([e['success']for e in r['episodes']if e['grasp_id']==g])for g in groups]))
   b=rate(nominal);o=rate(row);paired_domains[condition].append(dict(kind=row['kind'],seed=row['seed'],common_grasps=groups,nominal_success=b,condition_success=o,difference=o-b))
# Paired hierarchical bootstrap: resample training seeds and grasp clusters,
# rather than pretending repeated episodes from one grasp are independent.
def control_difference(rows,other):
 groups={}
 for kind in ['jepa',other]:
  groups[kind]={r['seed']:{g:np.mean([e['success']for e in r['episodes']if e['grasp_id']==g])for g in set(e['grasp_id']for e in r['episodes'])}for r in rows if r['kind']==kind and r['training_transitions']==20000}
 seeds=sorted(set(groups['jepa'])&set(groups[other]));rng=np.random.default_rng(42);samples=[]
 if not seeds:return None
 for _ in range(3000):
  differences=[]
  for seed in rng.choice(seeds,size=len(seeds),replace=True):
   grasps=sorted(set(groups['jepa'][seed])&set(groups[other][seed]));selected=rng.choice(grasps,size=len(grasps),replace=True)
   differences.append(np.mean([groups['jepa'][seed][g]-groups[other][seed][g]for g in selected]))
  samples.append(np.mean(differences))
 return dict(mean_difference=float(np.mean(samples)),hierarchical_bootstrap_95_interval=np.percentile(samples,[2.5,97.5]).tolist(),seeds=len(seeds))
comparisons={}
if stages['control']:
 for other in ['ae','mae','raw','random','jepa_shuffled']:comparisons[other]=control_difference(stages['control']['rows'],other)
budget_path=root/'budget-audit.json'
budget_audit=json.loads(budget_path.read_text())if budget_path.exists()else None
if complete and root.name=='reorientation-v3':assert budget_audit and budget_audit['passed']
reuse_path=root/'reuse-manifest.json'
reuse=json.loads(reuse_path.read_text())if reuse_path.exists()else None
report=dict(reuse_provenance=reuse,interaction_budget_audit=budget_audit,generalization_matched_grasp_comparisons=paired_domains,physical_feasibility=baseline,source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()for p in [ROOT/'jepa_tactile/reorientation/env.py',ROOT/'jepa_tactile/reorientation/data.py',ROOT/'jepa_tactile/reorientation/models.py',ROOT/'jepa_tactile/reorientation/planner.py',ROOT/'scripts/reorientation_physics.py',ROOT/'scripts/reorientation_references.py',ROOT/'scripts/train_reorientation_models.py',ROOT/'scripts/train_reorientation_goal_heads.py',ROOT/'scripts/reorientation_evaluate.py',ROOT/'configs/reorientation-v1.json',ROOT/'configs/reorientation-assets.json']},audit=audit,results=summary,jepa_control_paired_comparisons=comparisons,training_compute=aggregate([dict(m,training_seconds=m['total_seconds'])for m in metrics],'training_seconds'),orientation_probe=aggregate(metrics,'orientation_probe_validation_error_degrees'),
 dataset=json.loads((ROOT/'data/reorientation-shared-v1/audit.json').read_text()),limitations=['Coarse 16-link resultant force observations, not calibrated Xela taxels.','Six independent nominal test grasps with repeated planner seeds; only three training seeds.','Counterfactual replay noise is measured; PhysX caches are not restored bitwise. Initial-pose replay differences reach about 3 degrees at the 95th percentile in the friction condition.','Size and friction tests require their own valid tactile goals, with only four and three common held-out grasps.','Learning budgets exclude shared stable-reset and tactile-goal-reference calibration.',
 'Smaller data budgets select whole episodes; each selected 50-step episode additionally supplies ten real warmup force frames.',
 'Primary control is unsupervised tactile-goal matching; supervised goal-cost results are a separate ablation.'])
(root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
figdir=root/'figures';figdir.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
for stage,field,ylabel,name in [('control','success_rate','Reorientation success','success-vs-data'),('ranking','best_action_regret_degrees','Best-action regret (degrees)','regret-vs-data')]:
 if not stages[stage]:continue
 fig,ax=plt.subplots(figsize=(7,4.5));sizes=[2500,5000,10000,20000]
 for kind in KINDS:
  means=[];sd=[]
  for size in sizes:
   vals=[r[field]for r in stages[stage]['rows']if r['kind']==kind and r['training_transitions']==size];means.append(np.mean(vals)if vals else np.nan);sd.append(np.std(vals,ddof=1)if len(vals)>1 else 0)
  means=np.array(means);sd=np.array(sd);line=ax.plot(sizes,means,'o-',label=names[kind])[0];ax.fill_between(sizes,means-sd,means+sd,alpha=.12,color=line.get_color())
 ax.set_xscale('log',base=2);ax.set_xticks(sizes,labels=['2.5k','5k','10k','20k']);ax.set_xlabel('Shared training transitions');ax.set_ylabel(ylabel);ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.2);ax.set_title('Mean ± SD across three training seeds')
 if field=='success_rate':
  upper=max(r[field]for r in stages[stage]['rows']);ax.set_ylim(0,min(1.,max(.1,upper+.05)));ax.yaxis.set_major_formatter(PercentFormatter(1))
 else:ax.axhline(stages[stage]['diagnostics']['zero_action_regret_degrees'],color='gray',linestyle='--',label='Hold still');ax.legend(fontsize=8,ncol=2)
 fig.tight_layout();fig.savefig(figdir/(name+'.png'),dpi=200);fig.savefig(figdir/(name+'.pdf'));plt.close(fig)
conds=[k for k in ['control','generalization-size','generalization-friction','generalization-noise','generalization-missing','control-supervised-goal']if stages[k]]
if conds:
 fig,ax=plt.subplots(figsize=(10,5));x=np.arange(len(conds));width=.12
 for i,kind in enumerate(KINDS):
  values=[summary[c]['success_rate'].get(kind,{}).get('mean',np.nan)for c in conds];sd=[summary[c]['success_rate'].get(kind,{}).get('seed_std',0)for c in conds];ax.bar(x+(i-2.5)*width,values,width,yerr=sd,label=names[kind],capsize=2)
 ax.set_xticks(x,labels=[c.replace('generalization-','').replace('control-supervised-goal','Supervised goal').replace('control','Nominal')for c in conds]);ax.set_ylabel('Reorientation success at 20k transitions');ax.set_ylim(0,min(1.,max(.1,max(summary[c]['success_rate'][k]['mean']+summary[c]['success_rate'][k]['seed_std']for c in conds for k in KINDS)+.03)));ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend(fontsize=8,ncol=3);ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(figdir/'generalization.png',dpi=200);fig.savefig(figdir/'generalization.pdf');plt.close(fig)
lines=['# Controlled tactile reorientation results','',f'Completion audit: **{"complete" if complete else "incomplete"}**; {len(metrics)}/72 models.','',
'20,000 shared training transitions, 4,000 validation, and 4,000 test transitions. Every system uses the same task, data, dynamics architecture, and planning budget. AE/MAE/JEPA/random encoders share one 32D architecture.','']
for stage in ['ranking','control','control-supervised-goal']:
 if stage not in summary:continue
 lines +=[f'## {stage}','']
 if stage.startswith('ranking'):
  lines+=['| System | Ranking Spearman | Regret (degrees) | Retention accuracy |','|---|---:|---:|---:|']
  for k in KINDS:
   if k not in summary[stage]['action_ranking_spearman']:continue
   v=summary[stage];lines.append(f"| {names[k]} | {v['action_ranking_spearman'][k]['mean']:.3f} | {v['best_action_regret_degrees'][k]['mean']:.2f} | {v['contact_retention_accuracy'][k]['mean']:.1%} |")
 else:
  lines+=['| System | Success | Final error (degrees) | Drop rate |','|---|---:|---:|---:|']
  for k in KINDS:
   if k not in summary[stage]['success_rate']:continue
   v=summary[stage];lines.append(f"| {names[k]} | {v['success_rate'][k]['mean']:.1%} | {v['final_orientation_error_degrees'][k]['mean']:.2f} | {v['drop_rate'][k]['mean']:.1%} |")
 lines+=['']
if stages['ranking']:
 d=stages['ranking']['diagnostics'];lines += [f"For context, holding still has {d['zero_action_regret_degrees']:.2f}° regret and random action selection {d['random_action_regret_degrees']:.2f}°. Always predicting retained contact gives {d['contact_retained_fraction']:.1%} accuracy.",'']
if baseline:
 lines+=['## Physical feasibility diagnostics','','The offline reference action uses grasp identity and is not a learned tactile-only baseline.','']
 for row in baseline['rows']:lines.append(f"- {row['kind']}: {row['success_rate']:.1%} success, {row['drop_rate']:.1%} physical drops.")
 lines+=['']
lines+=['## Interpretation','']
if 'control' in summary:
 v=summary['control']['success_rate'];lines.append(f"At 20k transitions, JEPA achieved {v['jepa']['mean']:.1%} success and MAE {v['mae']['mean']:.1%}. Learned control remains unreliable on this setup; these results do not establish a JEPA advantage.")
 lines+=['']
if comparisons:
 supported=[k for k,v in comparisons.items()if v and v['hierarchical_bootstrap_95_interval'][0]>0]
 lines.append('JEPA has a positive paired 95% bootstrap interval against: '+(', '.join(names[k]for k in supported)if supported else 'none of the matched baselines')+'. This does not establish broad transfer beyond these tested conditions.')
else:lines.append('Physical control comparisons have not completed; no performance conclusion is available.')
lines+=['','## Figures','','![Success versus data](figures/success-vs-data.png)','','![Action-ranking regret](figures/regret-vs-data.png)','','![Generalization](figures/generalization.png)','','## Limits','']+['- '+s for s in report['limitations']]
(root/'report.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(audit))
