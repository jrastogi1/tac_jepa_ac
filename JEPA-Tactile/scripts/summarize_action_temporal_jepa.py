"""Audit the temporal ablation and report physical paired effects, not latent-loss wins."""
import argparse,json,hashlib
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from jepa_tactile.reorientation.models import load
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--experiment',type=Path,default=ROOT/'runs/action-temporal-jepa-v1');a=p.parse_args();root=a.experiment;torch.set_num_threads(2)
KINDS=['jepa','jepa_action_k1','jepa_action_multi','jepa_pretrain_shuffled','mae','random'];LABELS=dict(zip(KINDS,['A: Existing JEPA','B: Action JEPA k=1','C: Action JEPA k=1,3,5','D: Pretrain actions shuffled','MAE','Random encoder']))
protocol=json.loads((root/'protocol.json').read_text());dataset_sha=hashlib.sha256((ROOT/protocol['dataset']).read_bytes()).hexdigest();checks=[];metrics=[];pretrain={};normalization={};architecture=None
for path in sorted((root/'models').rglob('model.pt')):
 model,ckpt=load(path);m=ckpt['metrics'];kind=m['kind'];seed=m['seed'];assert m['training_transitions']==20000 and m['dynamics_updates']==2500 and m['dataset_sha256']==dataset_sha
 assert model.dim==32;shape=[(n,list(p.shape))for n,p in model.encoder.named_parameters()]
 if architecture is None:architecture=shape
 assert shape==architecture;key=(seed,kind);normalization[key]=(model.input_mean,model.input_std)
 if kind.startswith('jepa_'):
  q=m['pretraining_details'];assert q['updates']==1500 and q['batch']==256 and q['learning_rate']==3e-4 and not q['dynamics_action_shuffled'];assert q['encoder_sha256']==m['encoder_sha256'];pretrain[key]=q
  checks.append(dict(seed=seed,kind=kind,encoder_frozen=True))
 metrics.append(m)
assert len(metrics)==18
for seed in [1,2,3]:
 old=next(m for m in metrics if m['kind']=='jepa'and m['seed']==seed)
 for kind in KINDS:
  assert all(torch.equal(x,y)for x,y in zip(normalization[seed,'jepa'],normalization[seed,kind]))
 ps=[pretrain[seed,k]for k in KINDS[1:4]]
 for field in ['initial_predictor_sha256','initial_context_batch_sha256','initial_context_mask_sha256']:assert len({m[field]for m in ps})==1
 assert all(q['initial_encoder_sha256']==old['initial_encoder_sha256']for q in ps)
 assert ps[1]['target_examples_seen']==ps[2]['target_examples_seen'];assert ps[2]['pretraining_action_shuffled']and not ps[1]['pretraining_action_shuffled']
for path,digest in protocol['unchanged_controls_sha256'].items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest,path
for item in protocol['reused_checkpoints'].values():assert hashlib.sha256((Path(item['source'])/'model.pt').read_bytes()).hexdigest()==item['checkpoint_sha256']
rank=json.loads((root/'ranking/results.json').read_text());control=json.loads((root/'control/results.json').read_text());assert not rank['supervised_goal_cost_ablation']and not control['supervised_goal_cost_ablation'];assert len(rank['rows'])==len(control['rows'])==18
assert control['diagnostics']['planner']==dict(type='one-step CEM',population=64,iterations=3,elites=8)
for row in control['rows']:assert len(row['episodes'])==50
raw=np.load(root/'ranking/counterfactuals.npz');grasp_ids=np.unique(raw['grasp_id']).tolist();diagnostics=[]
for file in sorted((root/'diagnostics').glob('seed-*.json')):diagnostics.extend(json.loads(file.read_text())['rows'])
assert len(diagnostics)==18
rmap={(r['seed'],r['kind']):r for r in rank['rows']};cmap={(r['seed'],r['kind']):r for r in control['rows']};dmap={(r['seed'],r['kind']):r for r in diagnostics}
def mean_sd(values):return dict(mean=float(np.mean(values)),seed_std=float(np.std(values,ddof=1)))
fields=['action_ranking_spearman','best_action_regret_degrees','success_rate','final_orientation_error_degrees','drop_rate','contact_retention_accuracy'];table={}
for kind in KINDS:
 out={}
 for field in fields:
  source=rmap if field in ['action_ranking_spearman','best_action_regret_degrees','contact_retention_accuracy']else cmap
  out[field]=mean_sd([source[s,kind][field]for s in [1,2,3]])
 for field in ['raw_latent_mean_std','effective_rank','action_sensitivity_zero_rms','action_sensitivity_shuffle_rms','mse_to_persistence_ratio','mse_normalized_by_target_variance','retention_prediction_accuracy']:
  out[field]=mean_sd([dmap[s,kind][field]for s in [1,2,3]])
 mm=[m for m in metrics if m['kind']==kind]
 out['pretraining_seconds']=mean_sd([m['pretrain_seconds']for m in mm]);out['total_learning_seconds']=mean_sd([m['total_seconds']for m in mm]);out['final_parameters']=int(mm[0]['parameter_count'])
 out['encoder_parameters']=82464;out['pretraining_predictor_or_decoder_parameters']=17168 if kind in KINDS[1:4]else 8352 if kind=='jepa'else 66144 if kind=='mae'else 0
 out['pretraining_trainable_parameters']=out['encoder_parameters']+out['pretraining_predictor_or_decoder_parameters']if kind!='random'else 0
 table[kind]=out
# Paired hierarchical resampling over training seeds and matched grasp clusters.
def samples(kind,field,seed):
 if field=='action_ranking_spearman':return {g:np.array([rmap[seed,kind]['per_grasp_correlation'][i]])for i,g in enumerate(grasp_ids)}
 if field=='best_action_regret_degrees':return {g:np.array([rmap[seed,kind]['per_grasp_regret'][i]])for i,g in enumerate(grasp_ids)}
 name={'success_rate':'success','final_orientation_error_degrees':'final_error_degrees','drop_rate':'dropped'}[field]
 return {g:np.array([e[name]for e in cmap[seed,kind]['episodes']if e['grasp_id']==g],dtype=float)for g in grasp_ids}
paired={}
for newer,older in [('jepa_action_k1','jepa'),('jepa_action_multi','jepa_action_k1'),('jepa_action_multi','jepa'),('jepa_pretrain_shuffled','jepa_action_multi'),('jepa_action_multi','mae'),('jepa_action_multi','random')]:
 name=newer+' minus '+older;paired[name]={}
 for field in fields[:5]:
  diffs={}
  for seed in [1,2,3]:
   new=samples(newer,field,seed);old=samples(older,field,seed)
   if field in ['success_rate','final_orientation_error_degrees','drop_rate']:
    assert [(e['episode'],e['grasp_id'])for e in cmap[seed,newer]['episodes']]==[(e['episode'],e['grasp_id'])for e in cmap[seed,older]['episodes']]
   diffs[seed]={g:new[g]-old[g]for g in grasp_ids}
  point=float(np.mean([np.concatenate(list(diffs[s].values())).mean()for s in [1,2,3]]));rng=np.random.default_rng(89);boot=[]
  for _ in range(3000):
   ss=[]
   for seed in rng.choice([1,2,3],size=3,replace=True):
    gg=rng.choice(grasp_ids,size=len(grasp_ids),replace=True);ss.append(np.concatenate([diffs[seed][int(g)]for g in gg]).mean())
   boot.append(np.mean(ss))
  paired[name][field]=dict(difference=point,paired_95_interval=np.percentile(boot,[2.5,97.5]).tolist(),seed_differences=[float(np.concatenate(list(diffs[s].values())).mean())for s in [1,2,3]])
interpret=[]
for newer,older,label in [('jepa_action_k1','jepa','Action conditioning (B versus A)'),('jepa_action_multi','jepa_action_k1','Longer horizons (C versus B)'),('jepa_action_multi','jepa','Combined change (C versus A)')]:
 d=paired[newer+' minus '+older];corr=d['action_ranking_spearman']['paired_95_interval'];regret=d['best_action_regret_degrees']['paired_95_interval'];success=d['success_rate']['paired_95_interval']
 physical=corr[0]>0 and regret[1]<0;control_better=success[0]>0;orientation_better=d['final_orientation_error_degrees']['paired_95_interval'][1]<0
 interpret.append(dict(comparison=label,correlation_improvement_supported=corr[0]>0,regret_improvement_supported=regret[1]<0,joint_ranking_improvement_supported=physical,control_success_improvement_supported=control_better,orientation_error_improvement_supported=orientation_better,statement=label+': '+('higher action-ranking correlation supported'if corr[0]>0 else'no clear correlation improvement')+'; '+('lower regret supported'if regret[1]<0 else'regret improvement uncertain')+'; '+('lower final orientation error supported'if orientation_better else'final-error improvement uncertain')+'; '+('success improvement supported in this pilot'if control_better else'success improvement uncertain')))
report=dict(complete=True,models=18,new_models=9,reused_models=9,seeds=[1,2,3],test_grasps=grasp_ids,primary_goal_objective='Unsupervised tactile-goal energy; no supervised goal-cost head',checks=dict(encoder_architecture_identical=True,encoder_output=32,normalization_identical=True,encoders_frozen=checks,physics_planner_success_criteria_unchanged=True,original_checkpoints_unchanged=True,context_batches_masks_predictor_initialization_matched=True),results=table,paired_differences=paired,interpretation=interpret,pretraining_diagnostics=[pretrain[key]for key in sorted(pretrain)],downstream_test_diagnostics=diagnostics,physical_replay_diagnostics=dict(ranking=rank['diagnostics'],control=control['diagnostics']),
 limitations=['Only three training seeds and six independent held-out grasps; 50 controller episodes per model repeat those grasps.','Snapshot resets do not restore PhysX caches bitwise; measured replay variation is included in the physical benchmark.','Latent MSEs span different learned coordinate systems; normalization/persistence ratios remain diagnostics, not evidence of physical superiority.','The original A pretraining predictor/EMA states were not saved, so its pretraining action-sensitivity loss cannot be reconstructed from the reused checkpoint. Downstream prediction diagnostics are measured for every system.','The sum over three horizons adds target evaluations per update; target counts, predictor parameters, and training times are reported.','No multiplicity correction; bootstrap intervals are exploratory.'])
(root/'report.json').write_text(json.dumps(report,indent=2)+'\n');figdir=root/'figures';figdir.mkdir(exist_ok=True)
fig,axes=plt.subplots(1,3,figsize=(13,4));x=np.arange(len(KINDS));colors=['#777777','#3b82f6','#16a34a','#d97706','#dc2626','#9333ea']
for ax,field,label in zip(axes,['action_ranking_spearman','best_action_regret_degrees','success_rate'],['Action-ranking Spearman ↑','Physical regret (degrees) ↓','Reorientation success ↑']):
 vals=[table[k][field]['mean']for k in KINDS];std=[table[k][field]['seed_std']for k in KINDS];ax.bar(x,vals,yerr=std,color=colors,capsize=3);ax.set_xticks(x,labels=['A','B','C','D','MAE','Random']);ax.set_ylabel(label);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2)
 if field=='success_rate':
  from matplotlib.ticker import PercentFormatter
  ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_ylim(0,max(.1,max(np.array(vals)+std)+.02))
fig.suptitle('Action-conditioned temporal JEPA — mean ± SD over three training seeds');fig.tight_layout();fig.savefig(figdir/'physical-comparison.png',dpi=200);fig.savefig(figdir/'physical-comparison.pdf');plt.close(fig)
lines=['# Action-conditioned temporal JEPA ablation','','**Completed:** nine new models, nine reused baselines, three seeds, 50 CEM episodes per model.','',
'All encoders retain the existing architecture and 32D output. Physics, observations, goals, physical scoring, normalization, downstream dynamics, and CEM budgets are unchanged.','',
'## Physical results','','Values are means across training seeds; seed SD and paired intervals are in the JSON report.','',
'| Variant | Spearman ↑ | Regret ° ↓ | Success ↑ | Final error ° ↓ | Drops ↓ | Contact retention accuracy |','|---|---:|---:|---:|---:|---:|---:|']
for kind in KINDS:
 d=table[kind];lines.append(f"| {LABELS[kind]} | {d['action_ranking_spearman']['mean']:.3f} | {d['best_action_regret_degrees']['mean']:.2f} | {d['success_rate']['mean']:.1%} | {d['final_orientation_error_degrees']['mean']:.2f} | {d['drop_rate']['mean']:.1%} | {d['contact_retention_accuracy']['mean']:.1%} |")
lines+=['','## Paired effects','','Differences are newer minus comparator, with hierarchical 95% bootstrap intervals over matched training seeds and grasp clusters. Negative regret/error/drop differences and positive Spearman/success differences are favorable.','',
'| Comparison | Spearman difference [95% interval] | Regret difference ° [95% interval] | Success difference pp [95% interval] |','|---|---:|---:|---:|']
for key,d in paired.items():
 vals=[]
 for field,scale in [('action_ranking_spearman',1),('best_action_regret_degrees',1),('success_rate',100)]:
  v=d[field];lo,hi=v['paired_95_interval'];vals.append(f"{scale*v['difference']:+.3f} [{scale*lo:+.3f}, {scale*hi:+.3f}]")
 lines.append('| '+key+' | '+' | '.join(vals)+' |')
lines+=['','## Prediction and collapse diagnostics','','These are measured on held-out force/action data without orientation labels. Lower latent loss alone does not imply better physical prediction.','',
'| Variant | Latent std | Effective rank | Dynamics MSE / persistence | Dynamics action sensitivity RMS | Test contact accuracy |','|---|---:|---:|---:|---:|---:|']
for kind in KINDS:
 d=table[kind];lines.append(f"| {LABELS[kind]} | {d['raw_latent_mean_std']['mean']:.3f} | {d['effective_rank']['mean']:.2f} | {d['mse_to_persistence_ratio']['mean']:.3f} | {d['action_sensitivity_zero_rms']['mean']:.4f} | {d['retention_prediction_accuracy']['mean']:.1%} |")
lines+=['','## Pretraining predictor action use','','Means on fixed held-out validation windows. RMS is the prediction change when actions are replaced by zeros, in raw latent units. These are within-model diagnostics; A has no action input and its original predictor/EMA weights were not saved.','',
'| Variant | Horizon | Prediction MSE | Zero-action MSE | Shuffled-action MSE | Action sensitivity RMS | Target examples / training run |','|---|---:|---:|---:|---:|---:|---:|']
for kind in KINDS[1:4]:
 pp=[pretrain[seed,kind]for seed in [1,2,3]]
 for horizon in pp[0]['horizons']:
  h=str(horizon);v=[q['diagnostics'][h]for q in pp];avg=lambda field:np.mean([q[field]for q in v])
  lines.append(f"| {LABELS[kind]} | {horizon} | {avg('mse'):.4f} | {avg('zero_action_mse'):.4f} | {avg('shuffled_action_mse'):.4f} | {avg('zero_action_prediction_rms'):.4f} | {np.mean([q['target_examples_seen'][h]for q in pp]):,.0f} |")
lines+=['','## Paired orientation and drop effects','','| Comparison | Final orientation-error difference ° [95% interval] | Drop-rate difference pp [95% interval] |','|---|---:|---:|']
for key,d in paired.items():
 vals=[]
 for field,scale in [('final_orientation_error_degrees',1),('drop_rate',100)]:
  v=d[field];lo,hi=v['paired_95_interval'];vals.append(f"{scale*v['difference']:+.3f} [{scale*lo:+.3f}, {scale*hi:+.3f}]")
 lines.append('| '+key+' | '+' | '.join(vals)+' |')
lines+=['','## Parameters and training time','','All final models have 82,464 encoder and 83,745 dynamics/contact-head parameters. Every JEPA variant also uses 82,464 frozen EMA-teacher parameters during pretraining; the teacher and pretraining predictor are not used by CEM. Times include data/setup overhead; the original baseline timings come from its original runs.','',
'| Variant | Pretraining predictor/decoder parameters | Pretraining trainable parameters | Pretraining seconds | Total learning seconds |','|---|---:|---:|---:|---:|']
for kind in KINDS:
 d=table[kind];lines.append(f"| {LABELS[kind]} | {d['pretraining_predictor_or_decoder_parameters']:,} | {d['pretraining_trainable_parameters']:,} | {d['pretraining_seconds']['mean']:.1f} | {d['total_learning_seconds']['mean']:.1f} |")
lines+=['','## Interpretation','']+['- '+d['statement']+'.'for d in interpret]
lines+=['','The central hypothesis is judged by the physical ranking, regret, and control results above. Action sensitivity or reduced normalized latent loss does not establish a manipulation improvement.','','![Physical comparison](figures/physical-comparison.png)','','## Limits','']+['- '+s for s in report['limitations']]
(root/'report.md').write_text('\n'.join(lines)+'\n');print(json.dumps(dict(complete=True,models=18,interpretation=interpret)))
