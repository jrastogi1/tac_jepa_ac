"""Physical outcomes first; paired uncertainty and stronger causal baselines."""
import os,json,hashlib,sys
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/multistep-physical-plots')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from jepa_tactile.reorientation.models import load
RUN=ROOT/'runs/action-temporal-jepa-3000-v1/evaluation-v1';OUT=ROOT/'docs/multistep-physical-figures';OUT.mkdir(exist_ok=True)
ARMS=['action-k1','sum-3000','mean-3000'];LABELS={'action-k1':'Previous action JEPA k=1','sum-3000':'Multi-step summed, 3000','mean-3000':'Multi-step averaged, 3000'};COLORS=['#777777','#d97706','#2563eb'];SEEDS=[1,2,3]
protocol=json.loads((RUN/'protocol.json').read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();torch.set_num_threads(2)
for name,digest in protocol['unchanged_controls_sha256'].items():assert sha(ROOT/name)==digest,name
assert sha(ROOT/protocol['dataset'])==protocol['dataset_sha256']
checks=[];model_metrics={}
for seed in SEEDS:
 norm=None;dynamics_initial=None
 for arm in ARMS:
  path=RUN/f'models/seed-{seed}/{arm}/model.pt';model,ckpt=load(path);m=ckpt['metrics'];source=protocol['sources'][f'{seed}/{arm}'];assert sha(ROOT/source['source'])==source['sha256'];assert m['seed']==seed and m['training_transitions']==20000 and m['dynamics_updates']==2500
  assert m['dataset_sha256']==protocol['dataset_sha256']and model.dim==32
  if norm is None:norm=(model.input_mean,model.input_std)
  else:assert all(torch.equal(a,b)for a,b in zip(norm,(model.input_mean,model.input_std)))
  if arm!='action-k1':
   pre=torch.load(ROOT/source['source'],map_location='cpu',weights_only=False)
   assert m['pretrain_updates']==3000 and m['pretraining_details']['updates']==3000
   for name,value in pre['model'].items():
    if name.startswith('encoder.'):assert torch.equal(value,ckpt['model'][name])
  else:assert sha(path)==source['sha256']
  model_metrics[seed,arm]=m;checks.append(dict(seed=seed,arm=arm,frozen_encoder_verified=True,dynamics_updates=m['dynamics_updates']))
rank=json.loads((RUN/'ranking/results.json').read_text());control=json.loads((RUN/'control/results.json').read_text())
assert not rank['supervised_goal_cost_ablation']and not control['supervised_goal_cost_ablation'];assert len(rank['rows'])==len(control['rows'])==9
assert control['diagnostics']['planner']==dict(type='one-step CEM',population=64,iterations=3,elites=8)
assert rank['diagnostics']['candidates_per_grasp']==32 and rank['diagnostics']['repeats']==3
rmap={(r['seed'],Path(r['model']).parent.name):r for r in rank['rows']};cmap={(r['seed'],Path(r['model']).parent.name):r for r in control['rows']}
grasps=np.unique(np.load(RUN/'ranking/counterfactuals.npz')['grasp_id']).tolist()
for row in control['rows']:assert len(row['episodes'])==50
assert all([(e['episode'],e['grasp_id'])for e in cmap[1,ARMS[0]]['episodes']]==[(e['episode'],e['grasp_id'])for e in row['episodes']]for row in control['rows'])

# Paired crossed bootstrap: draw the same grasp clusters for all sampled seeds.
# Repeated episodes remain inside their grasp cluster, not independent samples.
def crossed_interval(values,weights=None,denominator=None):
 values=np.asarray(values,dtype=float);nseed,ngrasp=values.shape
 weights=np.ones_like(values)if weights is None else np.asarray(weights,dtype=float)
 rng=np.random.default_rng(930);ss=rng.integers(nseed,size=(10000,nseed));gg=rng.integers(ngrasp,size=(10000,ngrasp))
 vv=values[ss[:,:,None],gg[:,None,:]];ww=weights[ss[:,:,None],gg[:,None,:]]
 point=float(np.mean((values*weights).sum(1)/weights.sum(1)))
 if denominator is None:samples=((vv*ww).sum(2)/ww.sum(2)).mean(1)
 else:
  dd=np.asarray(denominator,dtype=float);dv=dd[ss[:,:,None],gg[:,None,:]]
  point=float(np.mean((values*weights).sum(1)/(dd*weights).sum(1)))
  samples=((vv*ww).sum(2)/(dv*ww).sum(2).clip(1e-12)).mean(1)
 return dict(difference=point,paired_95_interval=np.percentile(samples,[2.5,97.5]).tolist())

def mean_sd(values):return dict(mean=float(np.mean(values)),seed_sd=float(np.std(values,ddof=1)))
fields=['action_ranking_spearman','best_action_regret_degrees','success_rate','final_orientation_error_degrees','drop_rate']
table={arm:{field:mean_sd([(rmap if field in fields[:2]else cmap)[s,arm][field]for s in SEEDS])for field in fields}for arm in ARMS}

def physical_values(arm,field):
 values=[];weights=[]
 for s in SEEDS:
  if field in fields[:2]:
   key='per_grasp_correlation'if field==fields[0]else'per_grasp_regret';values.append(rmap[s,arm][key]);weights.append(np.ones(len(grasps)))
  else:
   key={'success_rate':'success','final_orientation_error_degrees':'final_error_degrees','drop_rate':'dropped'}[field];ep=cmap[s,arm]['episodes'];values.append([np.mean([e[key]for e in ep if e['grasp_id']==g])for g in grasps]);weights.append([sum(e['grasp_id']==g for e in ep)for g in grasps])
 return np.array(values),np.array(weights)
paired={}
for newer,older in [('sum-3000','action-k1'),('mean-3000','action-k1'),('mean-3000','sum-3000')]:
 paired[f'{newer} minus {older}']={}
 for field in fields:
  new,w=physical_values(newer,field);old,ow=physical_values(older,field);assert np.array_equal(w,ow)
  paired[f'{newer} minus {older}'][field]=crossed_interval(new-old,w)

reports=[json.loads((RUN/f'diagnostics/seed-{s}/results.json').read_text())for s in SEEDS]
assert len({d['context_rows_sha256']for d in reports})==1 and len({d['action_donors_sha256']for d in reports})==1
assert all(d['split']=='test'for d in reports)
diags={(row['seed'],row['arm'],row['stage'],row['horizon']):row for d in reports for row in d['rows']};dtable=[];dpairs=[]
for stage in ('pretraining_predictor','downstream_dynamics'):
 for arm in ARMS:
  for k in ((1,)if arm=='action-k1'or stage=='downstream_dynamics'else(1,3,5)):
   rr=[diags[s,arm,stage,k]for s in SEEDS];entry=dict(arm=arm,stage=stage,horizon=k)
   for f in ('correct_mse','shuffled_mse','zero_mse','persistence_mse','history_shift_mse','prediction_over_persistence','prediction_over_history_shift','shuffled_over_correct','action_sensitivity_shuffle_rms','action_prefix_changed_fraction'):
    entry[f]=mean_sd([r[f]for r in rr])
   dtable.append(entry)
   dg=reports[0]['test_grasps'];per=[{g['grasp_id']:g for g in r['per_grasp']}for r in rr];weight=np.array([[p[g]['examples']for g in dg]for p in per]);correct=np.array([[p[g]['correct_mse']for g in dg]for p in per])
   comparisons={}
   for baseline in ('persistence','history_shift','shuffled'):
    b=np.array([[p[g][baseline+'_mse']for g in dg]for p in per]);comparisons[baseline+'_minus_correct_mse']=crossed_interval(b-correct,weight);comparisons['correct_over_'+baseline]=crossed_interval(correct,weight,denominator=b)
   dpairs.append(dict(arm=arm,stage=stage,horizon=k,comparisons=comparisons))

# Source files and downstream heads stay identical in architecture and budget.
report=dict(complete=True,seeds=SEEDS,arms=ARMS,source_protocol=protocol,frozen_encoder_checks=checks,physical_results=table,paired_physical_differences=paired,physical_grasps=grasps,physical_replay_diagnostics=dict(ranking=rank['diagnostics'],control=control['diagnostics']),prediction_diagnostics=dtable,paired_prediction_diagnostics=dpairs,diagnostic_examples=reports[0]['examples'],diagnostic_grasps=reports[0]['test_grasps'],uncertainty='10,000 paired crossed bootstrap draws over training seeds and grasp clusters. The same sampled grasp clusters are used across all sampled seeds; repeated episodes are kept within their original grasp cluster. Exploratory intervals, no multiple-comparison correction.',history_shift_definition=reports[0]['history_shift_definition'],limitations=['Three seeds and six independent physical grasp states limit precision.','PhysX caches are not restored bitwise; replay variation is measured.','The one-step comparator retains its previous pretraining budget; only the two multi-step models use 3,000 updates. No multi-step 1,500-update checkpoints were evaluated.','Raw latent MSEs span learned coordinate systems; physical outcomes and within-model persistence/action ratios take priority.'])
(RUN/'report.json').write_text(json.dumps(report,indent=2)+'\n')
fig,axes=plt.subplots(1,3,figsize=(13,4))
for ax,field,title in zip(axes,fields[:3],['Physical action ranking Spearman ↑','Best-action regret (degrees) ↓','Closed-loop success ↑']):
 v=[table[arm][field]['mean']for arm in ARMS];sd=[table[arm][field]['seed_sd']for arm in ARMS];ax.bar(range(3),v,yerr=sd,color=COLORS,capsize=3);ax.set_xticks(range(3),['Previous k=1','Sum 3000','Mean 3000']);ax.set_title(title);ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
from matplotlib.ticker import PercentFormatter
axes[2].yaxis.set_major_formatter(PercentFormatter(1));axes[2].set_ylim(bottom=0)
fig.suptitle('Physical evaluation: frozen encoders, matched dynamics and planner — mean ± seed SD');fig.tight_layout()
for ext in ('png','pdf'):fig.savefig(OUT/f'physical-comparison.{ext}',dpi=180)
plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(14,4))
for ax,metric,title in zip(axes,['prediction_over_persistence','prediction_over_history_shift','shuffled_over_correct'],['Prediction / latent persistence ↓','Prediction / history-shift persistence ↓','Shuffled / correct action MSE ↑']):
 for arm,color in zip(ARMS,COLORS):
  rr=[r for r in dtable if r['arm']==arm and r['stage']=='pretraining_predictor'];ax.errorbar([r['horizon']for r in rr],[r[metric]['mean']for r in rr],yerr=[r[metric]['seed_sd']for r in rr],marker='o',color=color,label=LABELS[arm],capsize=3)
 ax.axhline(1,color='black',ls='--',lw=1);ax.set_xticks([1,3,5]);ax.set_xlabel('Prediction horizon');ax.set_title(title);ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
axes[0].legend(fontsize=8);fig.suptitle('Test-set pretraining predictors: causal baselines and action interventions — mean ± seed SD');fig.tight_layout()
for ext in ('png','pdf'):fig.savefig(OUT/f'history-shift-action-diagnostics.{ext}',dpi=180)
plt.close(fig)
lines=['# Physical evaluation of the 3,000-update multi-step encoders','','Only the summed and averaged **3,000-update** multi-step checkpoints are evaluated. The comparator is the previous action-conditioned one-step JEPA. All three use the same three training seeds, 20,000 transitions, frozen encoders, identical 2,500-update dynamics training, and the unchanged unsupervised tactile-goal CEM planner (64 candidates, 3 iterations, 8 elites, one-step planning). The previous one-step dynamics checkpoints are reused and reevaluated alongside the new models.','', '## Physical outcomes','','Values are mean ± SD across three seeds. Ranking uses 32 common actions at each of six held-out grasp states; control uses 50 matched episodes per model (450 total).','', '| Model | Spearman ↑ | Regret ° ↓ | Success ↑ | Final error ° ↓ | Drop rate ↓ |','|---|---:|---:|---:|---:|---:|']
for arm in ARMS:
 values=[]
 for field in fields:
  r=table[arm][field];scale=100 if field in ('success_rate','drop_rate')else 1
  values.append(f"{r['mean']*scale:.3f} ± {r['seed_sd']*scale:.3f}"+('%'if scale==100 else''))
 lines.append('| '+LABELS[arm]+' | '+' | '.join(values)+' |')
lines+=['','## Paired physical differences','','Differences are newer minus comparator; brackets are paired 95% bootstrap intervals. Negative regret/error and positive correlation/success are favorable.','', '| Comparison | Spearman | Regret ° | Success pp | Final error ° | Drops pp |','|---|---:|---:|---:|---:|---:|']
for comparison,values in paired.items():
 row=[]
 for field in fields:
  r=values[field];scale=100 if field in ('success_rate','drop_rate')else 1;lo,hi=r['paired_95_interval'];row.append(f"{r['difference']*scale:+.3f} [{lo*scale:+.3f}, {hi*scale:+.3f}]")
 lines.append('| '+comparison+' | '+' | '.join(row)+' |')
lines+=['','## Stronger history-shift and action tests','','The history-shift baseline drops the oldest k frames from the current history and appends k repeats of the most recent observed force frame. It is encoded by the same target encoder as the true future history. Ordinary persistence encodes the unchanged current history. Both are causal and use no future force frames. The predictor receives the unmasked online context at evaluation; training still used masked histories.','',f"All models use the same {reports[0]['examples']:,} held-out test contexts with all three horizons available. Action shuffling is a fixed example derangement of complete action sequences, preserving prefix order; no model is retrained for this intervention.",'', '| Pretraining predictor | k | Prediction / persistence ↓ | Prediction / history shift ↓ | Shuffled / correct MSE ↑ |','|---|---:|---:|---:|---:|']
for row in dtable:
 if row['stage']!='pretraining_predictor':continue
 vals=[f"{row[f]['mean']:.3f} ± {row[f]['seed_sd']:.3f}"for f in ('prediction_over_persistence','prediction_over_history_shift','shuffled_over_correct')]
 lines.append('| '+LABELS[row['arm']]+f" | {row['horizon']} | "+' | '.join(vals)+' |')
lines+=['','Ratios below one beat the baseline. Shuffled/correct above one means correctly aligned actions improve prediction. Both must be checked: action sensitivity alone does not establish superiority to a history-overlap baseline.','','### Paired within-model diagnostic intervals','','Positive baseline-minus-correct MSE favors prediction. Positive shuffled-minus-correct MSE indicates benefit from aligned actions. Raw MSE units are specific to each encoder.','', '| Predictor | k | Persistence minus prediction MSE | History shift minus prediction MSE | Shuffled minus correct MSE |','|---|---:|---:|---:|---:|']
for row in dpairs:
 if row['stage']!='pretraining_predictor':continue
 vals=[]
 for name in ('persistence','history_shift','shuffled'):
  v=row['comparisons'][name+'_minus_correct_mse'];lo,hi=v['paired_95_interval'];vals.append(f"{v['difference']:+.5f} [{lo:+.5f}, {hi:+.5f}]")
 lines.append('| '+LABELS[row['arm']]+f" | {row['horizon']} | "+' | '.join(vals)+' |')
lines+=['','### Frozen-encoder downstream dynamics diagnostics','','These use the frozen online encoder and training-set latent normalization, rather than the EMA pretraining target space.','', '| Model | Prediction / persistence ↓ | Prediction / history shift ↓ | Shuffled / correct MSE ↑ |','|---|---:|---:|---:|']
for row in dtable:
 if row['stage']!='downstream_dynamics':continue
 vals=[f"{row[f]['mean']:.3f} ± {row[f]['seed_sd']:.3f}"for f in ('prediction_over_persistence','prediction_over_history_shift','shuffled_over_correct')];lines.append('| '+LABELS[row['arm']]+' | '+' | '.join(vals)+' |')
lines+=['','## Interpretation','']
for comparison,d in paired.items():
 corr=d['action_ranking_spearman']['paired_95_interval'];regret=d['best_action_regret_degrees']['paired_95_interval'];success=d['success_rate']['paired_95_interval']
 statements=[('higher correlation'if corr[0]>0 else'lower correlation'if corr[1]<0 else'correlation difference uncertain'),('lower regret'if regret[1]<0 else'higher regret'if regret[0]>0 else'regret difference uncertain'),('higher control success'if success[0]>0 else'lower control success'if success[1]<0 else'success difference uncertain')]
 lines.append('- '+comparison+': '+', '.join(statements)+'.')
for arm in ('sum-3000','mean-3000'):
 rr=[r for r in dpairs if r['stage']=='pretraining_predictor'and r['arm']==arm]
 beats=[str(r['horizon'])for r in rr if r['comparisons']['history_shift_minus_correct_mse']['paired_95_interval'][0]>0]
 action=[str(r['horizon'])for r in rr if r['comparisons']['shuffled_minus_correct_mse']['paired_95_interval'][0]>0]
 lines.append('- '+LABELS[arm]+': prediction beats history-shift persistence with positive paired intervals at horizons '+(', '.join(beats)or'none')+'; correct actions beat shuffled actions at horizons '+(', '.join(action)or'none')+'.')
lines+=['','These conclusions use physical ranking and success measurements, with latent diagnostics as supporting evidence. A lower prediction loss or higher effective rank does not by itself establish better control.','','## Validation and uncertainty','','All six new downstream models preserve every source encoder tensor exactly. Original checkpoint hashes, dataset hash, simulator, planner, goal objective, scoring and observation definitions were checked. The causal baseline validation checks observed-frame overlap against actual future windows for every eligible test context.','',report['uncertainty'],'',f"Physical replay cost SD: {rank['diagnostics']['mean_replay_cost_std_degrees']:.3f} degrees on average. Between-model control initial-state p95 angular difference: {control['diagnostics']['initial_state_between_model_p95_degrees']:.3f} degrees.",'']+['- '+x for x in report['limitations']]+['','![Physical results](multistep-physical-figures/physical-comparison.png)','','![History-shift and action diagnostics](multistep-physical-figures/history-shift-action-diagnostics.png)']
text='\n'.join(lines)+'\n';(RUN/'report.md').write_text(text.replace('(multistep-physical-figures/', '(../../../docs/multistep-physical-figures/'));(ROOT/'docs/multistep-physical-results.md').write_text(text);(ROOT/'docs/multistep-physical-results.json').write_text(json.dumps(report,indent=2)+'\n')
(RUN/'workflow.json').write_text(json.dumps(dict(status='complete',training_array=8170343,ranking=8170344,control=8170347,diagnostics=8170352,models=9,new_dynamics_models=6,reused_one_step_models=3,multi_step_updates=[3000],control_episodes=450,physical_grasps=grasps,report='docs/multistep-physical-results.md'),indent=2)+'\n')
print(json.dumps(dict(physical_results=table,paired_physical_differences=paired,prediction_diagnostics=dtable),indent=2))
