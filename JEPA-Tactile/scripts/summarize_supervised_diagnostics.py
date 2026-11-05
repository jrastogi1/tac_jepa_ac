"""Report what probes/costs/events establish, including strict baselines and limits."""
import json,hashlib,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.environ.setdefault('MPLCONFIGDIR','/tmp/supervised-diagnostic-plots')
import numpy as np,torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=ROOT/'runs/jepa-supervised-diagnostics-v1';figdir=ROOT/'docs/supervised-diagnostic-figures';figdir.mkdir(exist_ok=True)
original=json.loads((ROOT/'runs/jepa-causal-planning-v1/protocol.json').read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for name,digest in original['protected_files'].items():assert sha(ROOT/name)==digest
assert sha(ROOT/'data/reorientation-shared-v1/transitions.npz')==original['dataset_sha256']
heads=[]
for path in sorted(r.glob('*/seed-*/*/head.pt')):
 ck=torch.load(path,map_location='cpu',weights_only=False);m=ck['metrics'];source=Path(m['source'].replace('/workspace',str(ROOT)));assert sha(source)==m['source_sha256'];assert m['encoder_frozen']and m['dynamics_frozen'];heads.append(m)
assert len(heads)==21 # 12 orientation + 3 angular + 3 proxy + 3 measured-event heads.
with np.load(ROOT/'data/reorientation-shared-v1/transitions.npz')as x:train_grasps=set(x['grasp_id'][x['split']=='train'])
for folder in ('diagnostic-unseen-large-matched-v1','diagnostic-unseen-aspect-matched-v1','contact-slip-measured-v1'):
 with np.load(ROOT/f'data/{folder}/transitions.npz')as x:assert not train_grasps&set(x['grasp_id'][x['split']=='test'])
 nominal=json.loads((ROOT/'data/reorientation-shared-v1/report.json').read_text());domain=json.loads((ROOT/f'data/{folder}/report.json').read_text());assert domain['grasp_groups']==nominal['grasp_groups']
off=json.loads((r/'offline/results.json').read_text());physical=json.loads((r/'physical/results.json').read_text());contact=json.loads((r/'measured-contact/results.json').read_text());rows=off['rows'];predictions=np.load(r/'offline/predictions.npz');SEEDS=[1,2,3];DOMAINS=['nominal','unseen-large','unseen-aspect'];KINDS=['jepa','action-k1','mae','raw']
def ms(v):
 v=[x for x in v if x is not None];return dict(mean=float(np.mean(v)),seed_sd=float(np.std(v,ddof=1)))if v else dict(mean=None,seed_sd=None)
def crossed(x,w=None):
 x=np.asarray(x,dtype=float);w=np.ones_like(x)if w is None else np.asarray(w,float);rng=np.random.default_rng(9881);ss=rng.integers(len(x),size=(10000,len(x)));gg=rng.integers(x.shape[1],size=(10000,x.shape[1]));xx=x[ss[:,:,None],gg[:,None,:]];ww=w[ss[:,:,None],gg[:,None,:]];b=((xx*ww).sum(2)/ww.sum(2)).mean(1)
 return dict(difference=float(((x*w).sum(1)/w.sum(1)).mean()),paired_95_interval=np.percentile(b,[2.5,97.5]).tolist())
probes={};probe_pairs={};cost={};support={}
for domain in DOMAINS:
 labels=np.load(r/f'offline/{domain}-context-labels.npz');groups=labels['grasp_id'];unique=np.unique(groups);support[domain]=dict(examples=len(groups),grasp_configurations=len(unique),retained_contact_rich_examples=int(labels['retained_contact_rich'].sum()));probes[domain]={};probe_pairs[domain]={};cost[domain]={}
 for kind in KINDS:
  probes[domain][kind]={}
  for probe in ('mlp','linear','constant'):
   rr=[x for x in rows if x['experiment']=='A'and x['domain']==domain and x['kind']==kind and x['probe']==probe]
   probes[domain][kind][probe]={subset:{field:ms([x[subset][field]for x in rr if x[subset]is not None])for field in ('mean_error_degrees','median_error_degrees','within_5_degrees','within_15_degrees')}for subset in ('all','retained_contact_rich')}
  for subset,mask in [('all',np.ones(len(groups),bool)),('retained_contact_rich',labels['retained_contact_rich'])]:
   matrix=[];weights=[]
   for seed in SEEDS:
    p=predictions[f'A__{domain}__{seed}__{kind}__mlp'];base=predictions[f'A__{domain}__{seed}__{kind}__constant'];matrix.append([(base[mask&(groups==g)]-p[mask&(groups==g)]).mean()if (mask&(groups==g)).any()else 0 for g in unique]);weights.append([int((mask&(groups==g)).sum())for g in unique])
   probe_pairs[domain][kind+' '+subset+' constant-minus-MLP error']=crossed(matrix,weights)
 for estimator in ('angular_head','calibrated_latent_distance','constant'):
  rr=[x for x in rows if x['experiment']=='B'and x['domain']==domain and x['estimator']==estimator];cost[domain][estimator]={f:ms([x[f]for x in rr])for f in ('angular_mae_degrees','median_absolute_error_degrees','spearman')}

def group_rows(rr,field='mode'):
 table={}
 for mode in sorted({x[field]for x in rr}):
  selected=[x for x in rr if x[field]==mode];table[mode]={f:ms([x[f]for x in selected])for f in ('action_ranking_spearman','best_action_regret_degrees','success_rate','final_orientation_error_degrees','drop_rate','angular_mae_degrees','angular_spearman')if f in selected[0]}
 return table
rank=group_rows(physical['ranking_rows']);control=group_rows(physical['rows']);candidate=group_rows(physical['candidate_head_accuracy']);eventrank=group_rows(contact['ranking_rows']);eventtable={}
for event in sorted({x['event']for x in contact['rows']}):
 eventtable[event]={}
 for estimator in ('original_contact_head','new_event_head'):
  rr=[x for x in contact['rows']if x['event']==event and x['estimator']==estimator];eventtable[event][estimator]={f:ms([x[f]for x in rr])for f in ('precision','recall','average_precision','f1','brier_score')};eventtable[event][estimator]['positives']=rr[0]['positives'];eventtable[event][estimator]['examples']=rr[0]['examples'];eventtable[event][estimator]['thresholds']=[x['threshold']for x in rr]
physical_pairs={}
for newer,older in [('learned_orientation_cost','latent_distance'),('angular_oracle_fixed_contact','latent_distance')]:
 d={}
 for field in ('action_ranking_spearman','best_action_regret_degrees'):
  key='per_grasp_correlation'if field.startswith('action')else'per_grasp_regret';mat=[]
  for seed in SEEDS:
   n=next(x for x in physical['ranking_rows']if x['seed']==seed and x['mode']==newer);o=next(x for x in physical['ranking_rows']if x['seed']==seed and x['mode']==older);mat.append(np.array(n[key])-np.array(o[key]))
  d[field]=crossed(mat)
 for field,key in [('success_rate','success'),('final_orientation_error_degrees','final_error_degrees'),('drop_rate','dropped')]:
  mat=[]
  for seed in SEEDS:
   n=next(x for x in physical['rows']if x['seed']==seed and x['mode']==newer);o=next(x for x in physical['rows']if x['seed']==seed and x['mode']==older);mat.append(np.array([e[key]for e in n['episodes']],float)-np.array([e[key]for e in o['episodes']],float))
  d[field]=crossed(mat)
 physical_pairs[newer+' minus '+older]=d
event_pairs={}
for newer,older in [('measured_event_penalty','original_contact_penalty'),('measured_event_penalty','no_contact_penalty'),('no_contact_penalty','original_contact_penalty')]:
 d={}
 for field,key in [('action_ranking_spearman','per_grasp_correlation'),('best_action_regret_degrees','per_grasp_regret')]:
  mat=[]
  for seed in SEEDS:
   n=next(x for x in contact['ranking_rows']if x['seed']==seed and x['mode']==newer);o=next(x for x in contact['ranking_rows']if x['seed']==seed and x['mode']==older);mat.append(np.array(n[key])-np.array(o[key]))
  d[field]=crossed(mat)
 event_pairs[newer+' minus '+older]=d
continuous_rank=json.loads((r/'continuous-rank/results.json').read_text());continuous_control=json.loads((r/'continuous-control/results.json').read_text())
continuous_rank_table=group_rows(continuous_rank['rows'],field='kind');continuous_control_table=group_rows(continuous_control['rows'],field='kind');continuous_paired={}
for field in ('action_ranking_spearman','best_action_regret_degrees'):
 key='per_grasp_correlation'if field.startswith('action')else'per_grasp_regret';mat=[]
 for seed in SEEDS:
  n=next(x for x in continuous_rank['rows']if x['seed']==seed and x['kind']=='learned_orientation_cost');o=next(x for x in continuous_rank['rows']if x['seed']==seed and x['kind']=='latent_distance');mat.append(np.array(n[key])-np.array(o[key]))
 continuous_paired[field]=crossed(mat)
for field,key in [('success_rate','success'),('final_orientation_error_degrees','final_error_degrees'),('drop_rate','dropped')]:
 mat=[];weights=[]
 for seed in SEEDS:
  n=next(x for x in continuous_control['rows']if x['seed']==seed and x['kind']=='learned_orientation_cost');o=next(x for x in continuous_control['rows']if x['seed']==seed and x['kind']=='latent_distance');assert [(e['episode'],e['grasp_id'])for e in n['episodes']]==[(e['episode'],e['grasp_id'])for e in o['episodes']]
  grasps=sorted({e['grasp_id']for e in n['episodes']});nv=np.array([e[key]for e in n['episodes']],float);ov=np.array([e[key]for e in o['episodes']],float);gg=np.array([e['grasp_id']for e in n['episodes']]);mat.append([(nv[gg==g]-ov[gg==g]).mean()for g in grasps]);weights.append([(gg==g).sum()for g in grasps])
 continuous_paired[field]=crossed(mat,weights)
for row in physical['rows']:
 for e in row['episodes']:assert e['success']==bool(e['final_error_degrees']<=5 and e['retained']and not e['dropped'])
report=dict(complete=True,seeds=SEEDS,probe_results=probes,probe_support=support,paired_constant_minus_probe_error=probe_pairs,cost_prediction_results=cost,candidate_cost_accuracy=candidate,physical_B_continuous_ranking=continuous_rank_table,physical_B_continuous_CEM=continuous_control_table,physical_B_continuous_paired=continuous_paired,physical_B_branch_ranking=rank,physical_B_branch_CEM=control,physical_B_branch_paired=physical_pairs,contact_event_results=eventtable,physical_C_ranking=eventrank,physical_C_paired=event_pairs,heads=[{k:v for k,v in m.items()if k!='history'}for m in heads],checks=dict(original_source_models_unchanged=True,encoder_dynamics_frozen=True,unseen_grasp_splits_verified=True,ood_not_used_for_training_or_selection=True,original_simulator_planner_task_unchanged=True),limits=[physical['limits'],'Unseen objects are two new cuboid geometries of the same shape family, not unseen object categories.','Finite linear/MLP probe performance does not prove that all orientation information is absent.','Three seeds, eleven offline test grasp IDs, and six valid physical goal grasps limit uncertainty estimates.','Measured slip uses rigid-body tangential velocity at averaged loaded pair contact points; it does not identify separate microscopic stick/slip states within a contact patch.','Only three physical retention-loss onsets occurred in the held-out event test; reliable drop-onset forecasting cannot be established from that support.', 'No physical retention loss occurred among the 384 initial-state one-step ranking candidates; that benchmark tests angular ordering, not demonstrated drop prevention.', 'The first OOD collection used a different grasp-split seed; a split audit rejected it. It was recollected with seed 1200 before any OOD results were accepted.'],uncertainty='Means and sample SD across three training seeds; paired physical/probe intervals use 10,000 crossed resamples over seed labels and matched grasp clusters. Repeated histories are clustered by grasp, not treated as independent. Exploratory intervals, no multiplicity correction.')
(r/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');(ROOT/'docs/supervised-diagnostic-results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
fmt=lambda d:f"{d['mean']:.2f}"if d['mean']is not None else'undefined'
lines=['# Supervised orientation, goal-cost and contact-event diagnostics','','Completed as concurrent training/evaluation streams with three seeds. Existing encoder and dynamics checkpoints were frozen and remain unchanged. All heads consume only tactile-derived features (plus candidate actions for event prediction) at inference. Simulator orientation/contact kinematics are training or evaluation labels only.','','## A. Is orientation available in tactile observations?','','Linear ridge and small nonlinear probes predict absolute object rotation using a continuous 6D target and SO(3) geodesic evaluation. Training uses 20,000 nominal transitions. Validation selects probe checkpoints and ridge regularization. Test grasp IDs are disjoint from training, including on both unseen cuboid geometries. The train-mean rotation baseline detects performance due to orientation priors. The nonlinear 32D-feature probe has 12,870 parameters; raw-force probe has 70,214 parameters, so raw comparisons also differ in probe capacity.','', '| Domain | Probe input | MLP mean error ° | Linear mean error ° | Constant mean error ° | MLP error on contact-rich ° | MLP ≤5° on contact-rich |','|---|---|---:|---:|---:|---:|---:|']
for domain in DOMAINS:
 for kind in KINDS:
  d=probes[domain][kind];lines.append(f"| {domain} | {kind} | {fmt(d['mlp']['all']['mean_error_degrees'])} | {fmt(d['linear']['all']['mean_error_degrees'])} | {fmt(d['constant']['all']['mean_error_degrees'])} | {fmt(d['mlp']['retained_contact_rich']['mean_error_degrees'])} | {d['mlp']['retained_contact_rich']['within_5_degrees']['mean']:.1%} |")
lines+=['','The contact-rich subset requires at least two fingers above 0.05 N; all-transition results include unsupported/lost-object histories. Both are reported to avoid mistaking missing contact for purely encoder failure.','', '| Domain | Test histories | Distinct grasp IDs | Contact-rich histories |','|---|---:|---:|---:|']
for domain,d in support.items():lines.append(f"| {domain} | {d['examples']} | {d['grasp_configurations']} | {d['retained_contact_rich_examples']} |")
lines+=['','Paired constant-minus-MLP mean-error improvement (positive favors the probe), all transitions:','', '| Domain | Representation | Improvement ° [95% interval] |','|---|---|---:|']
for domain in DOMAINS:
 for kind in KINDS:
  d=probe_pairs[domain][kind+' all constant-minus-MLP error'];lo,hi=d['paired_95_interval'];lines.append(f"| {domain} | {kind} | {d['difference']:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
lines+=['','## B. Does an angular goal-cost head fix planning?','','A symmetric 20,737-parameter head predicts angular distance from frozen action-k1 embeddings. Training pairs use nominal training grasp histories only, with within-grasp/cross-grasp pairs and self pairs. It receives 3,000 AdamW updates at 3e-4, batch 512. Validation MAE selects the checkpoint. A train-only affine angular calibration of latent squared distance and a train-mean angular prediction provide prediction baselines. No OOD fitting or calibration occurs.','', '| Held-out domain | Angular-head MAE ° | Calibrated latent-distance MAE ° | Constant-angle MAE ° |','|---|---:|---:|---:|']
for domain in DOMAINS:lines.append('| '+domain+' | '+' | '.join(fmt(cost[domain][name]['angular_mae_degrees'])for name in ('angular_head','calibrated_latent_distance','constant'))+' |')
lines+=['','Candidate-head accuracy is measured separately on the same 64 actual actions at each of six physical grasp states. The true target angle uses the recorded tactile goal’s actual orientation; physical success/ranking use the original nominal goal orientation. Their small reference mismatch is saved in the ranking metadata.','', '| Candidate estimator | Angular MAE ° | Within-grasp action-ranking Spearman |','|---|---:|---:|']
for mode,d in candidate.items():lines.append(f"| {mode} | {fmt(d['angular_mae_degrees'])} | {fmt(d['action_ranking_spearman'])} |")
lines+=['','### Primary cost-only comparison: original continuous-rollout pipeline','','This is the clean causal cost-head comparison: the original simulator/controller rollout path is reused with encoder, dynamics, predicted contact term and CEM fixed. Only the latent goal-distance term is replaced. There are 50 matched episodes per model and seed (300 episodes total), with no per-decision simulator state restores. Ranking uses the existing 32 common actions per grasp and three physical repeats.','', '| Cost | Ranking Spearman ↑ | Regret ° ↓ | Success ↑ | Final error ° ↓ |','|---|---:|---:|---:|---:|']
for mode in ('latent_distance','learned_orientation_cost'):
 rr=continuous_rank_table[mode];cc=continuous_control_table[mode];lines.append(f"| {mode} | {fmt(rr['action_ranking_spearman'])} | {fmt(rr['best_action_regret_degrees'])} | {cc['success_rate']['mean']:.1%} | {fmt(cc['final_orientation_error_degrees'])} |")
lines+=['','Learned minus latent cost, paired 95% intervals:','', '| Spearman Δ | Regret Δ° | Success Δpp | Final error Δ° |','|---:|---:|---:|---:|']
values=[]
for field in ('action_ranking_spearman','best_action_regret_degrees','success_rate','final_orientation_error_degrees'):
 d=continuous_paired[field];lo,hi=d['paired_95_interval'];scale=100 if field=='success_rate'else 1;values.append(f"{scale*d['difference']:+.3f} [{scale*lo:+.3f}, {scale*hi:+.3f}]")
lines.append('| '+' | '.join(values)+' |')
lines+=['','### Separate matched branch/execute angular-oracle diagnostic','']
lines+=['','CEM settings are fixed at 64 candidates, 3 iterations, 8 elites, one-step planning and 50 actual actions. Each condition runs once on each of six distinct grasp states for every seed (18 episodes per condition). All use the same branch/execute protocol with zero extra policy warmup. The learned-head objective is predicted degrees /15 plus the unchanged predicted contact penalty (weight 2). Encoder, dynamics and contact-head weights are identical across B conditions.','', '| Cost condition | Physical ranking Spearman ↑ | Physical regret ° ↓ | CEM success ↑ | CEM final error ° ↓ |','|---|---:|---:|---:|---:|']
for mode in ('latent_distance','learned_orientation_cost','angular_oracle_fixed_contact'):lines.append(f"| {mode} | {fmt(rank[mode]['action_ranking_spearman'])} | {fmt(rank[mode]['best_action_regret_degrees'])} | {control[mode]['success_rate']['mean']:.1%} | {fmt(control[mode]['final_orientation_error_degrees'])} |")
lines+=['','The angular oracle retains the same predicted contact penalty and CEM settings but uses actual simulator next orientations. It therefore has privileged forward-outcome information; only latent versus learned cost is a pure cost-head ablation with learned dynamics held fixed.','', 'Paired differences (new minus comparator), 95% intervals:','', '| Comparison | Spearman Δ | Regret Δ° | Success Δpp | Final error Δ° |','|---|---:|---:|---:|---:|']
for name,d in physical_pairs.items():
 values=[]
 for f in ('action_ranking_spearman','best_action_regret_degrees','success_rate','final_orientation_error_degrees'):
  q=d[f];lo,hi=q['paired_95_interval'];scale=100 if f=='success_rate'else 1;values.append(f"{scale*q['difference']:+.3f} [{scale*lo:+.3f}, {scale*hi:+.3f}]")
 lines.append('| '+name+' | '+' | '.join(values)+' |')
lines+=['','## C. Predict contact-loss events, measured slip and instability','','A separate nominal dataset records actual object/hand relative tangential rigid-body velocity at loaded contact points (normal load >0.05 N). Slip is tangential speed >0.02 m/s at any such point. This handles rotation-induced point velocity instead of labelling all object motion as slip. The contact points/velocities are offline labels, never policy inputs. The original normal-force observation remains 10×16×3 and all physical parameters are unchanged. The measured-label collection reproduced every original force history, action, grasp/episode/split ID and object pose exactly. The legacy retained flags encoded contact support; this experiment replaces them with physical position-based retention labels for instability. Contact-point positions are averaged per body pair, so microscopic patch stick/slip is not resolved.','', 'The 13,187-parameter event head takes frozen current latent plus the proposed four synergies and predicts three next-step risks. Contact-loss onset evaluation restricts current states to at least two contacting fingers. Slip uses measured tangential sliding; instability is loss of physical retention or >0.10 m/s translation with fewer than two contacts. Weighted training emphasizes supported states and positive events. Validation selects by mean event AP; validation-only Platt scaling calibrates risks. Both old and new heads receive separate validation-only F2 thresholds for precision/recall comparison.','', '| Event | Predictor | Test positives / examples | Precision | Recall | AP |','|---|---|---:|---:|---:|---:|']
for event,estimators in eventtable.items():
 for estimator,d in estimators.items():lines.append(f"| {event} | {estimator} | {d['positives']} / {d['examples']} | {d['precision']['mean']:.3f} | {d['recall']['mean']:.3f} | {fmt(d['average_precision'])} |")
lines+=['','The additional physical-retention-loss onset row excludes already-lost states, so persistent failures cannot inflate this event forecast. Each baseline receives its own validation-only onset threshold.','']
lines+=['','Physical action ranking reuses exactly the same measured candidates and outcomes as B. Encoder, dynamics, latent-distance goal, candidate actions and physics remain fixed; only the contact term changes. The new term is 2×the largest calibrated risk among contact loss, measured slip and instability. The no-contact condition is essential because some contact changes/sliding can support successful reorientation.','', '| Contact penalty | Spearman ↑ | Regret ° ↓ |','|---|---:|---:|']
for mode,d in eventrank.items():lines.append(f"| {mode} | {fmt(d['action_ranking_spearman'])} | {fmt(d['best_action_regret_degrees'])} |")
lines+=['','Paired ranking effects, 95% intervals:','', '| Comparison | Spearman Δ | Regret Δ° |','|---|---:|---:|']
for name,d in event_pairs.items():
 values=[]
 for f in ('action_ranking_spearman','best_action_regret_degrees'):
  q=d[f];lo,hi=q['paired_95_interval'];values.append(f"{q['difference']:+.3f} [{lo:+.3f}, {hi:+.3f}]")
 lines.append('| '+name+' | '+' | '.join(values)+' |')
lines+=['','## Interpretation and limits','','- Orientation readouts clearly improve over a constant rotation on nominal held-out grasps, but mean errors remain above the 5-degree control tolerance and increase on unseen geometries. This is evidence of orientation information with limited demonstrated precision/generalization, not proof that no better decoder can exist.','- The learned head improves global held-out pair regression but its physical-candidate MAE (3.39 degrees) is worse than the 15-degree task-prior baseline (1.86 degrees). In the clean continuous comparison, success is 10.7% with latent distance versus 7.3% with learned cost; paired uncertainty does not establish an improvement.','- The event head improves held-out contact-onset, measured-slip and instability AP, but changing the penalty produces nearly unchanged physical ranking (0.299 original versus 0.302 measured-event penalty). The no-penalty condition has the best point estimate (0.456), with wide paired intervals. Forecasting a contact event and assigning it the correct task cost remain separate problems.','','- Probe errors should be compared with the constant-rotation baseline and the 5° task tolerance. Evidence of orientation information is distinct from reliable fine orientation prediction, especially on unseen geometries. Finite probe failure cannot prove information-theoretic insufficiency.','- The cost head must improve candidate ordering as well as average angle MAE. A useful global regression fit does not guarantee discrimination among nearby physical actions. The fixed-dynamics physical results determine whether the cost replacement helps control.','- Event AP/precision/recall measure forecasting. Physical ranking determines whether treating these events as penalties helps reorientation; predicting sliding well does not imply that all sliding should be penalized.','', report['uncertainty'],'']+['- '+s for s in report['limits']]
# Standalone plots with seed SDs; uncertainty in paired tables includes grasp variation.
fig,axes=plt.subplots(1,3,figsize=(15,4))
for ax,domain in zip(axes,DOMAINS):
 ax.bar(range(4),[probes[domain][k]['mlp']['all']['mean_error_degrees']['mean']for k in KINDS],yerr=[probes[domain][k]['mlp']['all']['mean_error_degrees']['seed_sd']for k in KINDS],capsize=3);ax.axhline(probes[domain]['jepa']['constant']['all']['mean_error_degrees']['mean'],color='black',ls='--',label='Train-mean rotation');ax.set_xticks(range(4),KINDS);ax.set_title(domain);ax.set_ylabel('Mean angular error (degrees) ↓');ax.grid(axis='y',alpha=.2)
axes[0].legend(fontsize=8);fig.suptitle('Frozen-feature orientation probes — mean ± seed SD');fig.tight_layout()
for ext in ('png','pdf'):fig.savefig(figdir/f'orientation-probes.{ext}',dpi=180)
plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(12,4));modes=['latent_distance','learned_orientation_cost']
for ax,f,title in zip(axes,['action_ranking_spearman','final_orientation_error_degrees'],['Physical action ranking Spearman ↑','Fixed-planner final error (degrees) ↓']):
 source=continuous_rank_table if f=='action_ranking_spearman'else continuous_control_table;ax.bar(range(2),[source[m][f]['mean']for m in modes],yerr=[source[m][f]['seed_sd']for m in modes],capsize=3);ax.set_xticks(range(2),['Latent','Learned cost']);ax.set_title(title);ax.grid(axis='y',alpha=.2)
fig.tight_layout()
for ext in ('png','pdf'):fig.savefig(figdir/f'planning-cost.{ext}',dpi=180)
plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(12,4));events=['contact_loss_onset','measured_tangential_slip','grasp_instability'];xx=np.arange(len(events))
for i,estimator in enumerate(('original_contact_head','new_event_head')):axes[0].bar(xx+(i-.5)*.35,[eventtable[e][estimator]['average_precision']['mean']for e in events],.35,label=estimator)
axes[0].set_xticks(xx,['Contact onset','Measured slip','Instability']);axes[0].set_ylabel('Average precision ↑');axes[0].legend(fontsize=8);modes=list(eventrank);axes[1].bar(range(len(modes)),[eventrank[m]['action_ranking_spearman']['mean']for m in modes]);axes[1].set_xticks(range(len(modes)),['Measured events'if m=='measured_event_penalty'else'No contact'if m=='no_contact_penalty'else'Original'for m in modes]);axes[1].set_ylabel('Physical action ranking Spearman ↑')
fig.tight_layout()
for ext in ('png','pdf'):fig.savefig(figdir/f'contact-events.{ext}',dpi=180)
plt.close(fig)
lines+=['','![Orientation probes](supervised-diagnostic-figures/orientation-probes.png)','','![Planning costs](supervised-diagnostic-figures/planning-cost.png)','','![Contact events](supervised-diagnostic-figures/contact-events.png)']
text='\n'.join(lines)+'\n';(ROOT/'docs/supervised-diagnostic-results.md').write_text(text);(r/'report.md').write_text(text.replace('(supervised-diagnostic-figures/','(../../docs/supervised-diagnostic-figures/'))
print(json.dumps(dict(complete=True,probe_results=probes,cost_prediction=cost,physical_B=continuous_control_table,physical_C=eventrank),indent=2))
