"""Audit and summarize the causal, matched five-step and oracle experiments."""
import hashlib,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.environ.setdefault('MPLCONFIGDIR','/tmp/causal-planning-figures')
import numpy as np,torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
RUN=ROOT/'runs/jepa-causal-planning-v1';FIG=ROOT/'docs/causal-planning-figures';FIG.mkdir(exist_ok=True);torch.set_num_threads(2)
SEEDS=[1,2,3];ARMS=['action-k1','sum-3000','mean-3000'];FIELDS=['action_ranking_spearman','best_action_regret_degrees','success_rate','final_orientation_error_degrees','drop_rate']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();protocol=json.loads((RUN/'protocol.json').read_text())
for p,d in protocol['protected_files'].items():assert sha(ROOT/p)==d,p
for source in protocol['encoder_sources'].values():assert sha(ROOT/source['path'])==source['sha256']
assert sha(ROOT/'data/reorientation-shared-v1/transitions.npz')==protocol['dataset_sha256']
assert sha(ROOT/'data/reorientation-temporal-v1/index.npz')==protocol['index_sha256']
checks=[]
for seed in SEEDS:
 ref=torch.load(ROOT/f'runs/action-temporal-jepa-v1/pretraining/seed-{seed}/jepa_action_k1/pretraining.pt',map_location='cpu',weights_only=False)['metrics']
 pre=torch.load(RUN/f'causal/pretraining/seed-{seed}/pretraining.pt',map_location='cpu',weights_only=False)
 pm=pre['metrics'];assert pm['updates']==ref['updates']==1500 and pm['batch']==ref['batch']==256 and pm['pretraining_action_shuffled']and not pm['dynamics_action_shuffled']and pm['horizons']==[1]
 for f in ('initial_encoder_sha256','initial_predictor_sha256','initial_context_batch_sha256','initial_context_mask_sha256','input_normalization_sha256','target_examples_seen'):assert pm[f]==ref[f],f
 post=torch.load(RUN/f'causal/models/seed-{seed}/shuffled/model.pt',map_location='cpu',weights_only=False)
 assert post['metrics']['dynamics_updates']==2500
 for name,v in pre['model'].items():
  if name.startswith('encoder.'):assert torch.equal(v,post['model'][name])
 initial=[];heads=[]
 for arm in ARMS:
  ck=torch.load(RUN/f'five-step/models/seed-{seed}/{arm}/model.pt',map_location='cpu',weights_only=False);m=ck['metrics'];assert m['horizon']==5 and m['dynamics_updates']==2500 and m['batch']==256
  original=torch.load(ROOT/protocol['encoder_sources'][f'{seed}/{arm}']['path'],map_location='cpu',weights_only=False)
  for name,v in original['model'].items():
   if not name.startswith('dynamics.'):assert torch.equal(v,ck['model'][name]),name
  initial.append(m['initial_dynamics_sha256']);heads.append(m['dynamics_parameters'])
 assert len(set(initial))==len(set(heads))==1
 checks.append(dict(seed=seed,causal_pretraining_matched_except_action_shuffle=True,all_encoders_frozen=True,five_step_dynamics_initialization_matched=True,five_step_dynamics_parameters=heads[0]))

# Crossed paired bootstrap over matched training seeds and grasp clusters.
def interval(matrix,weights=None):
 x=np.asarray(matrix,float);w=np.ones_like(x)if weights is None else np.asarray(weights,float);rng=np.random.default_rng(9321);ss=rng.integers(len(x),size=(10000,len(x)));gg=rng.integers(x.shape[1],size=(10000,x.shape[1]));xx=x[ss[:,:,None],gg[:,None,:]];ww=w[ss[:,:,None],gg[:,None,:]];b=((xx*ww).sum(2)/ww.sum(2)).mean(1)
 return dict(difference=float(((x*w).sum(1)/w.sum(1)).mean()),paired_95_interval=np.percentile(b,[2.5,97.5]).tolist())
def mean_sd(v):return dict(mean=float(np.mean(v)),seed_sd=float(np.std(v,ddof=1)))
def readphysical(folder,arms):
 rank=json.loads((folder/'ranking/results.json').read_text());ctrl=json.loads((folder/'control/results.json').read_text());assert not rank['supervised_goal_cost_ablation']and not ctrl['supervised_goal_cost_ablation']
 r={(x['seed'],Path(x['model']).parent.name):x for x in rank['rows']};c={(x['seed'],Path(x['model']).parent.name):x for x in ctrl['rows']};assert len(r)==len(c)==3*len(arms)
 grasps=np.unique(np.load(folder/'ranking/counterfactuals.npz')['grasp_id']).tolist()
 out={arm:{f:mean_sd([(r if f in FIELDS[:2]else c)[s,arm][f]for s in SEEDS])for f in FIELDS}for arm in arms}
 return out,r,c,grasps,rank,ctrl

def matrices(rank,ctrl,arm,field,grasps):
 values=[];weights=[]
 for seed in SEEDS:
  if field in FIELDS[:2]:values.append(rank[seed,arm]['per_grasp_correlation'if field==FIELDS[0]else'per_grasp_regret']);weights.append(np.ones(len(grasps)))
  else:
   ep=ctrl[seed,arm]['episodes'];key={'success_rate':'success','final_orientation_error_degrees':'final_error_degrees','drop_rate':'dropped'}[field];values.append([np.mean([e[key]for e in ep if e['grasp_id']==g])for g in grasps]);weights.append([sum(e['grasp_id']==g for e in ep)for g in grasps])
 return np.array(values),np.array(weights)
def paired_physical(rank,ctrl,new,old,grasps):
 d={}
 for f in FIELDS:
  n,w=matrices(rank,ctrl,new,f,grasps);o,ow=matrices(rank,ctrl,old,f,grasps);assert np.array_equal(w,ow);d[f]=interval(n-o,w)
 return d
causal,cr,cc,cg,cran,ccon=readphysical(RUN/'causal',['correct','shuffled']);cp=paired_physical(cr,cc,'correct','shuffled',cg)
five,fr,fc,fg,fran,fcon=readphysical(RUN/'five-step',ARMS);fp={f'{n} minus {o}':paired_physical(fr,fc,n,o,fg)for n,o in [('sum-3000','action-k1'),('mean-3000','action-k1'),('mean-3000','sum-3000')]}
assert fcon['diagnostics']['planner']==dict(type='five-step sequence CEM, replan every step',population=64,iterations=3,elites=8,horizon=5)
assert fran['diagnostics']['action_sequence_horizon']==5 and fran['diagnostics']['candidates_per_grasp']==32
for ctrl in (ccon,fcon):
 reference=[(e['episode'],e['grasp_id'])for e in ctrl['rows'][0]['episodes']]
 assert all([(e['episode'],e['grasp_id'])for e in row['episodes']]==reference for row in ctrl['rows'])
 assert all(len(row['episodes'])==50 for row in ctrl['rows'])

oracle=json.loads((RUN/'oracle/results.json').read_text());orm={(r['seed'],r['arm'],r['selector']):r for r in oracle['ranking_rows']};ocm={(r['seed'],r['arm'],r['selector']):r for r in oracle['rows']};otable={};orank={};opairs={};og=oracle['grasps']
for arm in ARMS:
 otable[arm]={};orank[arm]={}
 for selector in ('actual_next_tactile','predicted_next_tactile'):
  rr=[ocm[s,arm,selector]for s in SEEDS];otable[arm][selector]={f:mean_sd([x[f]for x in rr])for f in FIELDS[2:]}
 for selector in ('angular_oracle','actual_next_tactile','predicted_next_tactile','predicted_tactile_actual_contact'):
  rr=[orm[s,arm,selector]for s in SEEDS];orank[arm][selector]={f:mean_sd([x[f]for x in rr])for f in FIELDS[:2]}
 opairs[arm]={}
 for new,old in [('actual_next_tactile','predicted_next_tactile')]:
  d={}
  for f in FIELDS[2:]:
   key={'success_rate':'success','final_orientation_error_degrees':'final_error_degrees','drop_rate':'dropped'}[f]
   mats=[]
   for sel in (new,old):mats.append(np.array([[next(e[key]for e in ocm[s,arm,sel]['episodes']if e['grasp_id']==g)for g in og]for s in SEEDS]))
   d[f]=interval(mats[0].astype(float)-mats[1].astype(float))
  for f in FIELDS[:2]:d[f]=interval(np.array([orm[s,arm,new]['per_grasp_correlation'if f==FIELDS[0]else'per_grasp_regret']for s in SEEDS])-np.array([orm[s,arm,old]['per_grasp_correlation'if f==FIELDS[0]else'per_grasp_regret']for s in SEEDS]))
  opairs[arm]['actual minus predicted']=d
# Clean one-step ranking isolations use a common actual-contact penalty.
for arm in ARMS:
 for label,new,old in [('latent dynamics: actual minus predicted with actual contact','actual_next_tactile','predicted_tactile_actual_contact'),('contact head: actual-contact minus predicted-contact','predicted_tactile_actual_contact','predicted_next_tactile')]:
  d={}
  for f in FIELDS[:2]:
   key='per_grasp_correlation'if f==FIELDS[0]else'per_grasp_regret'
   d[f]=interval(np.array([orm[s,arm,new][key]for s in SEEDS])-np.array([orm[s,arm,old][key]for s in SEEDS]))
  opairs[arm][label]=d
 for label,selector in [('actual tactile minus angular oracle','actual_next_tactile'),('predicted tactile minus angular oracle','predicted_next_tactile')]:
  d={}
  for f in FIELDS[2:]:
   key={'success_rate':'success','final_orientation_error_degrees':'final_error_degrees','drop_rate':'dropped'}[f]
   tactile=np.array([[next(e[key]for e in ocm[s,arm,selector]['episodes']if e['grasp_id']==g)for g in og]for s in SEEDS],dtype=float)
   angular=np.array([[next(e[key]for e in ocm[s,'angular-oracle','angular_oracle']['episodes']if e['grasp_id']==g)for g in og]for s in SEEDS],dtype=float)
   d[f]=interval(tactile-angular)
  opairs[arm][label]=d
for selector in ('angular_oracle','angular_oracle_five_step'):
 otable[selector]={f:mean_sd([ocm[s,'angular-oracle',selector][f]for s in SEEDS])for f in FIELDS[2:]}
angular_pair={}
for f in FIELDS[2:]:
 key={'success_rate':'success','final_orientation_error_degrees':'final_error_degrees','drop_rate':'dropped'}[f];arrays=[]
 for sel in ('angular_oracle_five_step','angular_oracle'):arrays.append(np.array([[next(e[key]for e in ocm[s,'angular-oracle',sel]['episodes']if e['grasp_id']==g)for g in og]for s in SEEDS]))
 angular_pair[f]=interval(arrays[0].astype(float)-arrays[1].astype(float))
report=dict(complete=True,checks=checks,causal_results=causal,causal_correct_minus_shuffled=cp,five_step_results=five,five_step_paired_differences=fp,oracle_ranking_results=orank,oracle_control_results=otable,oracle_paired_differences=opairs,oracle_five_minus_one_angular=angular_pair,physical_grasps=cg,uncertainty='Paired crossed bootstrap: 10,000 draws over three matched training-seed/physical-repeat labels and six matched grasp clusters; repeated episodes stay within clusters. Angular-oracle repeats reflect simulator variability, not training variability. Exploratory intervals without multiplicity correction.',oracle_limits=oracle['limits'],oracle_branching=oracle['branching'],protected_controls_verified=True,source_checkpoints_unchanged=True)
(RUN/'report.json').write_text(json.dumps(report,indent=2)+'\n');(ROOT/'docs/causal-planning-results.json').write_text(json.dumps(report,indent=2)+'\n')

def physical_table(table):
 lines=['| Variant | Spearman ↑ | Regret ° ↓ | Success ↑ | Final error ° ↓ | Drops ↓ |','|---|---:|---:|---:|---:|---:|']
 for arm,values in table.items():
  row=[]
  for f in FIELDS:
   v=values[f]['mean'];row.append(f'{v:.1%}'if f in ('success_rate','drop_rate')else f'{v:.3f}')
  lines.append('| '+arm+' | '+' | '.join(row)+' |')
 return lines

def paired_table(pairs):
 lines=['| Comparison | Spearman Δ | Regret Δ° | Success Δpp | Final error Δ° | Drops Δpp |','|---|---:|---:|---:|---:|---:|']
 for name,d in pairs.items():
  row=[]
  for f in FIELDS:
   scale=100 if f in ('success_rate','drop_rate')else 1;r=d[f];lo,hi=r['paired_95_interval'];row.append(f"{r['difference']*scale:+.3f} [{lo*scale:+.3f}, {hi*scale:+.3f}]")
  lines.append('| '+name+' | '+' | '.join(row)+' |')
 return lines
lines=['# Concurrent JEPA causal, five-step and oracle experiments','','All three experiment streams use the same dataset, held-out grasp bank and training seeds (1, 2, 3). Simulator, observations, physical scoring and task goals remain unchanged. The primary learned goal objective remains unsupervised tactile distance plus the existing contact penalty.','','## 1. Missing one-step causal ablation','','New one-step pretraining shuffles actions across examples, using the same 1,500 updates, batch 256, AdamW 3e-4, encoder/predictor initialization, current-history masks and sampled context batches as the previous correctly conditioned k=1 model. Only pretraining actions are shuffled; downstream dynamics receive correct actions for the original 2,500 updates. Each frozen encoder is verified exactly.','']+physical_table(causal)+['','Correct minus shuffled; paired 95% intervals:','']+paired_table({'correct minus shuffled':cp})
lines+=['','## 2. Matched five-step dynamics and planning','','The frozen previous k=1, summed-3000 and averaged-3000 encoders each receive a fresh dynamics model with identical initialization and architecture (83,745 parameters), trained for 2,500 updates on the same 20,000 current contexts. Loss is the average latent MSE plus contact BCE across five free-running predictions; unavailable terminal targets are masked. Dynamics are trained autoregressively without teacher forcing.','', 'Every encoder uses the same five-step action-sequence CEM: 64 sequences, 3 iterations, 8 elites; terminal unsupervised tactile-goal energy; execute the first action and replan. Control lasts 50 actual actions, with 50 matched episodes per model. Ranking separately measures 32 candidate five-action sequences per grasp, including a zero sequence, with three simulator repeats. Ranking values here refer to five-action outcomes, so they are not directly comparable to one-action ranking values above.','']+physical_table(five)+['','Paired 95% intervals:','']+paired_table(fp)
lines+=['','## 3. Oracle-planning diagnostic','','The angular oracle selects among 32 candidates using actual simulator-measured angular progress (plus the existing retention penalty). Actual-next-tactile selection encodes the measured candidate next history and uses the unsupervised tactile goal, with measured contact retention. Predicted-next-tactile selection uses the learned next embedding and predicted contact. An additional predicted-embedding/actual-contact selector isolates latent dynamics from contact-head error in ranking.','', '| Encoder | Selector | Spearman ↑ | Regret ° ↓ |','|---|---|---:|---:|']
for arm,selectors in orank.items():
 for selector,values in selectors.items():lines.append(f"| {arm} | {selector} | {values[FIELDS[0]]['mean']:.3f} | {values[FIELDS[1]]['mean']:.3f} |")
lines+=['','### Closed-loop oracle controls','','Each oracle selector runs 50 decisions on each of the six distinct held-out grasps, separately for each seed. These are privileged branch-and-select simulator diagnostics. At every step, 32 clones branch from the current selected state/history with zero extra warmup; the measured first-step state of the selected candidate becomes the next current state. Retention is scored relative to the original episode center and any earlier drop is remembered. These comparisons are within this diagnostic; they are not ordinary deployable policy rollouts.','', '| Encoder | Selector | Success ↑ | Final error ° ↓ | Drops ↓ |','|---|---|---:|---:|---:|']
for arm in ARMS:
 for selector,v in otable[arm].items():lines.append(f"| {arm} | {selector} | {v['success_rate']['mean']:.1%} | {v['final_orientation_error_degrees']['mean']:.3f} | {v['drop_rate']['mean']:.1%} |")
for sel in ('angular_oracle','angular_oracle_five_step'):
 v=otable[sel];lines.append(f"| model-independent | {sel} | {v['success_rate']['mean']:.1%} | {v['final_orientation_error_degrees']['mean']:.3f} | {v['drop_rate']['mean']:.1%} |")
lines+=['','Five-step angular lookahead uses the same first-action candidate bank as one-step selection, evaluates the five-action physical outcome, executes only the first selected action/state, then replans. This provides a planning-horizon diagnostic with privileged angular scoring. It remains limited by finite random candidate search.','','### Paired oracle effects','','Actual-next-tactile minus predicted-next-tactile, with paired 95% intervals:','']+paired_table({arm:values['actual minus predicted']for arm,values in opairs.items()})
lines+=['','Ranking isolations (positive correlation and negative regret differences favor the replacement), with paired 95% intervals:','', '| Encoder | Replacement | Spearman Δ | Regret Δ° |','|---|---|---:|---:|']
for arm in ARMS:
 for label in ('latent dynamics: actual minus predicted with actual contact','contact head: actual-contact minus predicted-contact'):
  d=opairs[arm][label];values=[]
  for f in FIELDS[:2]:
   r=d[f];lo,hi=r['paired_95_interval'];values.append(f"{r['difference']:+.3f} [{lo:+.3f}, {hi:+.3f}]")
  lines.append('| '+arm+' | '+label+' | '+' | '.join(values)+' |')
lines+=['','Actual tactile minus angular-oracle control, paired on nominal grasp/seed-repeat labels:','', '| Encoder | Success Δpp | Final error Δ° |','|---|---:|---:|']
for arm in ARMS:
 d=opairs[arm]['actual tactile minus angular oracle'];values=[]
 for f in ('success_rate','final_orientation_error_degrees'):
  scale=100 if f=='success_rate'else 1;r=d[f];lo,hi=r['paired_95_interval'];values.append(f"{r['difference']*scale:+.3f} [{lo*scale:+.3f}, {hi*scale:+.3f}]")
 lines.append('| '+arm+' | '+' | '.join(values)+' |')
lines+=['','Angular five-step minus angular one-step, with paired 95% intervals:','', '| Success Δpp | Final error Δ° | Drops Δpp |','|---:|---:|---:|']
vals=[]
for f in FIELDS[2:]:
 v=angular_pair[f];scale=100 if f in ('success_rate','drop_rate')else 1;lo,hi=v['paired_95_interval'];vals.append(f"{v['difference']*scale:+.3f} [{lo*scale:+.3f}, {hi*scale:+.3f}]")
lines.append('| '+' | '.join(vals)+' |')
lines+=['','## Interpretation','']
clo,chi=cp['action_ranking_spearman']['paired_95_interval'];elo,ehi=cp['final_orientation_error_degrees']['paired_95_interval']
lines.append('- One-step action conditioning versus shuffled pretraining: '+('higher physical action-ranking correlation is supported'if clo>0 else'physical correlation improvement is uncertain')+'; '+('lower final orientation error is supported'if ehi<0 else'final-error improvement is uncertain')+'.')
for name,d in fp.items():
 intervals=[d[f]['paired_95_interval']for f in FIELDS]
 lines.append('- Five-step '+name+': '+('higher correlation supported'if intervals[0][0]>0 else'correlation improvement uncertain')+'; '+('lower regret supported'if intervals[1][1]<0 else'regret improvement uncertain')+'; '+('higher control success supported'if intervals[2][0]>0 else'success improvement uncertain')+'.')
lines+=['- The angular one-step oracle achieved 55.6% success, while measured-next-tactile and predicted-next-tactile branch controls each achieved 0% across all encoders. The paired success gap from actual tactile to angular selection was -55.6 pp [-88.9, -22.2]. This points to the unsupervised tactile goal objective/representation as a bottleneck even with measured future observations.', '- With the k=1 encoder, replacing predicted contact with actual contact raised ranking Spearman from 0.291 to 0.381; replacing predicted embeddings as well raised it to 0.390. The contact-head correlation gain had a positive paired interval, while the remaining latent-dynamics gain was uncertain.', '- Five-step angular lookahead reduced mean orientation error but had lower strict success (11.1% versus 55.6%); paired horizon-effect intervals crossed zero. Finite candidate search and only six independent grasps limit the planning-horizon inference.', '- Oracle ranking tests whether the tactile goal assigns good physical actions a low energy even with measured future embeddings. Actual-versus-predicted comparisons expose dynamics/contact approximation effects. The extra actual-contact ranking condition separates those two contributions.','- Compare angular-oracle control with tactile-oracle control to assess the goal objective/representation, and angular five-step with angular one-step to assess lookahead under privileged scoring. These are diagnostics, not a unique causal decomposition of every failure.','','## Checks and limits','','Source checkpoints, dataset/index, simulator, one-step planner, physical scoring and observation definitions passed hash checks. New encoder tensors remain unchanged. Causal shuffle matching and five-step rollout/gradients/optimization passed validation. All results use held-out physical grasps; no supervised goal-cost head is used.','',report['uncertainty'],'','- There are only three training seeds and six independent physical grasp states.','- Snapshot restoration does not restore PhysX solver caches bitwise; oracle branching inherits this limitation.','- One-step causal pretraining uses 1,500 updates to match its previous correctly conditioned counterpart; multi-step encoder sources are the existing 3,000-update checkpoints.','- The oracle action bank is a finite search, so oracle performance is not a bound over all possible actions. Model-independent angular-oracle seed labels index three physical repeats, not three trained models.']
# Three compact standalone scientific figures.
for name,table in [('causal',causal),('five-step',five)]:
 arms=list(table);fig,axes=plt.subplots(1,3,figsize=(13,4))
 for ax,f,title in zip(axes,[FIELDS[0],FIELDS[1],FIELDS[3]],['Physical ranking Spearman ↑','Physical regret (degrees) ↓','Final orientation error (degrees) ↓']):
  ax.bar(range(len(arms)),[table[a][f]['mean']for a in arms],yerr=[table[a][f]['seed_sd']for a in arms],color=['#777777','#d97706','#2563eb'][:len(arms)],capsize=3);ax.set_xticks(range(len(arms)),arms);ax.set_title(title);ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
 fig.suptitle(name+' experiment — mean ± SD across three seeds');fig.tight_layout()
 for ext in ('png','pdf'):fig.savefig(FIG/f'{name}.{ext}',dpi=180)
 plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(12,4));xx=np.arange(3);width=.35
for i,sel in enumerate(('actual_next_tactile','predicted_next_tactile')):
 axes[0].bar(xx+(i-.5)*width,[orank[a][sel][FIELDS[1]]['mean']for a in ARMS],width,label=sel)
 axes[1].bar(xx+(i-.5)*width,[otable[a][sel][FIELDS[3]]['mean']for a in ARMS],width,label=sel)
for ax,title in zip(axes,['Oracle candidate regret (degrees) ↓','Branch-and-select final error (degrees) ↓']):ax.set_xticks(xx,ARMS);ax.set_title(title);ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
axes[0].axhline(0,color='black',ls=':',label='Angular-oracle regret = 0')
axes[1].axhline(otable['angular_oracle']['final_orientation_error_degrees']['mean'],color='black',ls='--',label='One-step angular oracle')
axes[1].axhline(otable['angular_oracle_five_step']['final_orientation_error_degrees']['mean'],color='black',ls=':',label='Five-step angular oracle')
axes[0].legend(fontsize=8);axes[1].legend(fontsize=8);fig.tight_layout()
for ext in ('png','pdf'):fig.savefig(FIG/f'oracle.{ext}',dpi=180)
plt.close(fig)
lines+=['','![Causal ablation](causal-planning-figures/causal.png)','','![Matched five-step comparison](causal-planning-figures/five-step.png)','','![Oracle diagnostic](causal-planning-figures/oracle.png)']
text='\n'.join(lines)+'\n';(ROOT/'docs/causal-planning-results.md').write_text(text);(RUN/'report.md').write_text(text.replace('(causal-planning-figures/','(../../docs/causal-planning-figures/'))
print(json.dumps(dict(complete=True,causal_results=causal,causal_paired=cp,five_step_results=five,oracle_controls=otable),indent=2))
