#!/usr/bin/env python3
"""Render the existing paper figures in a minimal labeled-bar style.
Reads only the packaged numerical snapshots; no experiment is run or modified.
"""
from pathlib import Path
import json, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Polygon,Patch
from matplotlib.lines import Line2D

P=Path(__file__).resolve().parents[1]; D=P/'source_data'
seed=pd.read_csv(D/'seed_results.csv'); cond=pd.read_csv(D/'conditional_contact.csv'); train=pd.read_csv(D/'training_full.csv'); metrics=pd.read_csv(D/'representation_metrics.csv'); extended=pd.read_csv(D/'extended_training.csv'); flow=pd.read_csv(D/'flow_baselines.csv'); legacy=pd.read_csv(D/'legacy_figure_data.csv')
manifest=json.loads((P/'figure_manifest.json').read_text()); captions_file=P/'captions/figure_captions.md'; oldcap={m.group(1):m.group(2).strip() for m in re.finditer(r'^\*\*(.+?)\.\*\*\s*(.*?)(?=\n\n\*\*|\Z)',captions_file.read_text(),re.M|re.S)}
methods=['BC','DAgger','Offline LeWAM','Prog. + Adapt.','Abrupt + Adapt.','Prog. − Adapt.','Abrupt − Adapt.'];codes=dict(zip(methods,['D','B','E','F','G','A','C'])); blue='#477da0'; orange='#d18b54'; gray='#85898c'; slate='#5d6f79'; teal='#5e938c'; warm='#b99b73'; purple='#887c9c'; linecols=[blue,orange,teal,purple]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white','axes.axisbelow':True})
files=[];texts={};bar_count=0;label_count=0

def one(method,bank,metric,mode=None):
 mode=mode or ('deterministic' if method in methods[:2] else 'best_of_k');a=seed[(seed.label==method)&(seed.bank==bank)&(seed['mode']==mode)].sort_values('seed');assert a.seed.tolist()==[42,123,456],(method,bank,mode);return a[metric].to_numpy(float)
def mu(v):
 a=np.asarray(v,dtype=float);a=a[np.isfinite(a)];return (float(a.mean()),float(a.std(ddof=1)) if len(a)>1 else 0.) if len(a) else (np.nan,np.nan)
def axstyle(ax,letter,ylabel,zero=True):
 ax.set_ylabel(ylabel);ax.text(-.10,1.035,f'({letter})',transform=ax.transAxes,fontweight='bold',fontsize=9);ax.grid(axis='y',color='#dedede',lw=.45);ax.set_axisbelow(True)
 if zero:ax.axhline(0,color='#888',lw=.5,zorder=1)
def bars(ax,cats,series,ylabel,letter,scale=1,precision=1,ylim=None,rotate=30,legend=True,fmt=None):
 """series: (name,color,list of arrays). Exact means + sample SD; N/A omitted."""
 global bar_count,label_count
 x=np.arange(len(cats));w=.78/max(1,len(series));vals=[]
 for j,(name,color,arrays) in enumerate(series):
  summaries=[mu(v) for v in arrays];yy=np.array([a for a,b in summaries])*scale;ee=np.array([b for a,b in summaries])*scale;vals.extend([(a,b) for a,b in zip(yy,ee) if np.isfinite(a)])
  positions=x+(j-(len(series)-1)/2)*w
  for k,(pos,value,error) in enumerate(zip(positions,yy,ee)):
   if not np.isfinite(value):continue
   ax.bar(pos,value,w*.93,color=color,label=name if k==0 else None,zorder=2);bar_count+=1
   if error>0:ax.errorbar(pos,value,yerr=error,fmt='none',ecolor='#333333',elinewidth=.6,capsize=1.6,zorder=3)
   offset=(4+5*j) if value>=0 else -(4+5*j);va='bottom' if value>=0 else 'top';anchor=value+error if value>=0 else value-error
   text=(fmt(value) if fmt else f'{value:.{precision}f}');ax.annotate(text,(pos,anchor),xytext=(0,offset),textcoords='offset points',ha='center',va=va,fontsize=6,clip_on=False,zorder=5);label_count+=1
 ax.set_xticks(x,cats,rotation=rotate,ha='right' if rotate else 'center');axstyle(ax,letter,ylabel)
 if ylim:ax.set_ylim(*ylim)
 elif vals:
  low=min(0,min(a-b for a,b in vals));high=max(0,max(a+b for a,b in vals));span=max(high-low,1);ax.set_ylim(low-.17*span if low<0 else 0,high+.22*span)
 if legend and len(series)>1:ax.legend(handles=[Patch(color=c,label=n) for n,c,_ in series],frameon=False,loc='upper left',ncol=min(3,len(series)),fontsize=6)
def save(name,fig,caption=None):
 entry=manifest[name];group=entry['group']
 for ext in ('pdf','svg','png'):
  f=P/'figures'/group/ext/f'{name}.{ext}';fig.savefig(f,bbox_inches='tight',dpi=350 if ext=='png' else None,facecolor='white')
  if ext=='svg':f.write_text('\n'.join(line.rstrip() for line in f.read_text().splitlines())+'\n')
 files.append(name);texts[name]=caption or oldcap.get(name,'');plt.close(fig)
def metric_series(bank,field,ms=methods,mode=None):return [one(m,bank,field,mode) for m in ms]
def pair_metric(bank,ms=methods,fields=('official','object')):return [('Official',blue,[one(m,bank,fields[0]) for m in ms]),('Object-only',orange,[one(m,bank,fields[1]) for m in ms])]
cap1='Seven methods on the regular expert-route and randomized OOD banks (100 episodes per bank). Bars are three-seed means and error bars are sample SD. LeWAM uses Best-of-K; BC and DAgger use deterministic inference. The upstream model may overlap route families.'
fig,axes=plt.subplots(1,2,figsize=(10.5,3.4),constrained_layout=True)
for i,b in enumerate(('regular','ood')):bars(axes[i],methods,pair_metric(b),'Success (%)',chr(97+i),scale=100,ylim=(0,105),rotate=34,legend=i==0);axes[i].set_title('Regular held-out' if b=='regular' else 'Random OOD')
save('fig01_main_performance',fig,cap1)
fig,ax=plt.subplots(figsize=(8,3.2),constrained_layout=True);bars(ax,methods,pair_metric('ood'),'Success (%)','a',scale=100,ylim=(0,28),rotate=30);save('fig01b_ood_detail',fig,'Random OOD detail from Figure 1, shown with a 0–28% scale. Bars are three-seed means; error bars are sample SD.')
# The two categories are adaptation; color is removal strategy.
adapt=['With student\nadaptation','Without student\nadaptation'];pairs=[(methods[3],methods[4]),(methods[5],methods[6])]
def ablation(ax,bank,metric,letter):
 series=[('Progressive',blue,[one(pair[0],bank,metric) for pair in pairs]),('Abrupt',orange,[one(pair[1],bank,metric) for pair in pairs])];bars(ax,adapt,series,'Success (%)',letter,scale=100,ylim=(0,105),rotate=0,legend=letter=='a')
cap2='Fixed-budget DAgger strategies on regular and OOD banks. Bars show three-seed means and error bars sample SD. All use 17k downstream updates, 15k learner actions, and 3k expert queries per seed. Blind training durations differ, adaptation removal reallocates updates, and every method retains the adapted privileged teacher. Abrupt + Adapt. used two-rank rather than four-rank DDP. Three seeds provide limited precision.'
fig,axes=plt.subplots(1,2,figsize=(7,3.1),constrained_layout=True)
for i,b in enumerate(('regular','ood')):ablation(axes[i],b,'official',chr(97+i));axes[i].set_title('Regular official' if b=='regular' else 'OOD official')
save('fig02_modality_adaptation_ablation',fig,cap2)
fig,axes=plt.subplots(2,2,figsize=(7,5.3),constrained_layout=True)
for i,(b,f) in enumerate([(b,f) for b in ('regular','ood') for f in ('official','object')]):ablation(axes.flat[i],b,f,chr(97+i));axes.flat[i].set_title(f'{b.title()} · {"official" if f=="official" else "object-only"}')
save('fig02a_four_metrics',fig,cap2+' Official and object-only success are shown separately.')
contrasts=[(methods[4],methods[3],'Abrupt − progressive\nwith adaptation'),(methods[6],methods[5],'Abrupt − progressive\nwithout adaptation'),(methods[5],methods[3],'Without − with adaptation\nprogressive'),(methods[6],methods[4],'Without − with adaptation\nabrupt')]
fig,axes=plt.subplots(1,2,figsize=(9,3.1),constrained_layout=True)
for i,b in enumerate(('regular','ood')):
 arr=[one(a,b,'official')-one(z,b,'official') for a,z,_ in contrasts];bars(axes[i],[x[2] for x in contrasts],[('Paired difference',blue,arr)],'Difference (percentage points)',chr(97+i),scale=100,rotate=25,legend=False);axes[i].set_title(b.title())
save('fig02b_paired_training_differences',fig,cap2+' Differences are calculated per matched seed before averaging; the zero line indicates no difference.')
# Offline versus interactive DAgger.
arch=['Deterministic\nimitation','Curriculum\nLeWAM'];mpairs=[(methods[0],methods[1]),(methods[2],methods[3])]
def dagger(ax,b,metric,letter):bars(ax,arch,[('Offline',gray,[one(a,b,metric) for a,_ in mpairs]),('DAgger',blue,[one(z,b,metric) for _,z in mpairs])],'Success (%)',letter,scale=100,ylim=(0,105),rotate=0,legend=letter=='a')
cap3='Offline versus DAgger training within deterministic imitation and curriculum LeWAM on the regular and OOD banks. Bars show three-seed means; error bars show sample SD. LeWAM strategies differ in blind training duration and use a privileged teacher.'
fig,axes=plt.subplots(1,2,figsize=(6.7,3),constrained_layout=True)
for i,b in enumerate(('regular','ood')):dagger(axes[i],b,'official',chr(97+i));axes[i].set_title(b.title())
save('fig03_dagger_ablation',fig,cap3)
fig,axes=plt.subplots(2,2,figsize=(7,5.2),constrained_layout=True)
for i,(b,f) in enumerate([(b,f) for b in ('regular','ood') for f in ('official','object')]):dagger(axes.flat[i],b,f,chr(97+i));axes.flat[i].set_title(f'{b.title()} · {f}')
save('fig03b_dagger_four_metrics',fig,cap3+' Official and object-only success are shown separately.')
# Inference success and measured latency.
inference=[('Direct',gray,'direct'),('Best-of-K',blue,'best_of_k'),('Gradient',orange,'grad')]
def inference_success(ax,bank,letter):bars(ax,methods[2:],[(n,c,[one(m,bank,'official',mode) for m in methods[2:]]) for n,c,mode in inference],'Success (%)',letter,scale=100,ylim=(0,105),rotate=32,legend=letter=='a')
fig,axes=plt.subplots(1,3,figsize=(15,3.5),constrained_layout=True)
for i,b in enumerate(('regular','ood')):inference_success(axes[i],b,chr(97+i));axes[i].set_title(b.title())
latcats=['BC','DAgger']+methods[2:];latseries=[]
for name,color,mode in [('Deterministic',slate,'deterministic'),*inference]:
 arrays=[]
 for m in methods:
  arrays.append(one(m,'regular','inference_latency_ms',mode) if ((mode=='deterministic')==(m in methods[:2])) else [])
 latseries.append((name,color,arrays))
bars(axes[2],latcats,latseries,'Latency (ms / decision)','c',rotate=36,legend=False);axes[2].set_title('Regular inference latency')
save('fig04_inference_ablation',fig,'Direct, Best-of-K and gradient inference for five LeWAM configurations on regular and OOD banks, with deterministic baselines in the latency panel. Bars are three-seed means and error bars sample SD. Hardware, timing scope, synchronization, and execution horizons are not fully matched; latency should not be interpreted as a controlled hardware comparison.')
fig,axes=plt.subplots(1,2,figsize=(8,3.1),constrained_layout=True);focus=['DAgger','Abrupt − Adapt.'];focus_modes=[('Deterministic',slate,'deterministic'),*inference]
for i,(field,scale,title) in enumerate([('official',100,'Official success (%)'),('inference_latency_ms',1,'Latency (ms / decision)')]):
 ss=[(name,color,[one(m,'regular',field,mode) if ((mode=='deterministic')==(m=='DAgger')) else [] for m in focus]) for name,color,mode in focus_modes];bars(axes[i],focus,ss,title,chr(97+i),scale=scale,ylim=(0,105) if i==0 else None,rotate=0,legend=i==0)
save('fig04b_inference_tradeoff',fig,'Regular-bank success and measured latency for deterministic DAgger and Abrupt − Adapt. at three LeWAM inference modes. Bars show three-seed means and errors sample SD. Timing scopes and execution horizons differ.')
# No-contact, progress and conditional success.
fig,axes=plt.subplots(1,3,figsize=(12.5,3.4),constrained_layout=True)
for i,(field,title,mul,source) in enumerate([('no_contact_fraction','No contact (%)',100,'seed'),('block_goal_progress','Block progress (sim units)',1,'seed'),('p_success_contact','Official success | contact (%)',100,'cond')]):
 ss=[]
 for bank,color in [('regular',blue),('ood',orange)]:
  arrays=[]
  for m in methods:
   v=one(m,bank,field) if source=='seed' else cond[(cond.method==m)&(cond.bank==bank)].sort_values('seed')[field].to_numpy(float);arrays.append(v)
  ss.append((bank.title(),color,arrays))
 bars(axes[i],methods,ss,title,chr(97+i),scale=mul,ylim=(0,100) if i!=1 else None,rotate=35,legend=i==0)
save('fig05_failure_analysis',fig,'Per-seed no-contact frequency, signed block progress, and official success conditional on contact. Regular and randomized OOD banks are separate. Bars are three-seed means; error bars are sample SD. Conditional success is computed within each seed before averaging.')
fig,axes=plt.subplots(1,3,figsize=(12.5,3.4),constrained_layout=True)
for i,(field,title) in enumerate([('p_contact','Contact probability (%)'),('p_success_contact','Official success | contact (%)'),('p_object_contact','Object success | contact (%)')]):
 ss=[(b.title(),c,[cond[(cond.method==m)&(cond.bank==b)].sort_values('seed')[field].to_numpy(float) for m in methods]) for b,c in [('regular',blue),('ood',orange)]];bars(axes[i],methods,ss,title,chr(97+i),scale=100,ylim=(0,110),rotate=35,legend=i==0)
save('fig05d_contact_conditional',fig,'Contact probability and official and object-only success conditional on contact, calculated from individual episodes within each of three seeds. Bars are means and errors sample SD; denominators are in the source table.')
# Earlier contact intervention uses an independent single-seed protocol.
dg=json.loads((D/'contact_initialization.json').read_text());ck=[('BC','standard-bc-e10'),('Fast-LeWM CEM','fastlewm-curriculum-12k-cem'),('Offline direct','lewam-direct-e5'),('Offline Best-of-K','lewam-best_of_k-e5'),('Offline gradient','lewam-grad-e5')]
fig,ax=plt.subplots(figsize=(7.2,3.2),constrained_layout=True);bars(ax,[a for a,k in ck],[(lab,col,[[dg[f'{cond}/{k}']['success']] for _,k in ck]) for cond,lab,col in [('original','Standard',blue),('contact','Contact initialized',orange)]],'Official success (%)','a',scale=100,ylim=(0,105),rotate=24);save('fig05c_contact_initialization',fig,'Earlier seed-42 randomized OOD diagnostic with 100 paired episodes. Contact initialization changes pusher placement and supplies real sensory history; it is not a touch-only intervention. These are single-seed results.')
# Earlier Fast-LeWM results are single-seed and kept separate.
f=json.loads((D/'fastlewm_preliminary.json').read_text());fig,axes=plt.subplots(1,2,figsize=(10,3.2),constrained_layout=True)
for i in range(2):bars(axes[i],f['labels'][i],[('Success',blue,[[x] for x in f['percent'][i]])],'Official success (%)',chr(97+i),ylim=(0,105),rotate=36,legend=False)
save('fig07_fastlewm_preliminary',fig,'Earlier Fast-LeWM experiments on the original overlapping evaluation bank, each from one training seed. The scratch CEM model has a different goal interface. CEM and learned action heads are different control protocols; no seed SD is available.')
fig,ax=plt.subplots(figsize=(8.5,3.2),constrained_layout=True);bars(ax,methods,pair_metric('regular',fields=('unsolved_official','unsolved_object')),'Success among initially unsolved (%)','a',scale=100,ylim=(0,105),rotate=30);save('app01_initially_unsolved',fig,'Success restricted to the 64 initially object-unsolved regular-bank episodes per seed. Bars show three-seed means; errors show sample SD.')
# Individual seed appendix retains the data as bars, not overlaid markers.
fig,axes=plt.subplots(2,2,figsize=(15,6),constrained_layout=True)
for i,(b,field) in enumerate([(b,f) for b in ('regular','ood') for f in ('official','object')]):
 ss=[(f'Seed {sd}',c,[[one(m,b,field)[j]] for m in methods]) for j,(sd,c) in enumerate(zip((42,123,456),(gray,blue,orange)))];bars(axes.flat[i],methods,ss,'Success (%)',chr(97+i),scale=100,ylim=(0,110),rotate=35,legend=i==0);axes.flat[i].set_title(f'{b.title()} · {field}')
save('app07_individual_seeds',fig,'Individual training-seed results for the seven primary methods and four success metrics. Each bar is one seed evaluated on 100 episodes; seed data are not treated as independent episodes.')
# Interaction and compute: success and resources in separate panels.
fig,axes=plt.subplots(2,2,figsize=(10.5,6),constrained_layout=True)
bars(axes[0,0],methods,[('Success',blue,metric_series('regular','official'))],'Regular success (%)','a',scale=100,ylim=(0,105),rotate=35,legend=False)
for i,(field,title) in enumerate([('interactions','Learner actions'),('expert_queries','Expert queries'),('labeled_actions','Expert-labeled actions')],start=1):
 arrays=[train[train.method==codes[m]].sort_values('seed')[field].dropna().to_numpy(float) for m in methods];bars(axes.flat[i],methods,[(title,orange,arrays)],title,chr(97+i),rotate=35,precision=0,legend=False)
save('app02_interaction_efficiency',fig,'Regular success and recorded online data budgets. Three-seed means and sample SD where budgets vary. Deterministic DAgger and LeWAM use different action-label sequence lengths; LeWAM DAgger uses 25% fewer learner actions and expert queries than deterministic DAgger.')
fig,axes=plt.subplots(1,2,figsize=(10.5,3.3),constrained_layout=True);bars(axes[0],methods,[('Success',blue,metric_series('regular','official'))],'Regular success (%)','a',scale=100,ylim=(0,105),rotate=35,legend=False)
arrays=[train[train.method==codes[m]].task_gpu_hours.dropna().to_numpy(float) if m!='Abrupt + Adapt.' else [] for m in methods];bars(axes[1],methods,[('GPU hours',orange,arrays)],'Reported task GPU-hours','b',precision=2,rotate=35,legend=False)
axes[1].text(.02,.98,'Abrupt + Adapt.: incompatible scope\nDAgger: 2 of 3 seeds',transform=axes[1].transAxes,va='top',fontsize=6)
save('app03_compute_efficiency',fig,'Regular success and reported task GPU-hours are shown separately. Timing scopes are not harmonized; the historical DAgger seed-42 time is missing, and the two-GPU abrupt-adaptation student-optimization time is not combined with end-to-end task time. Do not interpret this as a controlled efficiency ranking.')
# Extended training checkpoints are distinct measured values; no lineage is fabricated.
fig,axes=plt.subplots(1,2,figsize=(11.5,3.5),constrained_layout=True)
for i,b in enumerate(('regular','ood')):
 a=extended[extended.bank==b];cats=[f"{r['method'].replace('deterministic policy','').replace(' Best-of-K','')}\n{r['downstream_k']:g}k" for _,r in a.iterrows()];bars(axes[i],cats,[('Success',blue,[[v] for v in a.success])],'Official success (%)',chr(97+i),ylim=(0,105),rotate=36,legend=False);axes[i].set_title(b.title())
save('app04_extended_training',fig,'Single-seed checkpoint measurements on regular and randomized OOD banks. Labels include downstream updates; LeWAM positions include 5k teacher updates. No results from different model lineages are connected.')
# Same-bank teacher/student subset.
t=json.loads((D/'teacher_qualification.json').read_text());fig,ax=plt.subplots(figsize=(5,3),constrained_layout=True);bars(ax,['Visual multimodal teacher','Blind offline student'],[('Official',blue,[[t['lewam-teacher']['success']],[t['lewam-best_of_k-e5']['success']]])],'Official success (%)','a',scale=100,ylim=(0,105),rotate=0,legend=False);save('app05_teacher_qualification',fig,'Privileged multimodal teacher and blind offline student on the same generated expert-route bank, seed 42, Best-of-K, 100 episodes. Original-native and instrumented qualification used a different RNG/batching protocol and are not pooled here.')
# Learning curves: the only connected lines are actual training or action-budget progressions.
def curves(name,cols,titles,caption):
 fig,axes=plt.subplots(2,2,figsize=(7.2,5.5),constrained_layout=True)
 for i,(ax,col,title) in enumerate(zip(axes.flat,cols,titles)):
  for label,color in zip(methods[3:],linecols):
   part=metrics[metrics.method==label].pivot_table(index='downstream_step',columns='seed',values=col,aggfunc='last').dropna();
   if not len(part):continue
   part=part[[42,123,456]];avg=part.mean(axis=1);sd=part.std(axis=1,ddof=1);x=avg.index.to_numpy();ax.plot(x,avg.to_numpy(),color=color,lw=1.1,label=label);ax.fill_between(x,(avg-sd).to_numpy(),(avg+sd).to_numpy(),color=color,alpha=.12,lw=0)
  axstyle(ax,chr(97+i),title,zero=False);ax.set_xlabel('Downstream updates')
  if i==0:ax.axvline(2000,color='#aaa',lw=.5,ls=':');ax.axvline(5000,color='#aaa',lw=.5,ls=':')
 axes[0,0].legend(frameon=False,fontsize=6);save(name,fig,caption)
curves('fig06_representation_learning',['offline_validation_dynamics','offline_validation_alignment','effective_rank','offline_validation_flow'],['Blind validation dynamics','Blind validation alignment','Effective rank','Blind validation flow'],'Fixed blind-validation measurements and latent rank from saved checkpoints for three seeds. Solid curves are seed means and shading is sample SD at common logged updates, without interpolation. Gray boundaries mark the two possible student starting offsets. Training-stage vision masks differ across methods.')
curves('fig06b_training_diagnostics',['offline_training_sigreg','latent_variance','offline_training_dynamics','offline_training_alignment'],['Offline training SIGReg','Latent variance','Offline training dynamics','Offline training alignment'],'Training and representation diagnostics: means and sample SD across three seeds at common logged updates. Training-stage masking differs; these are not blind-validation comparisons.')
curves('fig06c_flow_diagnostics',['offline_training_flow','offline_validation_sigreg','learner_validation_dynamics','learner_validation_flow'],['Offline training flow','Blind validation SIGReg','Learner validation dynamics','Learner validation flow'],'Additional logged diagnostics. Offline and learner validation are distinct datasets with blind current-state inputs. Curves and shading show three-seed means and sample SD at common recorded updates.')
# Flow baselines and action-budget curves preserve genuine continuous progression.
fig,ax=plt.subplots(figsize=(6,3.2),constrained_layout=True)
for (name,g),color in zip(flow.groupby('method',sort=False),[gray,blue,orange,teal,purple]):g=g.sort_values('updates');ax.plot(g.updates,g.success,lw=1.3,color=color,label=name)
axstyle(ax,'a','Official success (%)');ax.set_ylim(0,100);ax.set_xlabel('Downstream optimizer updates');ax.legend(frameon=False,fontsize=6);save('app06_flow_baselines',fig,'Earlier single-seed deterministic and flow-matching baselines on the generated expert-route bank. Curves connect saved checkpoints within model lineages. Training and interaction budgets differ; LeWAM uses Best-of-K and its total includes teacher adaptation.')
fig,axes=plt.subplots(1,2,figsize=(7.3,3),constrained_layout=True);part=legacy[(legacy.figure_id==10)&(legacy['kind']=='lines')&(legacy.series.str.contains('Fast-LeWM|Standard BC',case=False,na=False))]
for i,panel in enumerate(('Official success (%)','Object-only success (%)')):
 for (name,g),color in zip(part[part.panel==panel].groupby('series',sort=False),[gray,blue,orange,teal]):g=g.sort_values('x');axes[i].plot(g.x,g.y,color=color,lw=1.2,label=name)
 axes[i].axvline(50,color='#aaa',ls=':',lw=.6);axstyle(axes[i],chr(97+i),'Success (%)');axes[i].set_ylim(0,100);axes[i].set_xlabel('Executed actions');axes[i].set_title('Official' if i==0 else 'Object-only')
axes[0].legend(frameon=False,fontsize=6);save('app08_fastlewm_action_budget',fig,'Earlier single-seed randomized OOD diagnostic: cumulative success during 100 actions, with the original 50-action budget marked. This is separate from current three-seed results.')
# Teacher modality categories: bars with observed, single-seed values.
part=legacy[(legacy.figure_id==12)&(legacy['kind']=='bars')];fig,axes=plt.subplots(1,2,figsize=(10,3.4),constrained_layout=True)
for i,panel in enumerate(('Official success (%)','Top candidate changed (%)')):
 z=part[part.panel==panel];cats=list(dict.fromkeys(z.category));groups=list(dict.fromkeys(z.series));ss=[]
 for j,g in enumerate(groups):
  v=z[z.series==g].set_index('category');ss.append((g,[blue,orange,gray][j%3],[[float(v.loc[c,'y'])] if c in v.index else [] for c in cats]))
 bars(axes[i],cats,ss,'Percentage (%)',chr(97+i),ylim=(0,120),rotate=38,legend=len(ss)>1);axes[i].set_title('Official success' if i==0 else 'Candidate changed')
save('app08_fastlewm_teacher_modality',fig,'Earlier Fast-LeWM teacher sensory perturbations and offline candidate-change diagnostics. Closed-loop measurements use 10 episodes per condition; candidate-change rates use saved windows. These are distinct protocols and one training seed.')
# Actual recorded trajectories; geometry and selection were previously validated.
q=json.loads((D/'qualitative_trajectories.json').read_text());fig,axes=plt.subplots(1,4,figsize=(9,2.7),constrained_layout=True)
for i,(ax,rec) in enumerate(zip(axes,q)):
 states=[rec['initial_state']]+[x['state'] for x in rec['trace']];goal=rec['goal_state'];xy=np.array([v[:2] for v in states])
 def tee(state,face,alpha,edge):
  angle=state[4];rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]]);center=np.array(state[2:4]);rects=[np.array([[-60,30],[60,30],[60,0],[-60,0]]),np.array([[-15,30],[-15,120],[15,120],[15,30]])]
  for rect in rects:ax.add_patch(Polygon(rect@rot.T+center,closed=True,facecolor=face,edgecolor=edge,alpha=alpha,lw=.65))
 tee(goal,'none',1,orange);tee(states[0],blue,.18,blue);tee(states[len(states)//2],blue,.30,blue);tee(states[-1],blue,.62,blue);ax.plot(xy[:,0],xy[:,1],lw=.9,color='#333');ax.scatter(*xy[0],s=14,color='#333');ax.scatter(*goal[:2],s=25,color=orange,marker='x');contact=np.array([v['state'][:2] for v in rec['trace'] if v.get('contact')]);
 if len(contact):ax.scatter(contact[:,0],contact[:,1],s=3,color='#b34335')
 ax.set(xlim=(0,512),ylim=(512,0),xticks=[0,256,512],yticks=[0,256,512]);ax.set_aspect('equal');ax.set_title(f"{rec['bank']} · seed {rec['seed']} · ep {rec['episode']}\n{'success' if rec['success'] else rec['failure_mode']}",fontsize=7);ax.text(-.1,1.05,f'({chr(97+i)})',transform=ax.transAxes,fontweight='bold')
fig.legend(handles=[Patch(facecolor=blue,alpha=.3,label='Initial / intermediate block'),Patch(facecolor=blue,alpha=.6,label='Final block'),Patch(facecolor='none',edgecolor=orange,label='Block goal'),Line2D([],[],color='#333',label='Pusher path'),Line2D([],[],color=orange,marker='x',ls='',label='Pusher goal'),Line2D([],[],color='#b34335',marker='.',ls='',label='Contact')],loc='outside upper center',ncol=3,frameon=False,fontsize=6)
save('fig05b_qualitative_trajectories',fig,'Recorded Best-of-K trajectories from Prog. − Adapt., seed 123. The lowest episode ID satisfying each outcome predicate was selected on the indicated regular or OOD bank. Block poses are shown at the start, midpoint and end; outlines show goals, lines pusher paths, and red points contact events. One seed; these are not representative estimates.')
# Preserve source files, manifest sources and previously documented limitations.
assert set(files)=={k for k in manifest if not k.startswith('_')},(set(manifest)-set(files),set(files)-set(manifest))
assert bar_count==label_count,(bar_count,label_count)
for name in files:manifest[name]['visual_style']='Solid labeled bars with sample-SD error bars, or marker-free progression lines; numerical source data unchanged.'
manifest['_run']['visual_revision']='Minimalist solid bars and numerical labels; no seed markers on aggregate charts. Source data and original evaluation protocols preserved.'
(P/'figure_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
(P/'captions/figure_captions.md').write_text('\n\n'.join('**'+n+'.** '+texts[n] for n in files)+'\n')
(P/'captions/figure_captions.tex').write_text('\n\n'.join('% '+n+'\n\\caption{'+texts[n].replace('%',r'\%').replace('−','-').replace('±',r'$\pm$')+'}' for n in files)+'\n')
(P/'captions/figure_interpretations.md').write_text('''# Interpretation notes\n\nRegular-bank performance is higher for the reported LeWAM DAgger strategies than deterministic imitation; this does not isolate privileged distillation. OOD success remains substantially lower. The fixed-budget masking strategies differ in blind training duration and initialization, so their comparisons do not isolate one cause. DAgger improves regular means for the reported comparisons, while OOD changes are smaller and mixed. Best-of-K is not uniformly better than direct, and gradient inference has a material latency cost and OOD exceptions. Conditional-contact results use per-seed denominators. Latent statistics are not downstream task success. Earlier Fast-LeWM and contact diagnostics use separate, partly overlapping banks and one seed.\n''')
with PdfPages(P/'preview/main_figures.pdf') as pp:
 for name in sorted(files):
  if manifest[name]['group']!='main':continue
  im=plt.imread(P/'figures/main/png'/f'{name}.png');fig,ax=plt.subplots(figsize=(11,7));ax.imshow(im);ax.axis('off');ax.set_title(name,fontsize=10);pp.savefig(fig,bbox_inches='tight');plt.close(fig)
for group in ('main','appendix'):
 names=[x for x in sorted(files) if manifest[x]['group']==group];cols=2 if group=='main' else 3;rows=int(np.ceil(len(names)/cols));fig,axes=plt.subplots(rows,cols,figsize=(cols*6,rows*3),squeeze=False)
 for ax,name in zip(axes.flat,names):ax.imshow(plt.imread(P/'figures'/group/'png'/f'{name}.png'));ax.set_title(name,fontsize=7);ax.axis('off')
 for ax in axes.flat[len(names):]:ax.axis('off')
 fig.tight_layout();fig.savefig(P/'preview'/f'{group}_contact_sheet.png',dpi=110);plt.close(fig)
(P/'source_data/style_quality_assurance.json').write_text(json.dumps({'figures_regenerated':len(files),'bars_rendered':bar_count,'bar_labels_rendered':label_count,'bar_label_count_matches':bar_count==label_count,'no_hatching':True,'data_sources_modified':False},indent=2)+'\n')
print(f'Regenerated {len(files)} figures; {bar_count} bars and {label_count} labels.')
