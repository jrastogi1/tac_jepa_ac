#!/usr/bin/env python3
"""Rebuild publication figures from saved PushT experiment records."""
from pathlib import Path
import csv,json,math,re,sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

P=Path(__file__).resolve().parents[1]
R=Path('/cmlscratch/shane10j/WorldModels/JEPA-Tactile/runs/tactile-pusht')
M=R/'final-multiseed-2026-12-09-N49EJH'; Z=R/'abrupt-int2k-adapt3k-student12k-2gpu-txyxFV'
for k in ('main','appendix'):
 for e in ('pdf','svg','png'): (P/'figures'/k/e).mkdir(parents=True,exist_ok=True)
for k in ('source_data','captions','tables','preview'): (P/k).mkdir(exist_ok=True)
for name,src in [('campaign_provenance.json',M/'provenance.json'),('abrupt_inputs.json',Z/'inputs.json')]+[(f'abrupt_seed_{seed}_resolved.json',Z/f'seed-{seed}'/'resolved.json') for seed in (42,123,456)]:
 (P/'source_data'/name).write_text(json.dumps(json.loads(src.read_text()),indent=2)+'\n')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':9,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
methods=['BC','DAgger','Offline LeWAM','Prog. + Adapt.','Abrupt + Adapt.','Prog. − Adapt.','Abrupt − Adapt.']
mapcode={'D':methods[0],'B':methods[1],'E':methods[2],'F':methods[3],'G':methods[4],'A':methods[5],'C':methods[6]}
colors=dict(zip(methods,['#777777','#303030','#6f9bbc','#1266a3','#c75a1b','#67a5d1','#e99855']))
seedmarkers={42:'o',123:'s',456:'^'}
refs=[M/'report/seed_results.csv',Z/'seed_results.csv'];data=pd.read_csv(refs[0]); newer=pd.read_csv(refs[1]);newer['method']='G';newer['bank']=newer.bank.replace({'expert':'regular'});df=pd.concat([data,newer],ignore_index=True);df['label']=df.method.map(mapcode);df['mode']=df['mode'].replace({'gradient':'grad'})
assert len(df[(df['mode'].isin(['deterministic','best_of_k']))])==42
assert set(df.seed.unique())=={42,123,456}
df.to_csv(P/'source_data/seed_results.csv',index=False)
training=pd.read_csv(M/'report/training.csv');training.to_csv(P/'source_data/training.csv',index=False)
manifest={}; figs=[];captions={};interps={}
def save(name,fig,group,caption,source,extra=None):
 fig.savefig(P/'figures'/group/'pdf'/f'{name}.pdf',bbox_inches='tight');fig.savefig(P/'figures'/group/'svg'/f'{name}.svg',bbox_inches='tight');fig.savefig(P/'figures'/group/'png'/f'{name}.png',bbox_inches='tight',dpi=350)
 figs.append((name,group)); captions[name]=caption;manifest[name]={'group':group,'sources':[str(x) for x in source],'aggregation':'Mean and sample SD across training seeds, ddof=1, unless caption states otherwise','seeds':[42,123,456] if 'three' in caption.lower() else [42],**(extra or {})};plt.close(fig)
def get(method,bank,field,mode=None):
 if mode is None: mode='deterministic' if method in methods[:2] else 'best_of_k'
 a=df[(df.label==method)&(df.bank==bank)&(df['mode']==mode)].sort_values('seed');assert list(a.seed)==[42,123,456],(method,bank,mode,list(a.seed));return a[field].to_numpy(dtype=float)*100

def setup(ax,letter,ylabel='Success (%)',ylim=None):
 ax.set_ylabel(ylabel);ax.text(-.11,1.04,f'({letter})',transform=ax.transAxes,fontweight='bold',fontsize=9);ax.grid(axis='y',color='#dddddd',lw=.45);ax.set_axisbelow(True)
 if ylim is not None:ax.set_ylim(*ylim)
def grouped(ax,bank,metrics=('official','object'),ylim=(0,100)):
 x=np.arange(len(methods));w=.35
 for j,met in enumerate(metrics):
  for i,m in enumerate(methods):
   v=get(m,bank,met);pos=x[i]+(j-.5)*w;ax.bar(pos,np.mean(v),w,color=colors[m],edgecolor='white',hatch='' if j==0 else '///',linewidth=.45);ax.errorbar(pos,np.mean(v),yerr=np.std(v,ddof=1),color='black',capsize=1.5,lw=.7)
   for v0,marker,dx in zip(v,[seedmarkers[s] for s in (42,123,456)],[-.07,0,.07]):ax.scatter(pos+dx,v0,s=9,c='white',edgecolor='black',marker=marker,lw=.4,zorder=4)
 ax.set_xticks(x,methods,rotation=35,ha='right');ax.set_ylim(*ylim)
def legend(ax):ax.legend(handles=[plt.Rectangle((0,0),1,1,facecolor='white',edgecolor='#555',label='Official'),plt.Rectangle((0,0),1,1,facecolor='white',edgecolor='#555',hatch='///',label='Object-only'),*[Line2D([],[],marker=seedmarkers[s],color='black',markerfacecolor='white',ls='',label=str(s),ms=4) for s in (42,123,456)]],frameon=False,ncol=5,loc='upper center',bbox_to_anchor=(.5,1.28))
# Reference values are used only for discrepancy checks; plots use raw seed records.
reference=[[39.0,7.8,62.3,1.5,4.3,2.3,10.7,1.2],[49.3,5.9,72.3,.6,7.3,1.2,12.3,1.2],[52.0,2.0,66.0,1.0,11.0,1.0,14.7,.6],[66.7,5.1,75.3,3.8,10.3,2.1,13.0,2.6],[68.3,5.5,77.0,3.0,17.3,2.5,18.7,3.1],[72.7,2.1,80.3,3.2,12.3,4.9,15.0,5.6],[75.7,.6,80.7,.6,15.7,2.1,18.0,0.0]]
checks=[]
for method,ref in zip(methods,reference):
 for j,(bank,metric) in enumerate((('regular','official'),('regular','object'),('ood','official'),('ood','object'))):
  v=get(method,bank,metric);checks.append(dict(method=method,bank=bank,metric=metric,recovered_mean=v.mean(),recovered_sd=v.std(ddof=1),reference_mean=ref[j*2],reference_sd=ref[j*2+1],mean_difference=v.mean()-ref[j*2],sd_difference=v.std(ddof=1)-ref[j*2+1]))
pd.DataFrame(checks).to_csv(P/'source_data/reference_checks.csv',index=False)
# Figure 1
fig,axes=plt.subplots(1,2,figsize=(7.2,3.2),constrained_layout=True)
for i,(ax,b) in enumerate(zip(axes,['regular','ood'])):grouped(ax,b);setup(ax,chr(97+i));ax.set_title('Regular held-out' if b=='regular' else 'Random OOD')
legend(axes[0]);save('fig01_main_performance',fig,'main','Seven methods on the regular expert-route and random OOD banks (100 episodes per bank). LeWAM uses Best-of-K; BC and DAgger are deterministic. Bars show three-seed means, error bars sample SD, and symbols individual seeds. The reused upstream model may overlap route families.',refs)
fig,ax=plt.subplots(figsize=(6.7,3.0),constrained_layout=True);grouped(ax,'ood',ylim=(0,25));setup(ax,'a');legend(ax);save('fig01b_ood_detail',fig,'appendix','Random OOD detail from Figure 1; vertical axis is restricted to 0–25%. Three training seeds; error bars show sample SD.',refs)
# Factorial means and seed markers
pairs=[(methods[3],methods[4],'With student adaptation'),(methods[5],methods[6],'Without student adaptation')]
def factorial(ax,bank,metric):
 for j,(a,b,label) in enumerate(pairs):
  va,vb=get(a,bank,metric),get(b,bank,metric);col=['#1266a3','#c75a1b'][j];ax.errorbar([0,1],[va.mean(),vb.mean()],yerr=[va.std(ddof=1),vb.std(ddof=1)],color=col,marker=['o','s'][j],lw=1.3,capsize=2,label=label)
  for seed,k in zip((42,123,456),range(3)):ax.plot([0,1],[va[k],vb[k]],color=col,alpha=.25,lw=.6,marker=seedmarkers[seed],markersize=3)
 ax.set_xticks([0,1],['Progressive','Abrupt']);ax.set_ylim(0,100)
fig,axes=plt.subplots(1,2,figsize=(6.8,2.8),constrained_layout=True)
for i,(ax,b) in enumerate(zip(axes,['regular','ood'])):factorial(ax,b,'official');setup(ax,chr(97+i));ax.set_title('Regular' if b=='regular' else 'Random OOD')
axes[0].legend(frameon=False,loc='upper left');cap='Fixed-budget DAgger training strategies on regular and OOD banks. Three training seeds; connected small markers indicate matched seeds, lines and error bars show means and sample SD. All use 17k downstream updates, 15k learner actions and 3k queries per seed; blind training durations differ, adaptation updates are reallocated, and all retain the adapted teacher. Abrupt + Adapt. used two-rank rather than four-rank DDP. Three seeds give limited precision.'
save('fig02_modality_adaptation_ablation',fig,'main',cap,refs)
fig,axes=plt.subplots(2,2,figsize=(6.8,5.1),constrained_layout=True)
for i,(ax,(b,m)) in enumerate(zip(axes.flat,[(b,m) for b in ('regular','ood') for m in ('official','object')])):factorial(ax,b,m);setup(ax,chr(97+i));ax.set_title(f'{b} · {m}')
axes[0,0].legend(frameon=False,loc='upper left');save('fig02a_four_metrics',fig,'appendix',cap,refs)
fig,axes=plt.subplots(1,2,figsize=(7,2.9),constrained_layout=True)
contrasts=[(methods[4],methods[3],'Abrupt − progressive\n+ adaptation'),(methods[6],methods[5],'Abrupt − progressive\n− adaptation'),(methods[5],methods[3],'− versus + adaptation\nprogressive'),(methods[6],methods[4],'− versus + adaptation\nabrupt')]
for i,(ax,bank) in enumerate(zip(axes,['regular','ood'])):
 for j,(a,b,label) in enumerate(contrasts):
  dif=get(a,bank,'official')-get(b,bank,'official');
  for k,seed in enumerate((42,123,456)):ax.scatter(j+[-.07,0,.07][k],dif[k],c='#333333',marker=seedmarkers[seed],s=14,zorder=4)
  ax.scatter(j,dif.mean(),s=35,marker='_',c='black',zorder=5)
 ax.axhline(0,color='black',lw=.7);ax.set_xticks(range(4),[v[2] for v in contrasts],rotation=25,ha='right');setup(ax,chr(97+i),'Paired difference (pp)');ax.set_title(bank)
save('fig02b_paired_training_differences',fig,'appendix',cap+' Differences are computed within matched seed IDs.',refs)
# Dagger paired plot
fig,axes=plt.subplots(1,2,figsize=(6.5,2.8),constrained_layout=True)
for i,(ax,bank) in enumerate(zip(axes,['regular','ood'])):
 for j,(a,b) in enumerate([(methods[0],methods[1]),(methods[2],methods[3])]):
  va,vb=get(a,bank,'official'),get(b,bank,'official');xx=np.array([j*2,j*2+1]);ax.plot(xx,[va.mean(),vb.mean()],'-o',color=colors[b],lw=1.5)
  for q,s in enumerate((42,123,456)):ax.plot(xx,[va[q],vb[q]],color=colors[b],alpha=.4,marker=seedmarkers[s],ms=3,lw=.6)
  if bank=='regular':ax.text(j*2+.5,max(va.mean(),vb.mean())+5,f'+{vb.mean()-va.mean():.1f} pp',ha='center',fontsize=7)
 ax.set_xticks(range(4),['BC','DAgger','Offline\nLeWAM','Prog. + Adapt.'],rotation=20,ha='right');setup(ax,chr(97+i),ylim=(0,100));ax.set_title(bank)
save('fig03_dagger_ablation',fig,'main','Within-architecture offline versus DAgger training on regular and OOD banks. Three seeds, linked by seed; large markers are means. LeWAM training strategies also differ in blind training duration and use a privileged teacher.',refs)
fig,axes=plt.subplots(2,2,figsize=(7,5),constrained_layout=True)
for i,(ax,(bank,metric)) in enumerate(zip(axes.flat,[(b,m) for b in ('regular','ood') for m in ('official','object')])):
 for j,(a,b) in enumerate([(methods[0],methods[1]),(methods[2],methods[3])]):
  va,vb=get(a,bank,metric),get(b,bank,metric);xx=[j*2,j*2+1]
  for q in range(3):ax.plot(xx,[va[q],vb[q]],'-o',lw=.5,ms=2.5,color=colors[b],alpha=.4)
  ax.plot(xx,[va.mean(),vb.mean()],'-o',lw=1.3,color=colors[b],ms=4)
 ax.set_xticks(range(4),['BC','DAgger','Offline','LeWAM DAgger'],rotation=20,ha='right');setup(ax,chr(97+i),ylim=(0,100));ax.set_title(f'{bank} · {metric}')
save('fig03b_dagger_four_metrics',fig,'appendix','Offline and interactive comparisons; lines connect the same three training seeds. All metrics use the recorded 100-episode regular or OOD banks.',refs)
# Inference plots
modes=['direct','best_of_k','grad']; mn=['Direct','Best-of-K','Gradient'];lw=['o','s','^'];fig,axes=plt.subplots(1,3,figsize=(10,3),constrained_layout=True)
for j,bank in enumerate(('regular','ood')):
 ax=axes[j];x=np.arange(5);w=.25
 for k,mode in enumerate(modes):
  for i,m in enumerate(methods[2:]):
   v=get(m,bank,'official',mode);p=x[i]+(k-1)*w;ax.bar(p,v.mean(),w,color=colors[m],hatch=['','///','...'][k],edgecolor='white',linewidth=.3);ax.errorbar(p,v.mean(),yerr=v.std(ddof=1),fmt='none',ecolor='black',capsize=1,lw=.6)
   for vi,seed in zip(v,(42,123,456)):ax.scatter(p,vi,s=7,c='white',edgecolor='black',marker=seedmarkers[seed],lw=.35,zorder=4)
 ax.set_xticks(x,methods[2:],rotation=32,ha='right');setup(ax,chr(97+j),ylim=(0,100));ax.set_title(bank)
axes[0].legend(handles=[plt.Rectangle((0,0),1,1,fc='white',ec='#444',hatch=h,label=n) for h,n in zip(['','///','...'],mn)],frameon=False,fontsize=6)
ax=axes[2]
for m in methods:
 for mode in (['deterministic'] if m in methods[:2] else modes):
  sub=df[(df.label==m)&(df.bank=='regular')&(df['mode']==mode)].sort_values('seed');x=sub.inference_latency_ms.to_numpy();y=sub.official.to_numpy()*100
  ax.scatter(x.mean(),y.mean(),color=colors[m],marker={'deterministic':'D','direct':'o','best_of_k':'s','grad':'^'}[mode],s=25);ax.scatter(x,y,color=colors[m],marker='.',s=8,alpha=.45)
ax.set_xscale('log');ax.set_xlabel('Measured latency (ms / decision)');setup(ax,'c',ylim=(0,100));ax.set_title('Regular bank');ax.legend(handles=[Line2D([],[],marker=k,color='black',ls='',label=v,ms=4) for k,v in [('D','Deterministic'),('o','Direct'),('s','Best-of-K'),('^','Gradient')]]+[Line2D([],[],marker='o',color=colors[m],ls='',label=m,ms=4) for m in methods],frameon=False,fontsize=5,loc='upper center',bbox_to_anchor=(.5,-.22),ncol=2)
save('fig04_inference_ablation',fig,'main','Direct, Best-of-K and gradient inference across five LeWAM configurations, compared on regular and OOD banks; three training seeds, error bars sample SD. The latency panel shows seed means and seed measurements, with a logarithmic time axis; decision horizons and timing scopes differ, so latency is not a controlled hardware comparison.',refs)
fig,ax=plt.subplots(figsize=(4,3),constrained_layout=True)
for m in (methods[1],methods[6]):
 for mode in (['deterministic'] if m==methods[1] else modes):
  sub=df[(df.label==m)&(df.bank=='regular')&(df['mode']==mode)];ax.scatter(sub.inference_latency_ms.mean(),sub.official.mean()*100,color=colors[m],marker={'deterministic':'D','direct':'o','best_of_k':'s','grad':'^'}[mode],s=40,label=m+' · '+mode)
ax.set_xscale('log');ax.set_xlabel('Latency (ms / decision)');setup(ax,'a',ylim=(0,100));ax.legend(frameon=False,fontsize=6);save('fig04b_inference_tradeoff',fig,'appendix','Regular-bank latency versus success for deterministic DAgger and Abrupt − Adapt. at three inference modes. Points are three-seed means; timing scope and action horizons differ.',refs)
# Failure statistics: per-episode files for conditional contact.
conditional=[]
for m in methods:
 code=next(k for k,v in mapcode.items() if v==m)
 for seed in (42,123,456):
  for bank in ('regular','ood'):
   mode='deterministic' if code in ('D','B') else 'best_of_k-e5'
   folder=(Z/f'seed-{seed}'/'evaluations'/('expert' if bank=='regular' else bank)/mode) if code=='G' else M/f'seed-{seed}'/code/'evaluations'/bank/mode
   files=sorted(folder.glob('episode-*.json'));assert len(files)==100,(str(folder),len(files))
   rr=[json.loads(p.read_text()) for p in files];contact=[x for x in rr if x.get('time_to_first_contact') is not None];assert contact
   conditional.append(dict(method=m,seed=seed,bank=bank,n_contact=len(contact),p_contact=len(contact)/100,p_success_contact=np.mean([x['success'] for x in contact]),p_object_contact=np.mean([x['object_only_success'] for x in contact]),source=str(folder)))
cd=pd.DataFrame(conditional);cd.to_csv(P/'source_data/conditional_contact.csv',index=False)
fig,axes=plt.subplots(1,3,figsize=(10,3.2),constrained_layout=True);x=np.arange(7);w=.37
for j,b in enumerate(('regular','ood')):
 for i,m in enumerate(methods):
  sub=df[(df.label==m)&(df.bank==b)&(df['mode']==('deterministic' if i<2 else 'best_of_k'))];v=sub.no_contact_fraction.to_numpy()*100;p=x[i]+(j-.5)*w;axes[0].bar(p,v.mean(),w,color=colors[m],hatch='' if j==0 else '///',edgecolor='white');axes[0].errorbar(p,v.mean(),yerr=v.std(ddof=1),fmt='none',ecolor='black',capsize=1,lw=.6)
  v=sub.block_goal_progress.to_numpy();axes[1].bar(p,v.mean(),w,color=colors[m],hatch='' if j==0 else '///',edgecolor='white');axes[1].errorbar(p,v.mean(),yerr=v.std(ddof=1),fmt='none',ecolor='black',capsize=1,lw=.6)
  v=cd[(cd.method==m)&(cd.bank==b)].p_success_contact.to_numpy()*100;axes[2].bar(p,v.mean(),w,color=colors[m],hatch='' if j==0 else '///',edgecolor='white');axes[2].errorbar(p,v.mean(),yerr=v.std(ddof=1),fmt='none',ecolor='black',capsize=1,lw=.6)
for i,ax in enumerate(axes):ax.set_xticks(x,methods,rotation=40,ha='right');setup(ax,chr(97+i),['Never contacted (%)','Block progress (sim units)','Success | contact (%)'][i]);ax.axhline(0,color='black',lw=.5)
axes[0].legend(handles=[plt.Rectangle((0,0),1,1,fc='white',ec='#444',label='Regular'),plt.Rectangle((0,0),1,1,fc='white',ec='#444',hatch='///',label='OOD')],frameon=False)
save('fig05_failure_analysis',fig,'main','Per-seed no-contact frequency, signed block progress, and success conditional on contact. Regular and random OOD banks are shown separately. Three training seeds; error bars are sample SD. Conditional success is calculated from episodes within each seed before aggregation.',[*refs,M,Z],{'conditional_counts':'source_data/conditional_contact.csv'})
# All contact-conditioned probabilities, with denominators computed within seed.
fig,axes=plt.subplots(1,3,figsize=(10,3),constrained_layout=True);xx=np.arange(7);w=.36
for i,(ax,field,title) in enumerate(zip(axes,['p_contact','p_success_contact','p_object_contact'],['Contact probability (%)','Official success | contact (%)','Object success | contact (%)'])):
 for j,bank in enumerate(('regular','ood')):
  for k,m in enumerate(methods):
   v=cd[(cd.method==m)&(cd.bank==bank)][field].to_numpy()*100;pos=xx[k]+(j-.5)*w;ax.bar(pos,v.mean(),w,color=colors[m],edgecolor='white',hatch='' if j==0 else '///');ax.errorbar(pos,v.mean(),yerr=v.std(ddof=1),fmt='none',ecolor='black',capsize=1,lw=.6)
 ax.set_xticks(xx,methods,rotation=40,ha='right');setup(ax,chr(97+i),title,ylim=(0,110))
axes[0].legend(handles=[plt.Rectangle((0,0),1,1,fc='white',ec='#444',label='Regular'),plt.Rectangle((0,0),1,1,fc='white',ec='#444',hatch='///',label='OOD')],frameon=False)
save('fig05d_contact_conditional',fig,'appendix','Probability of contact and conditional official and object-only success, calculated per seed from the individual regular or random OOD episodes. Bars are three-seed means and errors sample SD; conditioning denominators are included in the source table.',[M,Z],{'data':'source_data/conditional_contact.csv'})
# Preliminary Fast-LeWM single seed.
fig,axes=plt.subplots(1,2,figsize=(7.2,3),constrained_layout=True)
labels=[['Blind scratch','Fixed mask','Abrupt mask','Progressive mask'],['Random + BC','Scratch + BC','Standard BC','Abrupt + BC','Progressive + BC','Extended progressive + BC','Progressive CEM','Extended CEM']];rawbase=R/'baseline-comparison/shared-evaluation/final'
def actual_success(folder):
 files=list(folder.glob('row-*.json'));assert len(files)==100,(str(folder),len(files));return 100*np.mean([json.loads(p.read_text())['success'] for p in files])
rollup=json.loads((R/'frozen-jepa-policy/comparison/rollup.json').read_text())['final'];cem=json.loads((R/'frozen-jepa-policy/comparison/cem-reference.json').read_text())
values=[[actual_success(rawbase/k) for k in ('scratch-self','fixed','abrupt','curriculum')],[100*rollup[k]['12000/10']['official'] for k in ('random','scratch','standard-bc','abrupt-12k','curriculum-12k','curriculum-21k')]+[100*cem[k]['official'] for k in ('Curriculum 12k + CEM','Curriculum 21k + CEM')]]
(P/'source_data/fastlewm_preliminary.json').write_text(json.dumps({'labels':labels,'percent':values,'sources':[str(rawbase),str(R/'frozen-jepa-policy/comparison/rollup.json'),str(R/'frozen-jepa-policy/comparison/cem-reference.json')]},indent=2)+'\n')
for i,(ax,ls,ys) in enumerate(zip(axes,labels,values)):
 ax.bar(range(len(ls)),ys,color=['#777','#a6a6a6','#dc853e','#337bb5'] if i==0 else ['#aaa','#999','#666','#dc853e','#337bb5','#1d5790','#91b9d7','#719cbd']);ax.set_xticks(range(len(ls)),ls,rotation=40,ha='right');setup(ax,chr(97+i),ylim=(0,100));ax.set_title('CEM masking' if i==0 else 'Frozen encoder + policy')
save('fig07_fastlewm_preliminary',fig,'main','Earlier Fast-LeWM studies on the original overlapping bank; one training seed. Scratch CEM uses a different goal interface. Frozen-encoder policy results are separate controllers; no training-seed uncertainty is available.',[rawbase,R/'frozen-jepa-policy/comparison/rollup.json',R/'frozen-jepa-policy/comparison/cem-reference.json'])
# Appendix unsolved and per-seed.
fig,ax=plt.subplots(figsize=(7.2,3.2),constrained_layout=True);grouped(ax,'regular',('unsolved_official','unsolved_object'));setup(ax,'a');legend(ax);save('app01_initially_unsolved',fig,'appendix','Success restricted to initially object-unsolved episodes in the regular bank (64 episodes per seed). Three training seeds; bars are means, errors sample SD.',refs)
fig,axes=plt.subplots(2,2,figsize=(7.5,5.5),constrained_layout=True)
for i,(ax,(bank,metric)) in enumerate(zip(axes.flat,[(b,m) for b in ('regular','ood') for m in ('official','object')])):
 for j,m in enumerate(methods):
  vals=get(m,bank,metric)
  for k,s in enumerate((42,123,456)):ax.scatter(j+[-.15,0,.15][k],vals[k],marker=seedmarkers[s],color=colors[m],s=20)
 ax.set_xticks(range(7),methods,rotation=35,ha='right');setup(ax,chr(97+i),ylim=(0,100));ax.set_title(f'{bank} · {metric}')
save('app07_individual_seeds',fig,'appendix','Individual training-seed results for all seven methods and four success measures. Each point summarizes 100 episodes for one seed.',refs)
# Earlier contact initialization with explicit single-seed source.
dg=json.loads((R/'pusht-heldout-diagnostics/statistics.json').read_text())['summary'];(P/'source_data/contact_initialization.json').write_text(json.dumps(dg,indent=2)+'\n');keys=[('BC','standard-bc-e10'),('Fast-LeWM CEM','fastlewm-curriculum-12k-cem'),('Offline direct','lewam-direct-e5'),('Offline Best-of-K','lewam-best_of_k-e5'),('Offline gradient','lewam-grad-e5')]
fig,ax=plt.subplots(figsize=(6.5,3.1),constrained_layout=True);x=np.arange(len(keys))
for i,(cond,hatch) in enumerate([('original',''),('contact','///')]):
 v=[100*dg[f'{cond}/{k}']['success'] for _,k in keys];ax.bar(x+(i-.5)*.36,v,.36,color='#548eb5',hatch=hatch,edgecolor='white',label=cond)
ax.set_xticks(x,[a for a,b in keys],rotation=25,ha='right');setup(ax,'a',ylim=(0,100));ax.legend(frameon=False)
save('fig05c_contact_initialization',fig,'appendix','Earlier seed-42 OOD diagnostic: standard versus contact initialization, 100 paired episodes. Contact initialization changes pusher placement and sensory history, so it is not a tactile-only intervention.',[R/'pusht-heldout-diagnostics/statistics.json'])
# Interaction budget scatter
fig,axes=plt.subplots(1,3,figsize=(9,2.8),constrained_layout=True)
for i,(ax,col) in enumerate(zip(axes,['interactions','expert_queries','labeled_actions'])):
 for j,m in enumerate(methods):
  code=next(k for k,v in mapcode.items() if v==m)
  if code=='G':
   vals=np.array([v[{'interactions':'interactions','expert_queries':'queries','labeled_actions':'expert_simulator_actions'}[col]] for v in json.loads((Z/'results.json').read_text())['collection']])
  else:
   vals=training[training.method==code][col].dropna().to_numpy()

  if len(vals):ax.scatter(vals.mean(),get(m,'regular','official').mean(),color=colors[m],label=m,s=25)
 ax.set_xlabel(col.replace('_',' '));setup(ax,chr(97+i),ylim=(0,100))
axes[-1].legend(frameon=False,fontsize=6,loc='lower right');save('app02_interaction_efficiency',fig,'appendix','Regular success versus logged online interactions, queries, and valid action labels. Three-seed means. G counts come from its collection manifests; other counts come from the campaign training ledger.',[M/'report/training.csv',Z/'results.json'])
# Representation curves use recorded, fully blind validation probes.
metric_records=[]
for code,label in [('F',methods[3]),('G',methods[4]),('A',methods[5]),('C',methods[6])]:
 for seed in (42,123,456):
  if code=='G': folder=Z/f'seed-{seed}'/'metrics'
  elif seed==42 and code=='F':folder=R/'lewam-curriculum-dagger-12k/metrics'
  elif seed==42 and code=='A':folder=R/'lewam-curriculum-dagger-integration2k-15k/metrics'
  else:folder=M/f'seed-{seed}'/code/'metrics'
  assert folder.exists(),str(folder)
  for file in sorted(folder.glob('*.json')):
   a=json.loads(file.read_text());a.update(method=label,seed=seed,student_step=a['step'],downstream_step=a['step']+(5000 if code in ('F','G') else 2000),source=str(file));metric_records.append(a)
md=pd.DataFrame(metric_records);md.to_csv(P/'source_data/representation_metrics.csv',index=False)
# Only average an update when all three seeds have an actual saved observation.
def curves(fig_name,cols,titles,group,caption):
 fig,axes=plt.subplots(2,2,figsize=(7.2,5.2),constrained_layout=True)
 for ix,(ax,col,title) in enumerate(zip(axes.flat,cols,titles)):
  for label in methods[3:]:
   d=md[md.method==label];p=d.pivot_table(index='downstream_step',columns='seed',values=col,aggfunc='last').dropna();
   if len(p)==0:continue
   vals=p[[42,123,456]]; mu=vals.mean(axis=1);sd=vals.std(axis=1,ddof=1);xx=mu.index.to_numpy();ax.plot(xx,mu.to_numpy(),color=colors[label],lw=1,label=label);ax.fill_between(xx,(mu-sd).to_numpy(),(mu+sd).to_numpy(),color=colors[label],alpha=.12,lw=0)
  setup(ax,chr(97+ix),title);ax.set_xlabel('Downstream updates');ax.axvline(2000,color='#b0b0b0',lw=.55,ls=':');ax.axvline(5000,color='#888',lw=.55,ls=':')
  if ix==0:
   for label in (methods[3],methods[5]):
    subset=md[md.method==label].groupby(['seed','stage']).downstream_step.min().reset_index()
    for stage,g in subset.groupby('stage'):
     if stage>0:ax.axvline(g.downstream_step.median(),color=colors[label],lw=.7 if stage==5 else .4,ls='--' if stage==5 else ':',alpha=.65 if stage==5 else .3)
 axes[0,0].legend(frameon=False,fontsize=6);save(fig_name,fig,group,caption,[M,Z,R/'lewam-curriculum-dagger-12k/metrics',R/'lewam-curriculum-dagger-integration2k-15k/metrics'],{'data':'source_data/representation_metrics.csv','validation':'Fixed offline validation, full vision dropout; no interpolation; show update only when all three seeds logged it','offsets':'2k initialization for A,C; 2k integration + 3k adaptation for F,G','markers':'dotted lines at 2k and 5k indicate alternate student starting points'})
curves('fig06_representation_learning',['offline_validation_dynamics','offline_validation_alignment','effective_rank','offline_validation_flow'],['Blind validation dynamics','Blind validation alignment','Effective rank','Blind validation flow'],'main','Fixed blind-validation measurements and latent rank from logged training checkpoints, using three training seeds. Solid lines are seed means and shading sample SD at actually logged common updates; no interpolation. Gray dotted lines mark alternate student starts. Colored dotted lines mark progressive mask transitions and dashed colored lines mark fully blind stages. Abrupt stages remain blind. Losses are not task success and rank is not a direct quality score.')
curves('fig06b_training_diagnostics',['offline_training_sigreg','latent_variance','offline_training_dynamics','offline_training_alignment'],['Offline training SIGReg','Latent variance','Offline training dynamics','Offline training alignment'],'appendix','Logged training and representation diagnostics across three seeds, averaged only at matching recorded updates; shading is sample SD. Training-stage input masking differs across methods, so these curves are not blind-evaluation comparisons.')
curves('fig06c_flow_diagnostics',['offline_training_flow','offline_validation_sigreg','learner_validation_dynamics','learner_validation_flow'],['Offline training flow','Blind validation SIGReg','Learner validation dynamics','Learner validation flow'],'appendix','Additional logged diagnostics. Offline and learner validation are distinct datasets, evaluated with blind current-state inputs; the student training masks vary by stage. Three-seed means and sample SD at common measured updates.')
# Extended checkpoints are linked only within the same saved training lineage.
existing=P.parent/'data/presentation_data.csv'
if existing.exists():
 old=pd.read_csv(existing);a=old[old.figure==4];extended=[]
 for _,v in a.iterrows():
  label=v['series'];step=float(v['category'])+(5 if 'LeWAM' in label else 0)
  extended.append(dict(bank='regular',method=label,downstream_k=step,success=v['percent'],source=v['source']))
 bcstats=json.loads((R/'pusht-bc-17k/statistics.json').read_text())['metrics']
 for step in (12,17):extended.append(dict(bank='regular',method='Standard BC',downstream_k=step,success=100*bcstats[f'Standard BC {step}k']['success'],source='pusht-bc-17k/statistics.json'))
 folder=R/'pusht-extended-training-dagger/evaluations/standard-bc-26k'; ep=list(folder.glob('episode-*.json'));assert len(ep)==100
 extended.append(dict(bank='regular',method='Standard BC',downstream_k=26,success=100*np.mean([json.loads(p.read_text())['success'] for p in ep]),source=str(folder)))
 s12=json.loads((R/'lewam-curriculum-dagger-12k/statistics.json').read_text());s27=json.loads((R/'lewam-curriculum-dagger-27k/statistics.json').read_text())
 for step,val,src in [(12,s12['summaries']['ood']['DAgger Best-of-K']['success'],'lewam-curriculum-dagger-12k/statistics.json'),(17,s27['banks']['ood']['best_of_k']['17k']['success'],'lewam-curriculum-dagger-27k/statistics.json'),(27,s27['banks']['ood']['best_of_k']['27k']['success'],'lewam-curriculum-dagger-27k/statistics.json')]: extended.append(dict(bank='ood',method='LeWAM DAgger Best-of-K',downstream_k=step+5,success=100*val,source=src))
 d26=json.loads((P.parent/'data/contact_ood_results.json').read_text())['Deterministic DAgger 26k'];extended.append(dict(bank='ood',method='DAgger deterministic policy',downstream_k=26,success=d26['standard_percent'],source=d26['standard_source']))
 bc17=df[(df.label=='BC')&(df.seed==42)&(df.bank=='ood')&(df['mode']=='deterministic')].iloc[0];extended.append(dict(bank='ood',method='Standard BC',downstream_k=17,success=100*bc17.official,source=str(M/'report/seed_results.csv')))
 ext=pd.DataFrame(extended);ext.to_csv(P/'source_data/extended_training.csv',index=False)
 fig,axes=plt.subplots(1,2,figsize=(7,2.8),constrained_layout=True)
 for i,(ax,bank) in enumerate(zip(axes,['regular','ood'])):
  for name,part in ext[ext.bank==bank].groupby('method',sort=False):
   part=part.sort_values('downstream_k');ax.plot(part.downstream_k,part.success,marker='o',lw=1.2,label=name)
  ax.set_xlabel('Downstream updates (thousands)');setup(ax,chr(97+i),ylim=(0,100));ax.set_title('Regular' if bank=='regular' else 'Random OOD')
 axes[0].legend(frameon=False,fontsize=6);save('app04_extended_training',fig,'appendix','Single-seed extended checkpoints on regular and random OOD banks. Lines connect only checkpoints in the same saved model lineage; isolated points have no matched extensions. LeWAM positions include 5k teacher updates. These are not three-seed estimates.',[existing,R/'pusht-bc-17k/statistics.json',R/'pusht-extended-training-dagger/evaluations/standard-bc-26k',R/'lewam-curriculum-dagger-27k/statistics.json',P.parent/'data/contact_ood_results.json'],{'seeds':[42],'data':'source_data/extended_training.csv'})
# Cost: plot only reported task allocations, not student-optimization-only G.
fig,ax=plt.subplots(figsize=(6,3),constrained_layout=True)
for j,m in enumerate(methods):
 code=next(k for k,v in mapcode.items() if v==m)
 if code=='G':continue
 t=training[training.method==code].task_gpu_hours.dropna().to_numpy()
 if len(t):ax.scatter(t.mean(),get(m,'regular','official').mean(),color=colors[m],s=30,label=f'{m} (n={len(t)})')
ax.set_xlabel('Reported task GPU-hours');setup(ax,'a',ylim=(0,100));ax.legend(frameon=False,fontsize=6);save('app03_compute_efficiency',fig,'appendix','Reported task-level allocated GPU-hours versus regular success. Timing scopes are not fully harmonized; the historical DAgger seed-42 time is missing, and the separate two-GPU abrupt-adaptation student-optimization time is not combined with end-to-end task time. Do not treat as a controlled efficiency ranking.',[M/'report/training.csv',Z/'seed-42/training-complete.json'],{'limitation':'Heterogeneous task scopes; G student optimization only excluded'})
# Earlier flow baselines, including deterministic DAgger and the 26k comparison.
if existing.exists():
 old=pd.read_csv(P.parent/'data/figure_data.csv');old.to_csv(P/'source_data/legacy_figure_data.csv',index=False)
 sub=old[(old.figure_id==8)&(old.series.isin(['Standard BC','BC-Flow','DAgger-Flow','LeWAM Best-of-K']))&(old.panel=='Official success (%)')]
 fr=[dict(method=v['series'],updates=int(v['x']),success=v['y'],source=v['source']) for _,v in sub.iterrows()]
 sub26=old[(old.figure_id==17)&(old.panel=='Official success (%)')&(old.series.isin(['Standard BC 26k','BC-Flow 26k','DAgger-Flow 26k','LeWAM Best-of-K']))]
 for _,v in sub26.iterrows():fr.append(dict(method=v['series'].replace(' 26k',''),updates=26000,success=v['y'],source=v['source']))
 for _,v in pd.read_csv(existing).query("figure == 4 and series == 'DAgger deterministic policy'").iterrows():fr.append(dict(method='Deterministic DAgger',updates=int(v['category'])*1000,success=v['percent'],source=v['source']))
 flow_df=pd.DataFrame(fr);flow_df.to_csv(P/'source_data/flow_baselines.csv',index=False)
 fig,ax=plt.subplots(figsize=(5.7,3),constrained_layout=True)
 for name,g in flow_df.groupby('method',sort=False):
  g=g.sort_values('updates');ax.plot(g.updates,g.success,marker='o',label=name)
 ax.set_xlabel('Downstream optimizer updates');setup(ax,'a',ylim=(0,100));ax.legend(frameon=False,fontsize=6);save('app06_flow_baselines',fig,'appendix','Earlier single-seed deterministic and flow-matching policy baselines on the generated expert-route bank. Different training data and interaction budgets apply. LeWAM uses Best-of-K; its 26k total includes 5k teacher adaptation and 21k student updates. Seed uncertainty is unavailable.',[P.parent/'data/figure_data.csv',existing],{'seeds':[42],'plotted_data':'source_data/flow_baselines.csv'})
# Earlier single-seed Fast-LeWM diagnostics, retained under their original banks.
if existing.exists():
 diag=old[(old.figure_id==10)&(old['kind']=='lines')&(old.series.str.contains('Fast-LeWM|Standard BC',case=False,na=False))]
 if len(diag):
  fig,axes=plt.subplots(1,2,figsize=(7,2.8),constrained_layout=True)
  for i,(ax,panel) in enumerate(zip(axes,['Official success (%)','Object-only success (%)'])):
   for name,g in diag[diag.panel==panel].groupby('series',sort=False):
    g=g.sort_values('x');ax.plot(g.x,g.y,lw=1.2,label=name)
   ax.axvline(50,color='#999',ls=':',lw=.7);ax.set_xlabel('Executed actions');setup(ax,chr(97+i),ylim=(0,100));ax.set_title(panel)
  axes[0].legend(frameon=False,fontsize=5);save('app08_fastlewm_action_budget',fig,'appendix','Earlier single-seed random OOD diagnostic: cumulative success during 100 actions, with the original 50-action budget marked. Controller starts are paired; this is separate from current three-seed results.',[P.parent/'data/figure_data.csv'],{'seeds':[42],'plotted_data':'source_data/legacy_figure_data.csv'})
 diag=old[(old.figure_id==12)&(old['kind']=='bars')]
 if len(diag):
  fig,axes=plt.subplots(1,2,figsize=(7,2.8),constrained_layout=True)
  for i,(ax,panel) in enumerate(zip(axes,['Official success (%)','Top candidate changed (%)'])):
   part=diag[diag.panel==panel];cats=list(dict.fromkeys(part.category));series=list(dict.fromkeys(part.series));w=.75/max(1,len(series))
   for j,series_name in enumerate(series):
    z=part[part.series==series_name].set_index('category');ys=[z.loc[c,'y'] if c in z.index else np.nan for c in cats];ax.bar(np.arange(len(cats))+(j-(len(series)-1)/2)*w,ys,w,label=series_name)
   ax.set_xticks(range(len(cats)),cats,rotation=35,ha='right');setup(ax,chr(97+i),ylim=(0,110));ax.set_title(panel)
  axes[1].legend(frameon=False,fontsize=6);save('app08_fastlewm_teacher_modality',fig,'appendix','Earlier Fast-LeWM teacher sensory perturbations and offline candidate-change diagnostic. Closed-loop measurements use 10 episodes per condition; candidate-change rates use saved windows. One training seed; these are distinct protocols.',[P.parent/'data/figure_data.csv'],{'seeds':[42],'plotted_data':'source_data/legacy_figure_data.csv'})
# Actual recorded state trajectories, selected by first matching episode ID.
from matplotlib.patches import Polygon
bankfiles={'regular':R/'pusht-expert-heldout/bank.json','ood':R/'truly-heldout-eval/bank.json'}
selections=[('regular',lambda a:a['success'],'Successful regular'),('ood',lambda a:not a['success'] and a.get('time_to_first_contact') is None,'OOD no contact'),('ood',lambda a:not a['success'] and a.get('time_to_first_contact') is not None and a.get('failure_mode')=='incomplete-manipulation','Failure after contact'),('ood',lambda a:not a['success'] and a.get('failure_mode') in ('block-farther-away','position-without-orientation'),'Wrong movement / orientation')]
fig,axes=plt.subplots(1,4,figsize=(9,2.5),constrained_layout=True);qual=[]
for i,(ax,(bank,pred,title)) in enumerate(zip(axes,selections)):
 rows=json.loads(bankfiles[bank].read_text()); folder=M/'seed-123/A/evaluations'/bank/'best_of_k-e5'; candidates=[]
 for path in sorted(folder.glob('episode-*.json')):
  rec=json.loads(path.read_text())
  if pred(rec) and isinstance(rec['trace'][0],dict) and 'state' in rec['trace'][0]:candidates.append((path,rec))
 assert candidates,(bank,title)
 path,rec=candidates[0]; row=next(x for x in rows if x['episode']==rec['episode']);states=[row['state']]+[v['state'] for v in rec['trace']];goal=row['goal_state']; xy=np.array([v[:2] for v in states]);
 def tee(state,face,alpha,edge):
  angle=state[4];rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]]);center=np.array(state[2:4]);rects=[np.array([[-60,30],[60,30],[60,0],[-60,0]]),np.array([[-15,30],[-15,120],[15,120],[15,30]])]
  for rect in rects:ax.add_patch(Polygon(rect@rot.T+center,closed=True,facecolor=face,edgecolor=edge,alpha=alpha,lw=.65))
 tee(goal,'none',1,'#cc5511');tee(states[0],'#9abbd4',.22,'#4680a8');tee(states[len(states)//2],'#498aba',.25,'#4680a8');tee(states[-1],'#1462a0',.5,'#1462a0')
 ax.plot(xy[:,0],xy[:,1],lw=.9,color='#333333');ax.scatter(*xy[0],s=15,color='#333333',marker='o');ax.scatter(*np.array(goal[:2]),s=35,color='#cc5511',marker='x');contacts=np.array([s['state'][:2] for s in rec['trace'] if s.get('contact')]);
 if len(contacts):ax.scatter(contacts[:,0],contacts[:,1],s=3,color='#c93226')
 ax.set_xlim(0,512);ax.set_ylim(512,0);ax.set_aspect('equal');ax.set_xticks([0,256,512]);ax.set_yticks([0,256,512]);ax.set_title(f'{title}\n{bank}, seed 123, ep {rec["episode"]}',fontsize=7);ax.text(-.1,1.05,f'({chr(97+i)})',transform=ax.transAxes,fontweight='bold');qual.append({'bank':bank,'seed':123,'method':'Prog. − Adapt.','episode':rec['episode'],'success':rec['success'],'failure_mode':rec.get('failure_mode'),'source':str(path),'bank_source':str(bankfiles[bank]),'initial_state':row['state'],'goal_state':goal,'trace':rec['trace']})
fig.legend(handles=[plt.Rectangle((0,0),1,1,facecolor='#9abbd4',alpha=.3,label='Initial / intermediate block'),plt.Rectangle((0,0),1,1,facecolor='#1462a0',alpha=.5,label='Final block'),plt.Rectangle((0,0),1,1,facecolor='none',edgecolor='#cc5511',label='Block goal'),Line2D([],[],color='#333',label='Pusher path',marker='o',markersize=3),Line2D([],[],color='#cc5511',marker='x',ls='',label='Pusher goal'),Line2D([],[],color='#c93226',marker='.',ls='',label='Contact')],loc='outside upper center',ncol=3,frameon=False,fontsize=6)
(P/'source_data/qualitative_trajectories.json').write_text(json.dumps(qual,indent=2)+'\n')
save('fig05b_qualitative_trajectories',fig,'main','Recorded Best-of-K trajectories from Prog. − Adapt., seed 123. The lowest episode ID satisfying each stated outcome predicate was selected independently on the regular or OOD bank. Block outlines use actual saved positions and angles at start, midpoint and end; orange outlines are goals, dark lines are pusher paths, crosses are goal pusher positions, and red points denote contact. Shapes use the simulator T geometry. Single seed; not representative estimates.',[M,*bankfiles.values()],{'seeds':[123],'data':'source_data/qualitative_trajectories.json'})
# Teacher and student share a bank, protocol and seed in this subset.
teacher_data=json.loads((R/'pusht-expert-heldout/results.json').read_text())['summaries']['generated'];(P/'source_data/teacher_qualification.json').write_text(json.dumps(teacher_data,indent=2)+'\n')
fig,ax=plt.subplots(figsize=(4.2,2.8),constrained_layout=True); teacher_vals=[100*teacher_data[k]['success'] for k in ('lewam-teacher','lewam-best_of_k-e5')];ax.bar([0,1],teacher_vals,color=['#777777','#6f9bbc']);ax.set_xticks([0,1],['Visual multimodal\nteacher','Blind offline\nstudent']);setup(ax,'a',ylim=(0,100));save('app05_teacher_qualification',fig,'appendix','Privileged multimodal teacher versus blind offline student on the same 100-episode generated expert-route bank, seed 42, Best-of-K. Original-native and instrumented qualification used a different RNG/batching protocol and are not directly pooled with this comparison.',[R/'pusht-expert-heldout/results.json'],{'seeds':[42],'limitation':'Original-native qualification uses a different RNG/batching protocol'})
# Tables use unrounded seed values, and best means are bolded without significance claims.
def table(name,cols,rows):
 vals=np.array([[get(m,b,metric,mode).mean() for _,b,metric,mode in cols] for m in rows]);best=np.nanmax(vals,axis=0)
 lines=['\\begin{tabular}{l'+'r'*len(cols)+'}','\\toprule','Method & '+' & '.join(x[0] for x in cols)+r' \\','\\midrule']
 for i,m in enumerate(rows):
  cells=[]
  for j,(_,bank,metric,mode) in enumerate(cols):
   v=get(m,bank,metric,mode);z=f'{v.mean():.1f} $\\pm$ {v.std(ddof=1):.1f}';cells.append('\\textbf{'+z+'}' if abs(vals[i,j]-best[j])<1e-9 else z)
  lines.append(m.replace('−','$-$')+' & '+' & '.join(cells)+r' \\')
 lines+=['\\bottomrule','\\end{tabular}'];(P/'tables'/f'{name}.tex').write_text('\n'.join(lines)+'\n')
cols=[('Regular official','regular','official',None),('Regular object','regular','object',None),('OOD official','ood','official',None),('OOD object','ood','object',None)]
table('main_results',cols,methods);table('modality_adaptation',cols,methods[3:]);table('initially_unsolved',[('Official','regular','unsolved_official',None),('Object','regular','unsolved_object',None)],methods)
# Inference table is long-form to retain all modes and seeds.
inf=df[(df.label.isin(methods[2:]))&(df['mode'].isin(modes))].copy();inf.to_csv(P/'source_data/inference_seed_results.csv',index=False)
lines=['\\begin{tabular}{llrrrr}','\\toprule','Method & Mode & Reg. off. & Reg. obj. & OOD off. & OOD obj. '+r'\\','\\midrule']
for m in methods[2:]:
 for mode in modes:
  cells=[]
  for bank,metric in [('regular','official'),('regular','object'),('ood','official'),('ood','object')]:
   v=get(m,bank,metric,mode);cells.append(f'{v.mean():.1f} $\\pm$ {v.std(ddof=1):.1f}')
  lines.append(m.replace('−','$-$')+' & '+mode.replace('_','-')+' & '+' & '.join(cells)+r' \\')
lines+=['\\bottomrule','\\end{tabular}'];(P/'tables/inference_ablation.tex').write_text('\n'.join(lines)+'\n')
lat=df.groupby(['label','mode','bank'],as_index=False).inference_latency_ms.agg(['mean','std']).reset_index();lat.to_csv(P/'source_data/inference_latency.csv',index=False)
lines=['\\begin{tabular}{llrr}','\\toprule','Method & Mode & Regular ms/decision & OOD ms/decision '+r'\\','\\midrule']
for m in methods:
 for mode in (['deterministic'] if m in methods[:2] else modes):
  a=[]
  for b in ('regular','ood'):
   v=df[(df.label==m)&(df.bank==b)&(df['mode']==mode)].inference_latency_ms.to_numpy();a.append(f'{v.mean():.1f} $\\pm$ {v.std(ddof=1):.1f}')
  lines.append(m.replace('−','$-$')+' & '+mode.replace('_','-')+' & '+' & '.join(a)+r' \\')
lines+=['\\bottomrule','\\end{tabular}'];(P/'tables/inference_latency.tex').write_text('\n'.join(lines)+'\n')
lines=['\\begin{tabular}{lrrr}','\\toprule','Method & Updates & Learner actions & Expert queries '+r'\\','\\midrule']
for m in methods:
 c=next(k for k,v in mapcode.items() if v==m);t=training[training.method==c];actions=15000 if c=='G' else int(t.interactions.iloc[0]);queries=3000 if c=='G' else int(t.expert_queries.iloc[0]);lines.append(f"{m.replace('−','$-$')} & 17000 & {actions} & {queries} "+r'\\')
lines+=['\\bottomrule','\\end{tabular}'];(P/'tables/training_budget.tex').write_text('\n'.join(lines)+'\n')
# Standalone source tables for the main and initially-unsolved panels.
main=[]
for m in methods:
 for seed in (42,123,456):
  for bank in ('regular','ood'):
   mode='deterministic' if m in methods[:2] else 'best_of_k';q=df[(df.label==m)&(df.seed==seed)&(df.bank==bank)&(df['mode']==mode)];assert len(q)==1;main.append(q.iloc[0].to_dict())
pd.DataFrame(main).to_csv(P/'source_data/main_seed_values.csv',index=False)
# Include preview as a single PDF with one page per main figure.
from matplotlib.image import imread
with PdfPages(P/'preview/main_figures.pdf') as pp:
 for name,group in figs:
  if group!='main':continue
  picture=imread(P/'figures'/group/'png'/f'{name}.png');fig,ax=plt.subplots(figsize=(11,7));ax.imshow(picture);ax.axis('off');ax.set_title(name,fontsize=10);pp.savefig(fig,bbox_inches='tight');plt.close(fig)
(P/'captions/figure_captions.md').write_text('\n\n'.join('**'+name+'.** '+captions[name] for name,_ in figs)+'\n')
(P/'captions/figure_captions.tex').write_text('\n\n'.join('% '+name+'\n\\caption{'+captions[name].replace('%',r'\%').replace('−','-').replace('±',r'$\pm$')+'}' for name,_ in figs)+'\n')
(P/'captions/figure_interpretations.md').write_text('''# Interpretation notes\n\nRegular-bank performance is higher for the reported LeWAM DAgger strategies than deterministic imitation; this does not isolate privileged distillation. OOD success remains substantially lower. The four fixed-budget masking strategies differ in blind duration and initialization, so the comparisons do not isolate a single cause. DAgger improves the regular means for both comparisons, while its OOD changes are smaller and mixed. Best-of-K is not uniformly better than direct; gradient inference has a material latency cost and exceptions in OOD performance. Conditional-contact plots use per-seed denominators. Latent curves report measured representation statistics and should not be interpreted as downstream success. Earlier Fast-LeWM/contact diagnostics use a separate, partly overlapping bank and one training seed.\n''')
missing=['app05 shows only the matched teacher/student subset; original-native and instrumented qualification differ in RNG/batching and are not combined as identical protocols.', 'Additional Fast-LeWM rank, variance and replanning-frequency appendix plots remain in thesis-figures/supplementary and are not regenerated in this package.', 'No optional representation probes or new inference performed.', 'app03: scopes differ and deterministic DAgger timing is incomplete; G optimization-only timing excluded.', 'Single-column layouts were not separately exported; the provided vector figures can be rescaled but some multi-panel figures require double-column placement.']
(P/'README.md').write_text('''# Paper figures and tables\n\nRun from the workspace with:\n\n```bash\nMPLCONFIGDIR=/tmp/paper-mpl /cmlscratch/shane10j/data/tactile-pusht/.venv/bin/python thesis-figures/paper_figures/scripts/generate_all_figures.py\n```\n\nThis pipeline reads the original run artifacts at absolute workspace paths and writes only into this folder. Main figures, appendices, source data, captions, tables and a multi-page preview are separated by directory. See `figure_manifest.json` for the exact source and aggregation rules. Three-seed bands use sample SD (ddof=1). Figures use Best-of-K except the explicit inference ablation. Fixed fully-blind offline validation inputs were confirmed in the recorded training source; timing: latency reports are per-decision measured rollouts, but reused historical evaluations and current runs cannot be established as identical GPU hardware, batching, timing scope and synchronization. LeWAM synchronizes encoding but planner timing ends after CPU action transfer; deterministic policy timing uses its own planner scope. Decision horizons are 5 (LeWAM) versus 10 (deterministic), so divide decision latency by 5 or 10 for an approximate decision-time contribution per executed action, excluding other costs; `evaluation_episode_seconds` is a sum over 100 episodes and should be divided by 100 for mean episode wall time. Progressive training itself uses changing masks. The regular expert-route bank is distinct from the random OOD and early Fast-LeWM banks.\n\n## Missing or limited components\n\n'''+''.join('- '+x+'\n' for x in missing))
for name,entry in manifest.items():
 if name.startswith(('fig06','app04')): entry['plotted_data']='source_data/representation_metrics.csv' if name.startswith('fig06') else 'source_data/extended_training.csv'
 elif name=='fig05b_qualitative_trajectories': entry['plotted_data']='source_data/qualitative_trajectories.json'
 elif name.startswith('fig05c'): entry['plotted_data']='source_data/contact_initialization.json'
 elif name.startswith('fig07'): entry['plotted_data']='source_data/fastlewm_preliminary.json'
 elif name=='app05_teacher_qualification': entry['plotted_data']='source_data/teacher_qualification.json'
 elif name=='app06_flow_baselines': entry['plotted_data']='source_data/flow_baselines.csv'
 elif name.startswith('app08_'): entry['plotted_data']='source_data/legacy_figure_data.csv'
 elif name.startswith('fig05'): entry['plotted_data']=['source_data/conditional_contact.csv','source_data/main_seed_values.csv']
 elif name.startswith(('app02','app03')): entry['plotted_data']=['source_data/training.csv','source_data/main_seed_values.csv']
 else: entry['plotted_data']='source_data/seed_results.csv'
manifest['_run']={'source_roots':[str(M),str(Z)],'no_training':True,'new_evaluations':False,'missing':missing,'main_seeds':[42,123,456],'ddof':1,'source_data':'source_data/main_seed_values.csv','reference_comparison':'source_data/reference_checks.csv compares the unrounded recovered mean and sample SD with requested one-decimal reference values.'}
(P/'figure_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('Generated',len(figs),'figures; missing components:',len(missing))

# Build final tables and independently cross-check the single entry point.
import runpy
runpy.run_path(str(P/'scripts/build_tables.py'),run_name='__main__')
runpy.run_path(str(P/'scripts/verify_figures.py'),run_name='__main__')

# Apply the publication-style rendering to the recovered snapshots.
runpy.run_path(str(P/'scripts/simplify_figures.py'),run_name='__main__')

with (P/'README.md').open('a') as readme:
 readme.write("\n## Simplified figure rendering\n\nTo regenerate simplified figures from the packaged numerical snapshots without rerunning experiments:\n\n```bash\nMPLCONFIGDIR=/tmp/paper-mpl /cmlscratch/shane10j/data/tactile-pusht/.venv/bin/python thesis-figures/paper_figures/scripts/simplify_figures.py\n```\n\nThe full pipeline applies this rendering as its final step. Bars show measured means with sample standard deviation across seeds; training progressions remain curves.\n")
