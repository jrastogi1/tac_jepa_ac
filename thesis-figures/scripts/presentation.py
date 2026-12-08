"""Build presentation figures and a reproducible, source-attributed results table."""
import csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parent / 'WorldModels/JEPA-Tactile/runs/tactile-pusht'
def read(p): return json.loads((ROOT/p).read_text())
def success(path):
    files=sorted((ROOT/path).glob('episode-*.json'))
    assert len(files)==100, (path,len(files))
    return 100*sum(bool(json.loads(f.read_text())['success']) for f in files)/len(files)
new=read('lewam-curriculum-dagger-12k/statistics.json')
last=read('lewam-curriculum-dagger-27k/statistics.json')
alt=read('lewam-curriculum-dagger-integration2k-15k/statistics.json')
bc=read('pusht-bc-17k/statistics.json')['metrics']
flow=read('pusht-flow-imitation-baselines/statistics.json')['summaries']
d=read('pusht-heldout-diagnostics/statistics.json')['summary']
records=[]
def row(fig,series,category,value,source,n=100):
    records.append(dict(figure=fig,series=series,category=category,percent=None if value is None else float(value),n=n,source=source))
# Optimizer updates, not GPU-hours. LeWAM has 5k teacher + 12k student updates.
for name,v,src in [('BC 17k',bc['Standard BC 17k']['success'],'pusht-bc-17k/statistics.json'),('BC-Flow 17k',flow['bc-flow (17k)']['success'],'pusht-flow-imitation-baselines/statistics.json'),*[(f'LeWAM {m}',new['summaries']['expert'][f'Original {m}']['success'],'lewam-curriculum-dagger-12k/statistics.json') for m in ['Best-of-K']]]: row(1,'Official',name,100*v,src)
for name,v,src in [('DAgger policy 17k',success('pusht-extended-training-dagger/evaluations/deterministic-dagger/step-17000')/100,'pusht-extended-training-dagger/evaluations/deterministic-dagger/step-17000'),('DAgger-Flow 17k',flow['dagger-flow (17k)']['success'],'pusht-flow-imitation-baselines/statistics.json'),*[(f'LeWAM + DAgger {m}',new['summaries']['expert'][f'DAgger {m}']['success'],'lewam-curriculum-dagger-12k/statistics.json') for m in ['Best-of-K']]]: row(2,'Official',name,100*v,src)
row(2,'Official','LeWAM DAgger best-of-K init-2k 15k',100*alt['summaries']['expert']['DAgger Best-of-K']['success'],'lewam-curriculum-dagger-integration2k-15k/statistics.json')
for k,name in [('standard-bc-e10','Standard BC 12k'),('fastlewm-curriculum-12k-cem','Fast-LeWM CEM 12k'),('fastlewm-curriculum-12k-bc-e10','Fast-LeWM + BC 12k'),('fastlewm-curriculum-21k-bc-e10','Fast-LeWM + BC 21k'),('lewam-best_of_k-e5','LeWAM best-of-K 12k'),('fastlewm-teacher','Visual Fast-LeWM teacher'),('lewam-teacher','Visual LeWAM teacher best-of-K')]:
    condition='visual' if 'teacher' in k else 'original'; row(3,'Official',name,100*d[f'{condition}/{k}']['success'],'pusht-heldout-diagnostics/statistics.json')
for m in ['Best-of-K']:
    for n,suffix in [(12,'12k'),(17,'17k'),(27,'27k')]:
        v=new['summaries']['ood'][f'DAgger {m}']['success'] if n==12 else last['banks']['ood'][{'Direct':'direct','Best-of-K':'best_of_k','Gradient':'grad'}[m]][suffix]['success']
        row(3,'Official',f'LeWAM DAgger {m} {n}k',100*v, ('lewam-curriculum-dagger-12k/statistics.json' if n==12 else 'lewam-curriculum-dagger-27k/statistics.json'))
    row(3,'Official',f'LeWAM DAgger {m} init-2k 15k',100*alt['summaries']['ood'][f'DAgger {m}']['success'],'lewam-curriculum-dagger-integration2k-15k/statistics.json')
for step in (12,17,26): row(4,'DAgger deterministic policy',str(step),success(f'pusht-extended-training-dagger/evaluations/deterministic-dagger/step-{step}000'),f'pusht-extended-training-dagger/evaluations/deterministic-dagger/step-{step}000')
for m,key in [('Best-of-K','best_of_k')]:
    row(4,'LeWAM DAgger '+m,'12',100*new['summaries']['expert']['DAgger '+m]['success'],'lewam-curriculum-dagger-12k/statistics.json')
    for step in (17,27): row(4,'LeWAM DAgger '+m,str(step),100*last['banks']['expert'][key][f'{step}k']['success'],'lewam-curriculum-dagger-27k/statistics.json')
for series,vals in [('Progressive curriculum',[41,43]),('Abrupt removal',[28,37])]:
    for n,v in zip((12,21),vals): row(5,series,str(n)+'k',v,'frozen-jepa-policy/REPORT.md')
for k,name in [('standard-bc-e10','Standard BC'),('fastlewm-curriculum-12k-cem','Fast-LeWM CEM'),('fastlewm-curriculum-12k-bc-e10','Fast-LeWM + BC 12k'),('fastlewm-curriculum-21k-bc-e10','Fast-LeWM + BC 21k'),('lewam-best_of_k-e5','LeWAM best-of-K'),]:
    for condition,label in [('original','Standard start'),('contact','Contact initialized')]: row(6,label,name,100*d[f'{condition}/{k}']['success'],'pusht-heldout-diagnostics/statistics.json')
# Newer Best-of-K checkpoints have no matched contact-initialized run.
for label,value,src in [('LeWAM DAgger best-of-K 12k',new['summaries']['ood']['DAgger Best-of-K']['success'],'lewam-curriculum-dagger-12k/statistics.json'),('LeWAM DAgger best-of-K 27k',last['banks']['ood']['best_of_k']['27k']['success'],'lewam-curriculum-dagger-27k/statistics.json'),('LeWAM DAgger best-of-K init-2k 15k',alt['summaries']['ood']['DAgger Best-of-K']['success'],'lewam-curriculum-dagger-integration2k-15k/statistics.json')]:
    contact_file=OUT/'data/contact_ood_results.json'
    measured=json.loads(contact_file.read_text()).get(label) if contact_file.exists() else None
    row(6,'Standard start',label,measured['standard_percent'] if measured else 100*value,src)
    row(6,'Contact initialized',label,measured['contact_percent'] if measured else None,measured['contact_source'] if measured else 'Not evaluated',n=100 if measured else '')
contact_file=OUT/'data/contact_ood_results.json'
if contact_file.exists():
    measured=json.loads(contact_file.read_text()).get('Deterministic DAgger 26k')
    if measured:
        row(3,'Official','Deterministic DAgger 26k',measured['standard_percent'],measured['standard_source'])
        for condition,key,source_key in [('Standard start','standard_percent','standard_source'),('Contact initialized','contact_percent','contact_source')]:
            row(6,condition,'Deterministic DAgger 26k',measured[key],measured[source_key])
with (OUT/'data/presentation_data.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['figure','series','category','percent','n','source'],lineterminator='\n'); w.writeheader(); w.writerows(records)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','svg.fonttype':'none'})
def save(fig,name):
    for ext in ('png','pdf','svg'): fig.savefig(OUT/'main'/f'PRESENTATION_{name}.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)
def plot_single(fid,name,title,subtitle):
    rs=[r for r in records if r['figure']==fid]; rs = sorted(rs, key=lambda r:r['percent'], reverse=True); fig,ax=plt.subplots(figsize=(max(10,len(rs)*.65),6)); x=np.arange(len(rs)); y=[r['percent'] for r in rs]
    bars=ax.bar(x,y,color=['#2663a8' if 'DAgger' not in r['category'] else '#d77b20' for r in rs]); ax.bar_label(bars,fmt='%.0f%%',padding=3,fontsize=9); ax.set_xticks(x,[r['category'] for r in rs],rotation=42,ha='right'); ax.set_ylim(0,max(y)*1.25+3); ax.set_ylabel('Official success (%)'); ax.set_title(title,loc='left',pad=25); ax.text(0,1.01,subtitle,transform=ax.transAxes,fontsize=9); ax.grid(axis='y',alpha=.18); ax.set_axisbelow(True); save(fig,name)
plot_single(1,'01_bc_vs_lewam','BC vs LeWAM: held-out success','17k downstream updates; LeWAM = 5k teacher + 12k student; compute and inference costs differ')
plot_single(2,'02_dagger_policy_vs_lewam','DAgger: policy vs LeWAM','Others: 17k downstream updates; init-2k variant: 2k initialization + 15k student + 5k teacher')
plot_single(3,'03_ood_methods','Hard OOD: evaluated methods','Independent random start/goal bank; 100 episodes; labels give student updates; visual teachers marked')
fig,ax=plt.subplots(figsize=(11,6));
for idx,name in enumerate(dict.fromkeys(r['series'] for r in records if r['figure']==4)):
    a=[r for r in records if r['figure']==4 and r['series']==name]; x=[int(r['category']) for r in a]; y=[r['percent'] for r in a]; ax.plot(x,y,marker='o',label=name); 
    for xx,yy in zip(x,y): ax.annotate(f'{yy:.0f}%',(xx,yy),xytext=([(0,8),(0,8),(0,-16),(22,9)][idx]),textcoords='offset points',ha='center',fontsize=9)
ax.set(xlabel='Student / policy updates',ylabel='Official success (%)',ylim=(0,100)); ax.set_title('DAgger checkpoints: held-out performance',loc='left',pad=25); ax.text(0,1.01,'Held-out evaluations, not validation; LeWAM also has 5k teacher updates',transform=ax.transAxes,fontsize=9); ax.set_xticks([12,17,26,27],['12k','17k','26k','27k']); ax.grid(alpha=.2); ax.legend(); save(fig,'04_dagger_training_curve')
def grouped(fid,name,title,note):
    a=[r for r in records if r['figure']==fid]; cats=list(dict.fromkeys(r['category'] for r in a)); cats = sorted(cats, key=lambda c: next(r['percent'] for r in a if r['category']==c and r['series']=='Standard start'), reverse=True) if fid==6 else cats; series=list(dict.fromkeys(r['series'] for r in a)); x=np.arange(len(cats)); fig,ax=plt.subplots(figsize=(max(9,len(cats)*1.35),6)); width=.36
    for i,s in enumerate(series):
        values=[next(r['percent'] for r in a if r['category']==c and r['series']==s) for c in cats]
        y=[v if v is not None else np.nan for v in values]; bars=ax.bar(x+(i-.5)*width,y,width,label=s); ax.bar_label(bars,labels=[f'{v:.0f}%' if v is not None else '' for v in values],padding=3,fontsize=9)
        for j,v in enumerate(values):
            if v is None: ax.text(x[j]+(i-.5)*width,1,'N/A',rotation=90,ha='center',va='bottom',fontsize=8,color='#555')
    ax.set_xticks(x,cats,rotation=25 if len(cats)>2 else 0,ha='right' if len(cats)>2 else 'center'); ax.set_ylim(0,max(r['percent'] for r in a if r['percent'] is not None)*1.35+3); ax.set_ylabel('Official success (%)'); ax.set_title(title,loc='left',pad=25); ax.text(0,1.01,note,transform=ax.transAxes,fontsize=9); ax.legend(); ax.grid(axis='y',alpha=.18); ax.set_axisbelow(True); save(fig,name)
grouped(5,'05_progressive_vs_abrupt','Progressive masking vs abrupt removal','Frozen Fast-LeWM encoder + BC head; 100 held-out episodes; one training seed')
grouped(6,'06_initial_contact_ood','Initial contact on hard OOD performance','Sorted by standard-start success; contact changes position and history; 100 paired episodes')
