"""Normalize saved Push-T results into the figure renderer's CSV schema."""
import csv
import json
from pathlib import Path
import re
from collections import defaultdict

from generate_figures import FIELDS, generate, FIGURES
import numpy as np

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parent / "WorldModels/JEPA-Tactile/runs/tactile-pusht"
rows = []

def read(path):
    return json.loads((ROOT / path).read_text())

def add(fid, panel, kind, series, category, y, source, x=None, n=None, ci=(None,None)):
    rows.append(dict(zip(FIELDS,(str(fid).zfill(2),panel,kind,series,category,x,y,*ci,n,str(source)))))

def table(path, heading):
    block = (ROOT / path).read_text().split(heading+"\n",1)[1].split('\n## ',1)[0]
    return [[cell.strip() for cell in line.strip().strip('|').split('|')] for line in block.splitlines()
            if line.startswith('|')][2:]

def pct(s):
    return float(s.split('%')[0])

def forest(fid, panel, label, value, source, sign=1):
    add(fid,panel,'forest','',label,100*sign*value['difference'],source,n=100,
        ci=sorted(100*sign*v for v in value['ci']))

bc = 'pusht-bc-17k/statistics.json'
flow = 'pusht-flow-imitation-baselines/statistics.json'
expert = 'pusht-expert-heldout/results.json'
diag = 'pusht-heldout-diagnostics/statistics.json'
b, f, e, d = map(read,(bc,flow,expert,diag))
names = ['Standard BC 12k','Standard BC 17k','BC-Flow 17k','DAgger-Flow 17k',
         'LeWAM Direct','LeWAM Best-of-K','LeWAM Gradient']
raw = [names[0],names[1],'bc-flow 17k','dagger-flow 17k','LeWAM direct 12k','LeWAM best-of-K 12k','LeWAM gradient 12k']
keys = ['standard-bc-e10','lewam-direct-e5','lewam-best_of_k-e5','lewam-grad-e5']
metrics = ['success','object_only_success','initially_unsolved_success','initially_unsolved_object_success']
panels = ['Official success (%)','Object-only success (%)','Initially unsolved · official (%)','Initially unsolved · object-only (%)']
errors = dict(zip(['Block translation (px)','Block orientation (rad)','Pusher translation (px)'],
    ['final_block_position_error','final_block_orientation_error_rad','final_pusher_position_error']))
for name, key in zip(names,raw):
    a = b['metrics'][key]
    assert a['episodes'] == 100 and a['initially_unsolved_n'] == 64
    for i,(m,p) in enumerate(zip(metrics,panels)):
        add(1,p,'bars',name,name,100*a[m],bc,n=100 if i<2 else 64)
        if name in names[-3:]:
            add(3,'All episodes (%)' if i<2 else 'Initially unsolved (%)','bars',
                'Official' if i%2==0 else 'Object-only',name,100*a[m],bc,n=100 if i<2 else 64)
    if name != names[0]:
        for panel,field,scale in [('Invocation latency', 'planning_latency_seconds',1000),
                                  ('Total inference per episode','inference_seconds',1)]:
            add(13,panel,'scatter',name,name,100*a['success'],bc,x=a[field]*scale,n=100)
for name, sign in [(raw[6],-1),(raw[5],-1)]:
    forest(2,'Official success',name[:-4]+' − Standard BC 17k',b['paired'][name]['success'],bc,sign)
for left,right in [(3,0),(2,1),(3,1),(3,2)]:
    k1,k2=keys[left],keys[right]
    direct=f'{k1} minus {k2}'
    value=e['paired'].get(direct)
    sign=1 if value else -1
    value=value or e['paired'][f'{k2} minus {k1}']
    label=dict(zip(keys,[names[0],*names[-3:]]))
    contrast=label[k1]+' − '+label[k2]
    forest(2,'Official success',contrast,value['success'],expert,sign)
    if right:
        for m,p in zip(metrics[:2],['Official','Object-only']):
            forest(3,'Paired improvements',contrast+' · '+p,value[m],expert,sign)
for left,right in [('gradient','dagger-flow (12k)'),('gradient','dagger-flow (17k)'),
                   ('gradient','bc-flow (17k)'),('best-of-K','dagger-flow (17k)')]:
    forest(2,'Official success',f'LeWAM {left} − {right}',
           f['paired'][f'LeWAM {left} (12k) minus {right}']['success'],flow)

paths = ['pusht-expert-heldout/evaluations/expert/'+keys[0],'pusht-bc-17k/evaluations',
         *[f'pusht-flow-imitation-baselines/evaluations/{s}/step-17000' for s in ('bc-flow','dagger-flow')],
         *['pusht-expert-heldout/evaluations/expert/'+k for k in keys[1:]]]
def episodes(path):
    files=sorted((ROOT/path).glob('episode-*.json'))
    return {r['episode']:r for r in (json.loads(p.read_text()) for p in files)}

episode_data = {}
for name,key,path in zip(names,raw,paths):
    obs=episodes(path)
    if len(obs)!=100:
        candidates=list((ROOT/path).rglob('episode-000.json'))
        if len(candidates)==1:
            path=str(candidates[0].parent.relative_to(ROOT))
            obs=episodes(path)
    assert len(obs)==100,(path,len(obs))
    episode_data[name]=obs
    for panel,m in errors.items():
        assert np.isclose(np.mean([r[m] for r in obs.values()]),b['metrics'][key][m])
        for idx,r in obs.items():
            add(4,panel,'box',name,str(idx),r[m],path,n=100)
rng=np.random.default_rng(42)
differences=[]
for name in names[:-1]:
    a,z=episode_data[name],episode_data[names[-1]]
    assert a.keys()==z.keys()
    for field in errors.values():
        diff=np.array([z[i][field]-a[i][field] for i in sorted(a)])
        lo,hi=np.quantile(rng.choice(diff,(5000,len(diff))).mean(axis=1),[.025,.975])
        differences.append((name,field,diff.mean(),lo,hi,len(diff)))
with (OUT/'data/manipulation_paired_errors.csv').open('w',newline='') as file:
    writer=csv.writer(file)
    writer.writerow(['baseline','metric','gradient_minus_baseline','lower','upper','n'])
    writer.writerows(differences)

banks={'original':'Original overlapping','generated':'Generated expert window','random_ood':'Random OOD'}
for bank,label in banks.items():
    summary=e['summaries'][bank]
    for key,name in zip(keys,[names[0],*names[-3:]]):
        for m,p in zip(metrics[:2],panels[:2]):
            add(5,p,'bars',name,label,100*summary[key][m],expert,n=100)
    for key,name in zip(keys[2:],names[-2:]):
        add(5,'Official gain over Direct (pp)','bars',name,label,
            100*(summary[key]['success']-summary[keys[1]]['success']),expert,n=100)
    if 'lewam-teacher' in summary:
        for m,p in zip(metrics[:2],['Official','Object-only']):
            add(5,'Visual teacher success (%)','bars',p,label,100*summary['lewam-teacher'][m],expert,n=100)
qualification='pusht-lewam-curriculum/REPORT.md'
qual=next(line for line in (ROOT/qualification).read_text().splitlines() if line.startswith('| best_of_k |'))
add(5,'Visual teacher success (%)','bars','Official','Qualification',pct(qual.split('|')[-2]),qualification,n=50)

frozen='frozen-jepa-policy/REPORT.md'
for key,_,official,obj,unsolved,*_ in table(frozen,'## Final training endpoints'):
    if 'CEM' in key:
        for p,y in zip(panels[:2],[official,obj]):
            add(7,p,'bars','Original CEM',key.split()[1],pct(y),frozen,n=100)
        continue
    label={'random':'Random encoder','scratch':'Scratch blind JEPA','standard-bc':'Standard BC 12k'}.get(key,key.capitalize())
    for p,y in zip(['Official','Object-only'],[official,obj]):
        add(6,'Frozen policy success (%)','bars',p,label,pct(y),frozen,n=100)
    add(6,panels[2],'bars',label,label,pct(unsolved),frozen,n=64)
    if key.startswith(('curriculum','abrupt')):
        family,budget=key.split('-')
        add(6,'Masking comparison · official (%)','bars',family.capitalize(),budget,pct(official),frozen,n=100)
    if key.startswith('curriculum'):
        for p,y in zip(panels[:2],[official,obj]):
            add(7,p,'bars','Frozen encoder + BC',key.split('-')[1],pct(y),frozen,n=100)
fp='frozen-jepa-policy/comparison/paired.json'
for key,val in read(fp)['endpoints'].items():
    add(6,'Official difference vs BC','forest','',key,val['mean'],fp,n=100,ci=val['ci95'])

for budget in (12,17):
    for name,key in [('Standard BC',None),('BC-Flow',f'bc-flow ({budget}k)'),('DAgger-Flow',f'dagger-flow ({budget}k)')]:
        a=f['summaries'][key] if key else b['metrics'][f'Standard BC {budget}k']
        for m,p in zip(metrics[:2],panels[:2]):
            add(8,p,'lines',name,'',100*a[m],flow if key else bc,x=budget*1000,n=100)
        add(8,'Official success vs online expert queries (%)','points',name,'',100*a['success'],flow if key else bc,
            x=a.get('extra_expert_queries',0),n=100)
for name,key in zip(names[1:],raw[1:]):
    if name in names[-3:]:
        for m,p in zip(metrics[:2],panels[:2]):
            add(8,p,'lines',name,'',100*b['metrics'][key][m],bc,x=17000,n=100)
        add(8,'Official success vs online expert queries (%)','points',name,'',100*b['metrics'][key]['success'],bc,x=0,n=100)
    for m,p in zip(metrics[:2],['Official','Object-only']):
        add(8,'17k downstream updates · success (%)','bars',p,name,100*b['metrics'][key][m],bc,n=100)
diagnostic_names=dict(zip(d['cumulative'],[names[0],'Fast-LeWM 12k + CEM','Fast-LeWM 12k + BC','Fast-LeWM 21k + BC',*names[-3:]]))
for key,label in diagnostic_names.items():
    for condition in ['original','contact']:
        for m,p in zip(metrics[:2],panels[:2]):
            val=d['summary'][f'{condition}/{key}'][m]
            add(9,p,'bars',condition.title(),label,100*(val['mean'] if isinstance(val,dict) else val),diag,n=100)
    forest(9,'Official gain from contact',label,d['paired'][f'contact/{key}']['success'],diag)
    for metric,p in zip(['first_success_action','first_object_success_action'],panels[:2]):
        for x,y in d['cumulative'][key][metric].items():
            add(10,p,'lines',label,'Executed actions',100*y,diag,x=int(x),n=100)

logs=ROOT/'pusht-lewam-curriculum/checkpoints/student/curriculum/metrics'
for file in sorted(logs.glob('*.json')):
    a=json.loads(file.read_text())
    for panel,series,m in [('Vision masking schedule','Spatial mask','spatial_mask'),
        ('Vision masking schedule','Full dropout','vision_dropout_probability'),
        ('Blind dynamics loss','Dynamics','validation_dynamics'),('Blind flow loss','Flow','validation_flow'),
        ('Teacher alignment loss','Alignment','validation_alignment'),('Effective rank','Rank','effective_rank'),
        ('Latent variance','Variance','validation_latent_variance')]:
        if m in a:
            add(11,panel,'lines',series,'Student updates',a[m],file.relative_to(ROOT),x=a['step'])

teacher='followup/teacher_ablations'
for folder in sorted((ROOT/teacher).iterdir()):
    file=folder/'measurements.json'
    if file.exists():
        obs=json.loads(file.read_text())['episodes']
        add(12, 'Official success (%)','bars','Fast-LeWM teacher',folder.name,
            100*np.mean([r['success'] for r in obs]),file.relative_to(ROOT),n=len(obs))
ranking=defaultdict(list)
for record in read(teacher+'/offline.json'):
    ranking[record['condition'],record['contact']].append(record['action_changed'])
for (condition,contact), vals in ranking.items():
    add(12,'Top candidate changed (%)','bars','Contact' if contact else 'No contact',condition,100*np.mean(vals),
        teacher+'/offline.json',n=len(vals))

ledger='pusht-lewam-curriculum/comparison/compute.json'
compute=read(ledger)
for name,a in compute['train'].items():
    add(14,'LeWAM stage cost · allocated GPU-hours','bars','Allocated',name,a['gpu_hours'],ledger)
add(14,'LeWAM adaptation · training subtotal (GPU-hours)','bars','Allocated','LeWAM',sum(a['gpu_hours'] for a in compute['train'].values()),ledger)
for name,a in compute['cache'].items():
    add(14,'Embedding cache construction (wall seconds)','bars','Wall time',name,a['wall_seconds'],ledger)
for key,head,_,_,student in table(frozen,'## Training and upstream compute'):
    add(14,'Fast-LeWM reported stage GPU-hours','bars','Policy head',key,float(head),frozen)
    if float(student):
        add(14,'Fast-LeWM reported stage GPU-hours','bars','Student',key,float(student),frozen)

for key,a in f['summaries'].items():
    if 'training_gpu_hours' in a:
        add(14,'Flow optimizer GPU-hours','bars','Training',key,a['training_gpu_hours'],flow)
add(14,'Standard BC reported optimizer GPU-hours','bars','Training','12k',0.115,frozen)
add(14,'Standard BC reported optimizer GPU-hours','bars','Training','17k cumulative',
    0.115+b['additional_gpu_hours'],f'{frozen} + {bc}')
for key in ('expert_seconds','learner_seconds'):
    add(14,'DAgger collection (wall seconds)','bars','Collection',key.replace('_seconds','').title(),
        sum(r[key] for r in f['dagger_rounds']),flow)

for bank,path in [('original','baseline-comparison/banks/final.json'),
                  ('generated','pusht-expert-heldout/bank.json'),('random_ood','truly-heldout-eval/bank.json')]:
    records=read(path)
    unsolved=[]
    for r in records:
        s,g=map(np.asarray,(r['state'],r['goal_state']))
        distance=np.linalg.norm(s[2:4]-g[2:4])
        angle=abs((s[4]-g[4]+np.pi)%(2*np.pi)-np.pi)
        unsolved.append(distance>=20 or angle>=np.pi/9)
        for panel,y in [('Initial block error (px)',distance),('Initial orientation error (rad)',angle),
                        ('Pusher to block (px)',np.linalg.norm(s[:2]-s[2:4]))]:
            add(15,panel,'distribution',banks[bank],'',y,path,n=len(records))
        add(15,'Goal block position (px)','map',banks[bank],'',g[3],path,x=g[2],n=len(records))
    for category,y in [('Solved',100*(1-np.mean(unsolved))),('Unsolved',100*np.mean(unsolved))]:
        add(15,'Initial object status (%)','bars',category,banks[bank],y,path,n=len(records))

bank_source='pusht-expert-heldout/bank-statistics.json'
replay=read(bank_source)['expert_replay']
reached=sum(r['official'] for r in replay)
for label,description in [
    ('Original overlapping','Archived expert route → 24-action window\nOverlaps upstream pretraining'),
    ('Generated expert window',f'Perturbed archived route → 24-action goal\n{reached}/{len(replay)} reference replays succeeded\nZero exact matches in the overlap audit'),
    ('Random OOD','Independently sampled starts\nFixed target block pose')]:
    add(15,'Bank construction','schematic',label,description,0,bank_source)

fair='fair-bc-variants/REPORT.md'
keep={'original-e10':'Standard BC E10','original-hybrid-e25-w10':'Original BC hybrid',
      'explicit-hybrid-e25-w3':'Explicit-goal BC hybrid','jepa-original':'Fast-LeWM original CEM',
      'jepa-curriculum-12k':'Fast-LeWM hybrid','pusher-only':'Pusher-only planner','direct-goal':'Direct-to-goal pusher'}
for key,n,official,obj,_,pusher in table(fair,'## C. Main fresh held-out comparison'):
    if key in keep:
        for p,y in zip([*panels[:2],'Final pusher error (px)'],[pct(official),pct(obj),float(pusher)]):
            add(16,p,'bars',keep[key],keep[key],y,fair,n=int(n))

updated='pusht-extended-training-dagger/evaluations/'
extended=['standard-bc-26k','bc-flow-26k/direct-e5','dagger-flow-26k/direct-e5',
          'lewam-21k/direct-e5','lewam-21k/best_of_k-e5','lewam-21k/grad-e5']
obs=[episodes(updated+path) for path in extended]
if all(len(o)==100 and o.keys()==episode_data[names[1]].keys()
       and all(r['goal_row']==episode_data[names[1]][i]['goal_row'] for i,r in o.items()) for o in obs):
    for name,path,data in zip([n.replace('17k','26k') for n in names[1:]],extended,obs):
        for p,m in zip(panels,metrics):
            if m in metrics[:2]:
                add(17,p,'bars',name,name,100*np.mean([r[m] for r in data.values()]),updated+path,n=100)

with (OUT/'data/figure_data.csv').open('w',newline='') as file:
    writer=csv.DictWriter(file,fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)
generate(OUT/'data/figure_data.csv',OUT)
