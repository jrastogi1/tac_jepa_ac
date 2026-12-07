"""Submit validated EcRL branches and matched evaluation panels."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import subprocess

ROOT=Path('runs/ecrl-so3')
SCRIPT=Path('scripts/ecrl')
BANK={
    'E0':dict(privileged=True),
    'E3':{},
    'E5':dict(tau=.2),
    'E9':dict(sensor='F2'),
}
BASE=dict(envs=4096,seed=7831,updates=4000,seconds=20.,steps=32)
REGISTRY=ROOT/'jobs.json'


def load(p):
    return json.loads(p.read_text())


def save(p,value):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n')
    tmp.replace(p)


def submit(label,*args):
    jobs=load(REGISTRY) if REGISTRY.exists() else {}
    if label not in jobs:
        command=['sbatch','--parsable',*map(str,args)]
        job=subprocess.check_output(command,text=True).strip().split(';')[0]
        jobs[label]=dict(id=job,command=command)
        save(REGISTRY,jobs)
        print(label,job,flush=True)
    return jobs[label]['id']


def matrix(label,rows,wall='00:30:00',throttle=2):
    path=ROOT/f'{label}-matrix.json'
    if not REGISTRY.is_file() or label not in load(REGISTRY):
        save(path,rows)
    return submit(label,f'--array=0-{len(rows)-1}%{throttle}',f'--time={wall}',
                  '--exclude=tron11,tron15',SCRIPT/'job.sbatch','--matrix',path)


def gate(label,jid,callback,*args,condition='afterany'):
    return submit(label,f'--dependency={condition}:{jid}',SCRIPT/'gate.sbatch',callback,*args)


def initial():
    smoke=[dict(BASE,**opts,name=f'smoke-{name}',envs=128,updates=4,decay=2,seconds=2.)
           for name,opts in BANK.items()]
    smoke.append(dict(BASE,name='smoke-warm',phase='warm',privileged=True,envs=128,updates=2,seconds=2.))
    jid=matrix('smoke',smoke)
    gate('smoke-gate',jid,'advance')


def retry_smoke():
    rows=load(ROOT/'smoke-matrix.json')
    failed=[row for row in rows if not (ROOT/row['name']/'complete.json').is_file()]
    if not failed:
        advance()
        return
    jid=matrix('smoke-retry',[dict(row,name=row['name']+'-retry') for row in failed])
    gate('smoke-retry-gate',jid,'advance')


def advance():
    source=next((ROOT/key for key in ('smoke-E3-retry','smoke-E3','smoke-E5')
                 if (ROOT/key/'complete.json').is_file()),None)
    if source is None:
        save(ROOT/'production-gate.json',dict(blocker='Coupled E3 smoke has no checkpoint'))
        return
    result=load(source/'complete.json')
    row=dict(load(source/'manifest.json'),phase='evaluate',name='smoke-autonomous-evaluation',envs=64,seconds=2.,
             seed=313711,checkpoint=result['checkpoint'],evaluation_mode='estimated')
    jid=matrix('smoke-evaluation',[row],throttle=1)
    bench=benchmarks()
    retry=load(REGISTRY).get('smoke-retry',{}).get('id')
    dependencies=':'.join(x for x in (jid,bench,retry) if x)
    gate('smoke-evaluation-gate',dependencies,'production')


def benchmarks():
    profiles=[dict(BASE,name=f'bench-{n}',envs=n,updates=updates,decay=1,seconds=2.,
                   sensor='F2' if n==4096 else 'F0')
              for n,updates in ((32,10),(512,2),(4096,2))]
    return matrix('benchmarks',profiles,throttle=2)


def production():
    ev=ROOT/'smoke-autonomous-evaluation'/'complete.json'
    if not ev.is_file() or load(ev)['n']!=64:
        save(ROOT/'production-gate.json',dict(blocker='Autonomous benchmark smoke is incomplete'))
        return
    incomplete=[n for n in (32,512,4096) if not (ROOT/f'bench-{n}'/'complete.json').is_file()]
    if incomplete:
        save(ROOT/'production-gate.json',dict(blocker='Missing scale or endurance benchmarks',envs=incomplete))
        return
    # Check each branch independently. A failed auxiliary smoke does not block the core comparison.
    results={}
    free=shutil.disk_usage(ROOT).free
    for name,opts in BANK.items():
        root=ROOT/f'smoke-{name}'
        if (ROOT/f'smoke-{name}-retry'/'complete.json').is_file():
            root=ROOT/f'smoke-{name}-retry'
        if not (root/'complete.json').is_file():
            results[name]='Smoke checkpoint missing'
            continue
        final=load(root/'complete.json')
        trajectory=[json.loads(line) for line in (root/'training.jsonl').read_text().splitlines()]
        if final['updates']!=4 or len(trajectory)!=4 or (name!='E0' and
                       (trajectory[-1]['estimated']!=128*32 or trajectory[-1]['state_loss'] is None)):
            results[name]='Smoke had no completed estimated-state optimizer step'
            continue
        if free<300*1024**2:
            results[name]=f'Only {free} shared bytes free. Initial checkpoints need 300 MiB of combined headroom.'
            continue
        row=dict(BASE,**opts,name=name)
        if name=='E0':
            row['updates']=1000
        jid=matrix(name,[row],wall='12:00:00',throttle=1)
        gate(f'{name}-evaluation-gate',jid,'schedule_evaluation',name,condition='afterok')
        results[name]=jid
    warm=any((ROOT/name/'complete.json').is_file() for name in ('smoke-warm','smoke-warm-retry'))
    if warm and free>=300*1024**2:
        row=dict(BASE,name='warm-source',phase='warm',privileged=True,envs=1024,updates=153,tolerance=5,dwell=30)
        jid=matrix('warm-source',[row],wall='06:00:00',throttle=1)
        gate('warm-source-evaluation-gate',jid,'schedule_evaluation','warm-source',condition='afterok')
        results['E4_warm_preparation']=jid
    save(ROOT/'production-gate.json',results)


def schedule_evaluation(name):
    root=ROOT/name
    source=load(root/'manifest.json')
    checkpoint=load(root/'complete.json')['checkpoint']
    modes=['oracle'] if name=='warm-source' else ['estimated','oracle']
    panels=('distill',) if name=='warm-source' else ('distill','world-y','random-180','haar','successive')
    rows=[]
    for mode in modes:
        for panel in panels:
            for i in range(4 if panel=='distill' else 2):
                rows.append(dict(source,phase='evaluate',name=f'eval-{name}-{mode}-{panel}-{i}',
                                 evaluation_mode=mode,panel=panel,envs=144 if panel=='world-y' else 128,
                                 index=i,seed=313711+i,checkpoint=checkpoint))
    for checkpoint_path in sorted(root.glob('milestone-*.pt')):
        for mode in modes:
            rows.append(dict(source,phase='evaluate',name=f'eval-{name}-{mode}-{checkpoint_path.stem}',
                             evaluation_mode=mode,panel='distill',envs=128,index=0,
                             seed=313711,checkpoint=str(checkpoint_path),milestone=checkpoint_path.stem))
    if name in ('E0','E1'):
        fit_observer(name)
    jid=matrix(f'{name}-evaluation',rows,wall='00:35:00')
    gate(f'{name}-evaluation-summary-gate',jid,'summarize',name)


def fit_observer(source):
    name='E1' if source=='E0' else 'E2'
    checkpoint=load(ROOT/'E0'/'complete.json')['checkpoint']
    row=dict(BASE,name=name,phase='observer',envs=1024,updates=153,checkpoint=checkpoint,
             evaluation_mode='oracle' if name=='E1' else 'estimated')
    if name=='E2':
        row['observer_start']=load(ROOT/'E1'/'complete.json')['checkpoint']
    jid=matrix(name,[row],wall='06:00:00',throttle=1)
    gate(f'{name}-evaluation-gate',jid,'schedule_evaluation',name,condition='afterok')


def summarize(name):
    rows=load(ROOT/f'{name}-evaluation-matrix.json')
    totals={}
    for spec in rows:
        key=spec['evaluation_mode']+'/'+spec['panel']
        if spec.get('milestone'):
            key+='/'+spec['milestone']
        item=totals.setdefault(key,dict(n=0,terminal=0,strict=0,drops=0,missing=[]))
        p=ROOT/spec['name']/'complete.json'
        if not p.is_file():
            item['missing'].append(spec['index'])
            continue
        result=load(p)
        for field in ('n','terminal','strict','drops'):
            item[field]+=result[field]
    save(ROOT/f'{name}-evaluation-summary.json',totals)
    if name=='warm-source':
        panel=totals['oracle/distill']
        # Compare against the fresh R87 result (82.6%); require proximity before launching E4.
        if not panel['missing'] and panel['n']==512 and panel['terminal']/512>=.776:
            path=load(ROOT/'warm-source'/'complete.json')['checkpoint']
            jid=matrix('E4',[dict(BASE,name='E4',warm=path)],wall='12:00:00',throttle=1)
            gate('E4-evaluation-gate',jid,'schedule_evaluation','E4',condition='afterok')
        else:
            save(ROOT/'E4-blocked.json',dict(reason='Feedforward initialization below 77.6% oracle terminal',result=panel))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('initial','advance','benchmarks','production','retry_smoke','schedule_evaluation','summarize'))
    p.add_argument('args',nargs='*')
    a=p.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'jobs.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        globals()[a.stage](*a.args)
