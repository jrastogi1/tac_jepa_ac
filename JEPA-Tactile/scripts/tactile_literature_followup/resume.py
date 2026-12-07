"""Resume the literature campaign using existing artifacts and durable gates."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess

ROOT=Path('runs/tactile-literature-followup')
SCRIPTS=Path('scripts/tactile_literature_followup')
JOB=SCRIPTS/'job.sbatch'
GATE=SCRIPTS/'resume.sbatch'
TEACHER='runs/precision-ppo-followup-20261126/continuation/training/checkpoints/update-25000.pt'
R87='runs/tactile-tracking-followup/relative-encoding/quat/step-000191.pt'
NEXUS=Path('/fs/nexus-scratch/shane10j/tactile-literature-followup-20261201')


def read(path):
    return json.loads(path.read_text())


def publish(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def submit(name,*args):
    path=ROOT/'resume-jobs.json'
    jobs=read(path) if path.exists() else {}
    if name not in jobs:
        cmd=['sbatch','--parsable',*map(str,args)]
        jid=subprocess.check_output(cmd,text=True).strip().split(';')[0]
        jobs[name]=dict(id=jid,command=cmd)
        publish(path,jobs)
        print(name,jid,flush=True)
    return jobs[name]['id']


def matrix(name,rows,*args):
    path=ROOT/f'{name}-matrix.json'
    if not path.exists():
        publish(path,rows)
    return submit(name,f'--array=0-{len(rows)-1}%2','--exclude=tron11,tron15',*args,'--matrix',path)


def independent():
    path=ROOT/'reproduce-ppo-20s-528'
    if not (path/'evaluation.json').exists():
        submit('ppo-20s-retry','--time=00:30:00','scripts/precision_stock_ppo/evaluate.sbatch',
               '--checkpoint',TEACHER,'--output',path,'--protocol','fixed','--repeats',24,'--seed',2502,'--max-ticks',600)
    submit('stock-contact-audit','--exclude=tron11,tron15',JOB,'physics_audit.py','--envs',64,
           '--ticks',600,'--output',ROOT/'stock-contact-audit')
    anchor=read(ROOT/'anchor-smoke-matrix.json')
    jid=matrix('anchor-smoke',anchor,'scripts/ecrl/job.sbatch','--output-root',ROOT/'anchor')
    submit('anchor-evaluation-gate',f'--dependency=afterany:{jid}',GATE,'anchor_evaluation')
    for tag in ('clean','noisy'):
        smoke=ROOT/f'r87-ppo-smoke-{tag}'
        check=read(smoke/'warm-start-check.json')
        if not (smoke/'complete.json').exists() or check['mean_max_abs_error']>1e-6 or check['likelihood_ratio_max_abs_error']>1e-6:
            raise RuntimeError(f'{tag} R87 smoke did not validate')
        jid=submit(f'r87-{tag}-scale','--exclude=tron11,tron15',JOB,'r87_ppo.py','--envs',2048,
                   '--iterations',10,'--calibrate',2,'--output',ROOT/f'r87-{tag}-scale',
                   *(['--corrupt'] if tag=='noisy' else []))
        submit(f'r87-{tag}-production-gate',f'--dependency=afterok:{jid}',GATE,'production',tag)
    submit('historical-publication','--dependency=afterany:8671166',GATE,'historical')


def coverage_and_goals():
    common=['--envs',512,'--iterations',24,'--calibrate',2,'--seed',9731]
    coverage=[[*common,'--coupled','--lanes',lanes,'--passes',passes,'--estimator-batch',32,
                '--output',str(ROOT/'coverage'/f'C{lanes}-R{passes}')]
              for lanes,passes in ((128,1),(128,2),(512,2))]
    goals=[[*common,'--goal-interval',interval,'--goal-fraction',fraction,
             '--output',str(ROOT/'goal-schedules'/name)]
           for name,interval,fraction in [('G0',0,0.),('G2',150,1.),('G4',150,.5)]]
    matrix('coverage-smoke',coverage,JOB,'r87_matrix.py')
    matrix('goal-schedule-smoke',goals,JOB,'r87_matrix.py')


def offline():
    rows=[dict(shape=shape,anchor=anchor,updates=1000,seed=5831,
               out=str(ROOT/'geometry-observer'/f'{shape}-{anchor}'))
          for shape,anchor in (('none',0.),('axes',0.),('bps',0.),('none',.5),('none',1.))]
    matrix('geometry-observer-screen',rows,'--time=06:00:00',JOB,'geometry_fit.py')
    submit('motor-prior-screen','--time=03:00:00','--exclude=tron11,tron15',JOB,
           'motor_fit.py','--out',ROOT/'motor-prior-screen')


def mechanics():
    for name,peak in [('static',0.),('tangential',.35),('torsional',.006)]:
        submit('contact-'+name,'--exclude=tron11,tron15',JOB,'physics_audit.py',
               '--envs',64,'--ticks',240,'--load',name,'--peak',peak,'--output',ROOT/f'contact-{name}')


def latent():
    rows=[dict(envs=128,updates=10,seed=8431,alignment=coefficient,
               output=str(ROOT/'latent-screen'/name)) for name,coefficient in [('LA0',0.),('LA1',.1)]]
    matrix('latent-smoke',rows,JOB,'latent_screen.py')


def placement():
    source=ROOT/'sensor-layouts.json'
    layouts=read(source)['layouts']
    rows=[]
    for budget,cases in layouts.items():
        sensor=f'FS{budget}'
        for key,report in cases.items():
            folder=ROOT/'placement'/f'{sensor}-{key}'
            folder.mkdir(parents=True,exist_ok=True)
            path=folder/'sites.json'
            publish(path,{sensor:report['indices']})
            rows.append(dict(data='runs/spatial-tactile-online-distillation/data',output=str(folder),
                             site_selection=str(path),sensor=sensor,steps=10000))
    matrix('placement-fit',rows,'--time=04:00:00',JOB,'layout_fit.py')


def coupling():
    for branch in ('stock','r87'):
        name=f'coupled-{branch}-smoke'
        out=ROOT/name
        script='coupled.py' if branch=='stock' else 'r87_ppo.py'
        updates=['--updates',10] if branch=='stock' else ['--iterations',10,'--calibrate',2,'--coupled']
        jid=submit(name,'--exclude=tron11,tron15',JOB,script,'--envs',128,'--output',out,*updates)
        submit(f'{name}-gate',f'--dependency=afterok:{jid}',GATE,'coupling_scale',branch)


def coupling_scale(branch):
    root=ROOT/f'coupled-{branch}-smoke'
    rows=[json.loads(line) for line in (root/'training.jsonl').read_text().splitlines()]
    if not (root/'complete.json').exists() or not rows or rows[-1].get('estimator_loss') is None:
        raise RuntimeError('Warm-start observer updates did not complete')
    name=f'coupled-{branch}-scale'
    script='coupled.py' if branch=='stock' else 'r87_ppo.py'
    updates=['--updates',10] if branch=='stock' else ['--iterations',10,'--calibrate',2,'--coupled']
    jid=submit(name,'--exclude=tron11,tron15',JOB,script,'--envs',2048,'--output',ROOT/name,*updates)
    submit(f'{name}-gate',f'--dependency=afterok:{jid}',GATE,'coupling_production',branch)


def coupling_production(branch):
    name=f'coupled-{branch}-production'
    script='coupled.py' if branch=='stock' else 'r87_ppo.py'
    # 2048 environments x 16 decisions x 16000 PPO updates.
    updates=['--updates',16000] if branch=='stock' else ['--iterations',16000,'--calibrate',153,'--coupled']
    jid=submit(name,'--time=16:00:00','--exclude=tron11,tron15',JOB,script,'--envs',2048,
           '--hold',153,'--decay',4000,'--output',ROOT/name,*updates)
    submit(f'{name}-evaluation-gate',f'--dependency=afterok:{jid}',GATE,'coupled_evaluation',branch)


def coupled_eval_smoke():
    rows=[dict(branch=branch,mode=mode,panel='distill',shard=0,
               checkpoint=read(ROOT/f'coupled-{branch}-smoke'/'complete.json')['checkpoint'],
               output=str(ROOT/'coupled-evaluation-smoke'/f'{branch}-{mode}'))
          for branch in ('stock','r87') for mode in ('estimated','oracle')]
    matrix('coupled-evaluation-smoke',rows,JOB,'coupled_eval.py')


def coupled_evaluation(branch):
    name=f'coupled-{branch}-production'
    checkpoint=read(ROOT/name/'complete.json')['checkpoint']
    rows=[dict(branch=branch,mode=mode,panel=panel,shard=i,checkpoint=checkpoint,
               output=str(ROOT/'coupled-evaluation'/branch/f'{mode}-{panel}-{i}'))
          for mode in ('estimated','oracle')
          for panel,count in [('distill',4),('world-y',8),('random-180',2),('haar',4)]
          for i in range(count)]
    matrix(f'{name}-evaluation',rows,JOB,'coupled_eval.py')


def production(tag):
    meta=read(ROOT/f'r87-{tag}-scale'/'complete.json')
    if meta['updates']!=10 or meta['decisions']!=327680:
        raise RuntimeError('Scale smoke had incomplete PPO updates')
    count=1526 if tag=='clean' else 3052
    path=ROOT/f'r87-{tag}-production'
    jid=submit(f'r87-{tag}-production','--time=12:00:00','--exclude=tron11,tron15',JOB,
               'r87_ppo.py','--envs',2048,'--iterations',count,'--calibrate',10,'--output',path,
               *(['--corrupt'] if tag=='noisy' else []))
    submit(f'r87-{tag}-evaluation-gate',f'--dependency=afterok:{jid}',GATE,'r87_evaluation',tag)


def r87_evaluation(tag):
    path=ROOT/f'r87-{tag}-production'
    checkpoint=read(path/'complete.json')['checkpoint']
    rows=[dict(checkpoint=checkpoint,output=str(ROOT/'trained-r87'/f'{tag}-{panel}-{noise}-{amount}'),
               panel=panel,index=i,noise=noise,amount=amount,retention='10cm')
          for panel,noise,amount,count in [('distill','clean',0,4),('random-180','clean',0,2),
                    ('haar','clean',0,4),('world-y','clean',0,8),('distill','bias',3,4),
                    ('distill','independent',3,4),('distill','drift',3,4),('distill','latency',1,4)]
          for i in range(count)]
    jid=matrix(f'r87-{tag}-evaluation',rows,'scripts/tactile_motion_tracking/job.sbatch','relative_panel.py')
    submit(f'r87-{tag}-summary',f'--dependency=afterany:{jid}',GATE,'r87_summary',tag)


def r87_summary(tag):
    groups={}
    for row in read(ROOT/f'r87-{tag}-evaluation-matrix.json'):
        name=Path(row['output']).name
        report=groups.setdefault(name,{'trials':0,'terminal':0,'strict':0,'drops':0,'missing':[]})
        path=Path(row['output'])/f"shard-{row['index']:03d}"/'complete.json'
        if not path.exists():
            report['missing'].append(row['index'])
            continue
        for t in read(path)['episodes']:
            report['trials']+=1
            for metric in ('terminal','strict','drops'):
                report[metric]+=int(t['drop' if metric=='drops' else metric])
    publish(ROOT/f'r87-{tag}-summary.json',groups)
    qualified_noisy_coupling()


def qualified_noisy_coupling():
    files=[ROOT/f'r87-{tag}-summary.json' for tag in ('clean','noisy')]
    if not all(p.is_file() for p in files):
        return
    clean,noisy=[read(p) for p in files]
    if any(v['missing'] for bank in (clean,noisy) for v in bank.values()):
        return
    names=('distill-bias-3','distill-independent-3','distill-drift-3','distill-latency-1')
    clean_noise=sum(clean['clean-'+k]['terminal'] for k in names)
    noisy_noise=sum(noisy['noisy-'+k]['terminal'] for k in names)
    clean_full=clean['clean-distill-clean-0']['terminal']
    noisy_full=noisy['noisy-distill-clean-0']['terminal']
    passed=noisy_noise>clean_noise and noisy_full>=max(397,clean_full-26)
    publish(ROOT/'r87-noisy-coupling-qualification.json',
            dict(qualified=passed,clean_retained_accuracy_counts=[clean_full,noisy_full],
                 perturbed_terminal_counts=[clean_noise,noisy_noise],
                 criterion='Improved summed perturbation successes and at least 397/512 clean terminal with at most 26 fewer successes than clean continuation'))
    if passed:
        checkpoint=read(ROOT/'r87-noisy-production'/'complete.json')['checkpoint']
        submit('coupled-noisy-r87-smoke','--exclude=tron11,tron15',JOB,'r87_ppo.py','--checkpoint',checkpoint,
               '--coupled','--envs',128,'--iterations',10,'--output',ROOT/'coupled-noisy-r87-smoke')


def anchor_evaluation():
    rows=[]
    for case in read(ROOT/'anchor-smoke-matrix.json'):
        source=ROOT/'anchor'/case['name']/'complete.json'
        if not source.exists():
            continue
        rows.append(dict(case,phase='evaluate',name=f"eval-{case['name']}",envs=128,seed=119011,
                         evaluation_mode='estimated',checkpoint=read(source)['checkpoint']))
    if rows:
        matrix('anchor-smoke-evaluation',rows,'scripts/ecrl/job.sbatch','--output-root',ROOT/'anchor')


def historical():
    matrix_path=ROOT/'historical-ecrl-matrix.json'
    reports=[]
    for row in read(matrix_path):
        name=row['name']
        candidates=(ROOT/'historical-ecrl'/name/'complete.json',NEXUS/'historical-ecrl'/name/'complete.json')
        path=next((p for p in candidates if p.exists()),None)
        if not path:
            reports.append(dict(name=name,status='unpublished'))
            continue
        data=read(path)
        reports.append(dict(name=name,status='published',source=str(path),
                            metrics={k:data[k] for k in ('n','terminal','strict','drops','tolerances') if k in data}))
    publish(ROOT/'historical-publication.json',reports)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('independent','production','anchor_evaluation','historical','r87_evaluation','r87_summary','coupling','coupling_scale','coupling_production','placement','latent','mechanics','offline','coverage_and_goals','coupled_evaluation','coupled_eval_smoke'))
    p.add_argument('args',nargs='*')
    a=p.parse_args()
    with (ROOT/'resume.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        globals()[a.stage](*a.args)
