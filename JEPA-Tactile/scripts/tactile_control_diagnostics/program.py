"""Schedule validated dependent experiments and track their actual artifacts."""
import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import time

OUT=Path('runs/tactile-control-diagnostics-20261127')
EVAL='scripts/tactile_control_diagnostics/evaluate.sbatch'
TRAIN='scripts/direct_tactile_ppo/train.sbatch'
GATE='scripts/tactile_control_diagnostics/gate.sbatch'
ARCHIVE=Path('runs/tactile-precision-current-teacher-20261126')
DECISIONS=2_621_440_000
THRESHOLDS=(25_000_000,50_000_000,100_000_000,250_000_000,500_000_000,
            750_000_000,1_000_000_000,1_500_000_000,2_000_000_000,DECISIONS)


def read(p):
    return json.loads(p.read_text())


def atomic(p,d):
    pending=p.with_suffix('.pending')
    pending.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    pending.replace(p)


class Jobs:
    def __init__(self,root):
        self.root=root
        self.path=root/'jobs.json'
        self.jobs=read(self.path) if self.path.is_file() else {}

    def submit(self,label,*args):
        if label in self.jobs:
            return self.jobs[label]['id']
        command=['sbatch','--parsable',*map(str,args)]
        job=subprocess.check_output(command,text=True).strip().split(';')[0]
        self.jobs[label]={'id':job,'command':command}
        atomic(self.path,self.jobs)
        print(label,job,flush=True)
        return job

    def evaluate(self,label,conditions):
        if label in self.jobs:
            return self.jobs[label]['id']
        matrix=self.root/(label+'@matrix.json')
        atomic(matrix,conditions)
        return self.submit(label,f'--array=0-{len(conditions)-1}%2',EVAL,'--matrix',matrix,
                           '--output',self.root/'rollouts')

    def retry_rollouts(self,label,command,*args):
        matrix=self.root/(label+'@matrix.json')
        if not matrix.exists():
            matrix=self.root/(label+'-matrix.json')
        missing=[i for i,c in enumerate(read(matrix))
                 if not (self.root/'rollouts'/c['name']/f"shard-{c.get('shard',0)}"/'complete.json').exists()]
        if not missing:
            return False
        retry=f'{label}-retry'
        if retry in self.jobs:
            raise ValueError(f'{label} still has missing rollout shards after restart: {missing}')
        indices=','.join(map(str,missing))
        jid=self.submit(retry,f'--array={indices}%2','--exclude=tron15,tron11',EVAL,
                        '--matrix',matrix,'--output',self.root/'rollouts')
        self.submit(retry+'-gate','--dependency=afterany:'+jid,GATE,self.root,command,*args)
        return True

    def summarize(self):
        panels={}
        for d in sorted((self.root/'rollouts').glob('*')):
            trials=[r for p in sorted(d.glob('shard-*/complete.json')) if p.parent.name[6:].isdigit()
                    for r in read(p)['episodes']]
            if not trials:
                continue
            panels[d.name]=dict(n=len(trials),terminal=sum(r['terminal'] for r in trials),
                 strict=sum(r['strict'] for r in trials),drops=sum(r['drop'] for r in trials),
                 mean_min_deg=statistics.mean(r['error_minimum'] for r in trials),
                 mean_final_deg=statistics.mean(r['error_final'] for r in trials),
                 mean_progress=statistics.mean(r['progress_fraction'] for r in trials),
                 mean_rotation_deg=statistics.mean(r['maximum_rotation_deg'] for r in trials),
                 stationary_fraction=statistics.mean(r['stationary_fraction'] for r in trials))
        existing={x.stem:x.read_text().strip() for x in self.root.glob('*.job')}
        model_results={str(p.parent.relative_to(self.root)):read(p) for part in ('clones','estimators','label-efficiency','history-jepa')
                       for p in (self.root/part).glob('*/complete.json')}
        training={}
        for part in ('direct','coupled'):
            for d in (self.root/part).glob('*'):
                source=d/'training.jsonl'
                if not source.is_file():
                    continue
                with source.open('rb') as f:
                    f.seek(max(0,source.stat().st_size-8192))
                    lines=f.read().splitlines()
                try:
                    most_recent=json.loads(lines[-1])
                except (IndexError,json.JSONDecodeError):
                    continue
                training[d.name]=dict(status='completed' if (d/'complete.json').is_file() else 'running',
                                      latest=most_recent)
        phases={
            'execution':{'status':'completed' if all(panels.get('execution-'+a,{}).get('n')==512
                                                          for a in ('A0','A1','A2','A3')) else 'running'},
            'privileged-imitation':{'status':'running' if any(k.startswith('clones/') for k in model_results)
                                                   else 'submitted','required':'All 16 offline configurations and physical rollout panels'},
            'state-estimation':{'status':'running' if any(k.startswith('estimators/') for k in model_results)
                                                  else 'submitted','required':'Full E0–E9 development comparison'},
            'direct-recurrent-PPO':{'status':'running' if any(k.startswith('R3') for k in training)
                                                       else 'submitted' if any(k.startswith('R3-production') for k in self.jobs)
                                                       else 'blocked',
                                     'required':'Physical, recurrent replay, resume and production-size throughput checks'},
            'estimator-coupled-PPO':{'status':'running' if any(k.startswith('coupled-') for k in training)
                                                       else 'blocked',
                                     'required':'Selected persistent estimator and 256 published H6 trials'},
            'geometry-and-robustness':{'status':'blocked','required':'Meaningful autonomous stock-cube acquisition'},
        }
        output={'job_ids':existing,'dependent_jobs':self.jobs,'rollouts':panels,'models':model_results,
                'training':training,'phases':phases}
        for f in ('offline-audit','execution-audit','production-plan','reference-baseline'):
            p=self.root/(f+'.json')
            if p.exists():
                output[f]=read(p)
        atomic(self.root/'registry.json',output)
        report=['# Tactile control diagnostics progress', '',
                '| Completed rollout panel | Trials | Terminal success | Strict reach | Drops |',
                '|---|---:|---:|---:|---:|']
        for title,values in panels.items():
            report.append(f"| {title} | {values['n']} | {values['terminal']} | {values['strict']} | {values['drops']} |")
        report.extend(('', '## Phase status', ''))
        for key,meta in phases.items():
            report.append(f"- {key} · {meta['status']}")
        if training:
            report.extend(('', '## Latest published PPO updates', '',
                    '| Training run | Completed updates | Cumulative decisions |', '|---|---:|---:|'))
            for name,status in sorted(training.items()):
                row=status['latest']
                report.append(f"| {name} | {row['updates']:,} | {row['decisions']:,} |")
        estimates=[(k,v) for k,v in model_results.items() if k.startswith('estimators/')]
        if estimates:
            report.extend(('', '## Offline orientation estimates', '',
                    '| Model | Validation mean error | Test mean error | Test mean modulo cube symmetry |',
                    '|---|---:|---:|---:|'))
            for name,info in sorted(estimates):
                validation=info['validation']['mean_deg']
                test=info['test']
                report.append(f"| {name.split('/')[-1]} | {validation:.2f}° | {test['mean_deg']:.2f}° | "
                              f"{test['symmetry_aware_mean_deg']:.2f}° |")
        clones=[(k,v) for k,v in model_results.items() if k.startswith('clones/')]
        if clones:
            report.extend(('', '## Privileged behavior cloning', '',
                    '| Model | Train target RMSE | Validation target RMSE |', '|---|---:|---:|'))
            for name,info in sorted(clones):
                train_err=info['train']['target_rmse_rad']
                val_err=info['validation']['target_rmse_rad']
                report.append(f"| {name.split('/')[-1]} | {train_err:.4f} rad | {val_err:.4f} rad |")
        report.extend(('',f'{len(model_results)} offline model artifacts have passed their publication checks.'))
        pending=self.root/'progress.pending'
        pending.write_text('\n'.join(report)+'\n')
        pending.replace(self.root/'progress.md')
        return panels

    def verify_execution(self):
        audit=read(self.root/'offline-audit.json')
        if not audit['passed']:
            raise ValueError('Numerical actor reconstruction must pass')
        panels=self.summarize()
        cases={a:panels['execution-'+a] for a in ('A0','A1','A2','A3')}
        if any(v['n']!=512 for v in cases.values()):
            raise ValueError('Each action path needs 512 published trials')
        atomic(self.root/'execution-audit.json',cases)
        from scipy.stats import binomtest
        def trials(arm):
            base=self.root/'rollouts'/('execution-'+arm)
            return {r['reset_hash']:r for p in base.glob('shard-*/complete.json')
                    for r in read(p)['episodes']}
        baseline=trials('A0')
        paired={}
        for arm in ('A1','A2','A3'):
            other=trials(arm)
            if len(baseline)!=512 or baseline.keys()!=other.keys():
                raise ValueError('Execution panel requires identical reset identifiers')
            gained=sum(other[k]['terminal'] and not baseline[k]['terminal'] for k in baseline)
            lost=sum(baseline[k]['terminal'] and not other[k]['terminal'] for k in baseline)
            paired[arm]=dict(gained=gained,lost=lost,n=len(baseline),
                             difference=(gained-lost)/len(baseline),
                             exact_p=float(binomtest(gained,gained+lost).pvalue) if gained+lost else 1.)
        atomic(self.root/'execution-paired.json',paired)
        if min(cases['A1']['terminal'],cases['A2']['terminal'])<cases['A0']['terminal']-25:
            if cases['A3']['terminal']<cases['A0']['terminal']-25:
                raise ValueError('Teacher losses persist with shadow raw previous actions. Verify execution.')
            print('A3 repairs clipping-feedback shift using raw action history',flush=True)
        return cases

    def direct(self,envs=8192,attempt=0):
        self.verify_execution()
        for stage,updates in [('ppo-smoke-32',8),('ppo-smoke-256',12),('ppo-smoke-resume',16)]:
            path=self.root/stage/'complete.json'
            if not path.is_file() or read(path)['completed']!=updates:
                raise ValueError(f'Recurrent PPO check incomplete: {stage}')
        check=self.root/(f'ppo-throughput-{envs}' if not attempt else f'ppo-throughput-{envs}-retry')
        if not (check/'complete.json').is_file():
            if attempt:
                next_envs=envs//2
                if next_envs<2048:
                    raise ValueError('No verified throughput at 8,192, 4,096 or 2,048 environments')
                next_attempt=0
            else:
                next_envs=envs
                next_attempt=1
            label=f'ppo-throughput-{next_envs}'+('-retry' if next_attempt else '')
            jid=self.submit(label,'--time=00:30:00',TRAIN,'--output',self.root/label,'--envs',next_envs,'--end-update',8)
            self.submit(label+'-gate','--dependency=afterany:'+jid,GATE,self.root,'direct',next_envs,next_attempt)
            return
        recent=[json.loads(s)['elapsed_update_seconds'] for s in (check/'training.jsonl').read_text().splitlines()][2:]
        seconds=statistics.mean(recent)
        total=DECISIONS//(envs*16)
        assert envs*16*total==DECISIONS
        horizon=math.ceil(seconds*total*1.4/3600+1)
        segments=max(1,math.ceil(horizon/23))
        checkpoints=sorted({math.ceil(n/(envs*16)) for n in THRESHOLDS})
        ends=[math.ceil(total*(i+1)/segments) for i in range(segments)]
        detail=dict(envs=envs,total_updates=total,environment_decisions=DECISIONS,physics_steps=DECISIONS*4,
                    update_seconds=seconds,decisions_per_second=envs*16/seconds,
                    estimated_training_seconds=seconds*total,peak_reserved_bytes=read(check/'complete.json')['peak_reserved_bytes'],
                    segment_end_updates=ends,checkpoint_updates=checkpoints)
        atomic(self.root/'production-plan.json',detail)
        previous=None
        start=0
        for end in ends:
            label=f'R3-production-{end}'
            folder=self.root/'direct'/label
            hours=max(1,math.ceil((end-start)*seconds*1.4/3600+1))
            args=['--time='+f'{hours}:00:00',TRAIN,'--envs',envs,'--total-updates',total,'--end-update',end,
                  '--output',folder,'--save-at',*[n for n in checkpoints if start<n<=end]]
            if previous:
                olddir,jid=previous
                args=['--dependency=afterany:'+jid,*args,'--resume',olddir/'checkpoints'/f'update-{start:05d}.pt',
                      '--require-complete',olddir/'complete.json']
            jid=self.submit(label,*args)
            previous=folder,jid
            start=end
        # Release the broad sweep after the required production job is accepted.
        for label in ('sensitivity','failure','clones','estimators'):
            marker=self.root/(label+'.job')
            if marker.exists():
                subprocess.run(['scontrol','release',marker.read_text().strip()],check=False)
        diagnostic=math.ceil(100_000_000/(envs*16))
        for v in ('R0','R1','R2'):
            self.submit(v+'-diagnostic','--time='+f'{max(1,math.ceil(diagnostic*seconds*1.5/3600+.5))}:00:00',
                        TRAIN,'--variant',v,'--envs',envs,'--total-updates',total,'--end-update',diagnostic,
                        '--output',self.root/'direct'/v,'--save-at',*[i for i in checkpoints if i<=diagnostic])

    def watch(self,run,once=False):
        manifest=read(run/'manifest.json')
        n=manifest['envs']
        while True:
            for target in THRESHOLDS:
                u=math.ceil(target/(n*16))
                saved=run/'checkpoints'/f'update-{u:05d}.pt'
                if saved.is_file():
                    name=f"{manifest['variant']}-{u}"
                    repeats=4 if target in (100_000_000,500_000_000,1_000_000_000,DECISIONS) else 2
                    jid=self.evaluate(name,[dict(name=name,shard=i,online=str(saved)) for i in range(repeats)])
                    if manifest['variant']=='R3' and repeats==4:
                        self.submit(name+'-qualification-gate','--dependency=afterany:'+jid,GATE,
                                    self.root,'qualify_direct',name,str(saved),target)
                    elif manifest['variant']=='R3':
                        self.submit(name+'-summary-gate','--dependency=afterany:'+jid,GATE,
                                    self.root,'refresh_rollouts',name)
            if once or (run/'complete.json').exists():
                return
            time.sleep(60)

    def qualify_direct(self,label,checkpoint,target):
        if self.retry_rollouts(label,'qualify_direct',label,checkpoint,target):
            return
        self.summarize()
        evidence=self.acquisition(label)
        if evidence is None:
            return
        result=dict(checkpoint=checkpoint,decisions=target,**evidence)
        atomic(self.root/(label+'-acquisition.json'),result)
        if not evidence['qualifies']:
            return
        self.direct_jepa()
        self.robustness(label,dict(online=checkpoint))

    def refresh_rollouts(self,label):
        if not self.retry_rollouts(label,'refresh_rollouts',label):
            self.summarize()

    def register_existing_checks(self):
        for label in ('sensitivity','failure'):
            jid=(self.root/(label+'.job')).read_text().strip()
            self.submit(label+'-completion-gate','--dependency=afterany:'+jid,GATE,
                        self.root,'refresh_rollouts',label)

    def acquisition(self,label):
        from scipy.stats import beta

        def counts(name):
            rows=[r for p in (self.root/'rollouts'/name).glob('shard-*/complete.json')
                  for r in read(p)['episodes'] if abs(r['requested_angle'])>=30]
            return sum(r['strict'] for r in rows),len(rows)

        k,n=counts(label)
        k0,n0=counts('passive')
        if not n or not n0:
            return None
        lo=float(beta.ppf(.025,k,n-k+1)) if k else 0.
        hi=float(beta.ppf(.975,k0+1,n0-k0)) if k0<n0 else 1.
        return dict(strict=[k,n],passive=[k0,n0],lower_95=lo,passive_upper_95=hi,
                    min_requested_degrees=30,qualifies=lo>hi)

    def direct_jepa(self):
        plan=read(self.root/'production-plan.json')
        envs=plan['envs']
        updates=math.ceil(500_000_000/(envs*16))
        hours=math.ceil(updates*plan['update_seconds']*1.8/3600+1)
        for label,encoder in (('D1',None),('D2',6),('D3',7),('D4',8),('D5',8)):
            weights=ARCHIVE/'models'/f'encoder-{encoder}.pt' if encoder else None
            if weights is not None and not weights.is_file():
                raise ValueError(f'Missing verified archived encoder: {weights}')
            self.submit(label+'-500m','--time='+f'{hours}:00:00',TRAIN,
                        '--variant',label,'--envs',envs,'--total-updates',plan['total_updates'],
                        '--end-update',updates,'--output',self.root/'direct'/label,
                        *(['--encoder',weights] if weights else []),'--save-at',
                        *[u for u in plan['checkpoint_updates'] if u<=updates])

    def robustness(self,label,controller):
        conditions=[]

        def add(tag,panel,shards=4,**changes):
            conditions.extend(dict(name=f'{label}-{tag}',panel=panel,shard=i,
                                   qualification=True,**controller,**changes) for i in range(shards))

        for ticks in (298,600):
            for retention in ('stock','excursion'):
                for panel in ('distill','world-y','random-180','haar'):
                    add(f'{panel}-{ticks}-{retention}',panel,ticks=ticks,retention=retention)
        add('successive-600','successive',ticks=600)
        add('successive-1200','successive',ticks=1200)
        add('target-cuboid-zero-shot','distill',geometry='target')
        for suffix,change in (('latency-1',{'latency':1}),('latency-3',{'latency':3}),
                              ('dropout',{'dropout':.05}),('fingertip-zero',{'link':3}),
                              ('scale-low',{'scale':.9}),('scale-high',{'scale':1.1})):
            add('sensor-'+suffix,'distill',shards=2,force_perturbation=change)
        force_audit=self.root/'rollouts'/'sensor-information-smoke'/'shard-0'/'sensor-ablation.json'
        if force_audit.exists() and (q:=read(force_audit).get('nonzero_norm_quantiles_N')):
            for suffix,change in (('noise',{'noise_N':q[1]*.01}),('bias',{'bias_N':q[1]*.01}),
                                  ('quantized',{'resolution_N':q[1]*.05})):
                add('sensor-'+suffix,'distill',shards=2,force_perturbation=change)
        for scale in (.75,1.25):
            add(f'mass-{scale}','distill',shards=2,mass_scale=scale)
            add(f'friction-{scale}','distill',shards=2,friction_scale=scale)
        self.evaluate('qualification-'+label,conditions)

    def downstream(self,kind):
        if kind=='clones':
            completed={}
            for f in sorted((self.root/'clones').glob('*/complete.json')):
                p=f.parent/'best.pt'
                title=f.parent.name
                tasks=[dict(name=title,clone=str(p),shard=i) for i in range(2)]
                mem=read(f).get('memorized_lanes',{})
                tasks += [dict(name=title+'-train-resets',clone=str(p),shard=i,
                               reset_match=key,subset_lanes=lanes)
                          for i,(key,lanes) in enumerate(mem.items()) if
                          read(Path(key))['panel']!='successive']
                completed[title]=self.evaluate('eval-'+title,tasks)
            privileged=('P1-bounded-clipped','P1-raw-raw','P2-bounded-clipped')
            if all(k in completed for k in privileged):
                dependency='afterany:'+':'.join(completed[k] for k in privileged)
                self.submit('privileged-clone-gate','--dependency='+dependency,GATE,
                            self.root,'clone_check')
        else:
            rows=[(p.parent,read(p)) for p in (self.root/'estimators').glob('*/complete.json')]
            cohorts={
                'raw':[(p,d) for p,d in rows if d['model_config']['representation']=='raw' and d['model_config']['arch'] in ('E6','E7','E8')],
                'jepa':[(p,d) for p,d in rows if 'jepa' in d['model_config']['representation']],
            }
            if kind=='history':
                cohorts={'history-jepa':[(p,d) for p,d in rows if d['model_config']['representation'].startswith('history-')]}
            for label,candidates in cohorts.items():
                if not candidates:
                    continue
                path,data=min(candidates,key=lambda item:item[1]['validation']['mean_deg'])
                model=path/'estimator.pt'
                atomic(self.root/(label+'-estimator-selection.json'),dict(path=str(model),validation=data['validation']))
                name=f'H-{label}'
                tasks=[dict(name=name+'-'+h,shard=i,estimator=str(model),substitution=h)
                       for h in ('H0','H1','H2','H3','H4','H5','H6') for i in range(2)]
                job=self.evaluate(name,tasks)
                self.submit(f'{name}-pilot-gate','--dependency=afterany:'+job,GATE,self.root,'coupled',label)

    def clone_check(self):
        privileged=('P1-bounded-clipped','P1-raw-raw','P2-bounded-clipped')
        for title in privileged:
            if self.retry_rollouts('eval-'+title,'clone_check'):
                return
        evidence={title:self.acquisition(title) for title in privileged}
        atomic(self.root/'privileged-clone-acquisition.json',evidence)
        for title,data in evidence.items():
            if data and data['qualifies']:
                name=title+'-512-development'
                self.evaluate(name,[dict(name=name,shard=i+4,clone=str(self.root/'clones'/title/'best.pt'))
                                    for i in range(4)])
        if all(data and not data['qualifies'] for data in evidence.values()):
            self.privileged_dagger(1)

    def privileged_dagger(self,round_number):
        preceding=self.root/'clones'/('P1-bounded-clipped' if round_number==1 else
                                      f'privileged-dagger-{round_number-1}')/'best.pt'
        label=f'privileged-dagger-collect-{round_number}'
        beta=(.5,.25,0.)[round_number-1]
        jid=self.evaluate(label,[dict(name=label,shard=i,clone=str(preceding),dagger_beta=beta,
                            seed_offset=round_number*1_000+40_000) for i in range(4)])
        self.submit(label+'-gate','--dependency=afterany:'+jid,GATE,self.root,'privileged_dagger_fit',round_number)

    def privileged_dagger_fit(self,round_number):
        label=f'privileged-dagger-collect-{round_number}'
        if self.retry_rollouts(label,'privileged_dagger_fit',round_number):
            return
        training=sorted((self.root/'rollouts').glob('privileged-dagger-collect-*/shard-*/dagger-labels.npz'))
        if len(training)!=4*round_number:
            raise ValueError('A completed privileged DAgger chain is required')
        name=f'privileged-dagger-{round_number}'
        init='P1-bounded-clipped' if round_number==1 else f'privileged-dagger-{round_number-1}'
        jid=self.submit(name,'--time=03:00:00','scripts/tactile_control_diagnostics/offline.sbatch',
                        'clone','--variant','P1','--output',self.root/'clones'/name,'--steps',25_000,
                        '--initialize',self.root/'clones'/init/'best.pt','--aggregate',*training)
        self.submit(name+'-eval-gate','--dependency=afterok:'+jid,GATE,self.root,'privileged_dagger_eval',round_number)

    def privileged_dagger_eval(self,round_number):
        name=f'privileged-dagger-{round_number}'
        jid=self.evaluate('eval-'+name,[dict(name=name,shard=i,clone=str(self.root/'clones'/name/'best.pt'))
                                       for i in range(2)])
        if round_number<3:
            self.submit(name+'-next','--dependency=afterany:'+jid,GATE,self.root,
                        'privileged_dagger',round_number+1)

    def history(self):
        needed=[]
        for p in sorted((self.root/'history-jepa').glob('*/complete.json')):
            title=p.parent.name
            out=self.root/'estimators'/('history-'+title)
            jid=self.submit('history-estimate-'+title,'--time=04:00:00',
                'scripts/tactile_control_diagnostics/offline.sbatch','estimator','--arch','E6',
                '--representation','history-'+title,'--encoder',p.parent/'encoder.pt','--output',out)
            needed.append(jid)
        if needed:
            self.submit('history-estimation-gate','--dependency=afterany:'+':'.join(needed),
                        GATE,self.root,'downstream','history')

    def coupled(self,label):
        if self.retry_rollouts('H-'+label,'coupled',label):
            return
        integration=self.root/'coupled-integration-retry'/'complete.json'
        if not integration.exists():
            gate=f'coupled-{label}-integration-gate'
            if gate in self.jobs:
                raise ValueError('Estimator-coupled integration still needs a successful published run')
            jid=(self.root/'coupled-integration-retry.job').read_text().strip()
            self.submit(gate,'--dependency=afterany:'+jid,GATE,self.root,'coupled',label)
            return
        if read(integration)['completed']!=4:
            raise ValueError('Estimator-coupled integration needs four verified PPO updates')
        selected=read(self.root/(label+'-estimator-selection.json'))
        cases=self.summarize()
        raw=cases.get('H-'+label+'-H6')
        if not raw or raw['n']!=256:
            raise ValueError('Estimated-state closed-loop H6 must publish all 256 episodes')
        launcher='scripts/estimator_coupled_ppo/train.sbatch'
        for online in (False,True):
            for transition in ('immediate','gradual'):
                name=f'coupled-{label}-{"online" if online else "frozen"}-{transition}'
                jid=self.submit(name,'--time=03:00:00',launcher,'--output',self.root/'coupled'/name,
                            '--estimator',selected['path'],'--transition',transition,'--envs',2048,
                            '--updates',320,*(['--online'] if online else []))
                self.submit(name+'-eval-gate','--dependency=afterany:'+jid,GATE,self.root,'coupled_eval',name)

    def coupled_eval(self,name):
        data=read(self.root/'coupled'/name/'complete.json')
        if data['completed']!=320:
            raise ValueError('The 10M-decision coupled checkpoint is incomplete')
        self.evaluate('eval-'+name,[dict(name=name,shard=i,coupled=data['checkpoint'],
            estimator=data['estimator'],substitution='H6') for i in range(2)])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('command')
    p.add_argument('args',nargs='*')
    cmd=p.parse_args()
    with (cmd.root/'registry.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        jobs=Jobs(cmd.root)
        if cmd.command=='watch':
            jobs.watch(Path(cmd.args[0]),once=True)
        else:
            args=[int(v) if v.isdecimal() else v for v in cmd.args]
            getattr(jobs,cmd.command)(*args)
