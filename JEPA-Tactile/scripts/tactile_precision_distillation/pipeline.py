"""Durable Slurm stages for the current-teacher tactile distillation study."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess

PROGRAM = 'scripts/tactile_precision_distillation'
CONTROLLER = f'{PROGRAM}/pipeline.sbatch'
TRAIN = f'{PROGRAM}/train.sbatch'
EVAL = 'scripts/precision_ppo_followup/evaluate.sbatch'
TEACHER = Path('runs/precision-ppo-followup-20261126/continuation/training/checkpoints/update-25000.pt')
ROUNDS = (.5,.35,.2,.1,0.)
ONLINE = (611,3052,6104,15259,30518)


class Study:
    def __init__(self,root):
        self.root = root
        self.artifact = root/'jobs.json'
        self.jobs = json.loads(self.artifact.read_text()) if self.artifact.is_file() else {}

    def submit(self,key,*args,dependencies=()):
        if key in self.jobs:
            return self.jobs[key]['id']
        command = ['sbatch','--parsable']
        if dependencies:
            command += ['--dependency=afterany:'+':'.join(dependencies)]
        command += list(map(str,args))
        job = subprocess.check_output(command,text=True).strip().split(';')[0]
        self.jobs[key] = dict(id=job,command=command,dependencies=list(dependencies))
        pending = self.artifact.with_suffix('.tmp')
        pending.write_text(json.dumps(self.jobs,indent=2)+'\n')
        pending.replace(self.artifact)
        print(key,job,flush=True)
        return job

    def next(self,stage,dependencies,*args):
        return self.submit(f'gate-{stage}'+('-'+'-'.join(map(str,args)) if args else ''),
                           CONTROLLER,self.root,stage,*args,dependencies=dependencies)

    def report(self,label,details):
        marker = self.root/f'{label}.json'
        marker.write_text(json.dumps(details,indent=2)+'\n')

    def data(self,label,shards,student=None,beta=0.,successive=False):
        args = ['--trace','metrics','--repeats','128','--bank','teacher','--current-stock-teacher']
        if successive:
            args += ['--ticks','600','--project']
        if student:
            args += ['--student',str(student),'--dagger-beta',str(beta)]
        return self.submit(label,f'--array=0-{shards-1}%2',EVAL,self.root/'data',TEACHER,25000,
                           'successive' if successive else 'distill','--label',label,*args)

    def fit(self,key,variant,*roots,encoder=None,warm=None,epochs=12,seed=3801,deps=()):
        path = self.root/'models'/f'{key}.pt'
        args = ['--encoder',encoder] if encoder else []
        if warm:
            args += ['--warm-start',warm]
        return self.submit(key,TRAIN,'fit','--variant',variant,'--output',path,'--epochs',epochs,
                           '--seed',seed,*args,'--data',*roots,dependencies=deps)

    def evaluate(self,label,student=None,bank='student-dev',shift='clean',shards=2,ticks=600,extra=()):
        opening = ['--student',str(student)] if student else ['--tactile-audit']
        if shift!='clean':
            opening += ['--sensor-shift',shift]
        return self.submit('eval-'+label,f'--array=0-{shards-1}%2',EVAL,self.root/'evaluation',TEACHER,
                           25000,'distill','--label',label,'--bank',bank,'--ticks',ticks,
                           '--trace','metrics',*opening,*extra)

    def complete(self,folder,shards):
        runs = list(folder.glob('shard-*/complete.json'))
        if len(runs)!=shards:
            raise ValueError(f'{folder} published {len(runs)}/{shards} expected shards')
        return [json.loads(p.read_text()) for p in runs]

    def ensure_data(self,label,shards,stage,*stage_args):
        folder = self.root/'data'/label
        missing = [i for i in range(shards) if not (folder/f'shard-{i}/complete.json').is_file()]
        if not missing:
            return True
        attempt = 1+sum(key.startswith(label+'-retry-') for key in self.jobs)
        if attempt>2:
            raise ValueError(f'{label} still lacks shards {missing} after two retries')
        original = self.jobs[label]['command'][2:]
        retry = next((i for i,arg in enumerate(original) if arg.startswith('--array=')),None)
        if retry is None:
            raise ValueError(f'{label} was not an array')
        original[retry] = '--array='+','.join(map(str,missing))+'%2'
        job = self.submit(f'{label}-retry-{attempt}',*original)
        self.submit(f'gate-{label}-retry-{attempt}',CONTROLLER,self.root,stage,*stage_args,dependencies=[job])
        return False

    def score(self,label,shards=2):
        path = self.root/'evaluation'/label
        self.complete(path,shards)
        observed = json.loads((path/'summary.json').read_text())['by_horizon']['600']
        if observed.get('expert_queries',0) or observed.get('expert_interventions',0):
            raise ValueError(f'{label} was not autonomous')
        return observed

    def collection(self):
        smoke = self.complete(self.root/'sensor-collector-smoke',1)[0]
        audit = json.loads((self.root/'sensor-collector-smoke/shard-0/sensor-audit.json').read_text())
        if audit['nonzero_fraction']<=0 or not smoke['teacher_collection']:
            raise ValueError('Sensor/data smoke did not verify active data')
        self.report('teacher-selection', dict(checkpoint=str(TEACHER),checkpoint_sha256=hashlib.sha256(TEACHER.read_bytes()).hexdigest(),geometry='stock',
                    override='User requested the current teacher for the stock-cube pilot.',
                    formal_locked_qualification=False,smoke_episodes=len(smoke['episodes'])))
        fixed = self.data('demonstrations-fixed',8)
        successive = self.data('demonstrations-successive',4,successive=True)
        self.evaluate('teacher')
        self.evaluate('teacher-test',bank='student-test',shards=4)
        self.next('baselines',[fixed,successive])

    def baselines(self):
        for label,n in [('demonstrations-fixed',8),('demonstrations-successive',4)]:
            if not self.ensure_data(label,n,'baselines'):
                return
        dataset = self.root/'data'
        ids = []
        for variant in range(1,10):
            enc = None
            deps = ()
            if variant>=6:
                parent = 7 if variant==9 else variant
                enc = self.root/'models'/f'encoder-{parent}.pt'
                dependency = self.submit(f'pretrain-{parent}',TRAIN,'pretrain','--variant',parent,
                                         '--output',enc,'--data',dataset)
                deps = (dependency,)
            ids.append(self.fit(f'T{variant}',variant,dataset,encoder=enc,deps=deps))
        single = self.submit('pretrain-8-h1',TRAIN,'pretrain','--variant',8,'--single-horizon',
                             '--output',self.root/'models/encoder-8-h1.pt','--data',dataset)
        self.next('evaluate-bc',ids)
        encoders = [self.jobs[f'pretrain-{v}']['id'] for v in (6,7,8)]
        self.next('probes',[*encoders,single])

    def evaluate_bc(self):
        ids = []
        errors = []
        for variant in range(1,10):
            label = f'T{variant}'
            p = self.root/'models'/f'{label}.pt'
            if p.is_file():
                ids.append(self.evaluate(label,p))
            else:
                errors.append(label)
        if errors:
            self.report('missing-bc-models',{'variants':errors})
        if not ids:
            raise ValueError('No imitation checkpoints were published')
        self.next('select-bc',ids)

    def select_bc(self):
        scores = {}
        for v in range(1,10):
            if f'eval-T{v}' in self.jobs:
                try:
                    scores[v] = self.score(f'T{v}')['terminal_rate']
                except (ValueError,FileNotFoundError):
                    continue
        if not scores:
            raise ValueError('No completed autonomous student comparisons')
        selected = {}
        for family,variants in [('raw',(2,4)),('jepa',(7,8,9))]:
            rank = [v for v in variants if v in scores]
            if rank:
                selected[family] = max(rank,key=scores.get)
        self.report('selection',dict(autonomous_development_terminal_rates=scores,selected=selected))
        for family,v in selected.items():
            self.replicate(family,v)
            if scores[v]<.8:
                self.dagger_collect(family,v,1)
            else:
                self.final(family,v,0)

    def replicate(self,family,variant):
        ids = []
        for seed in (3803,3804):
            enc = None
            deps = ()
            if variant>=6:
                parent = 7 if variant==9 else variant
                enc = self.root/'models'/f'encoder-{parent}-seed-{seed}.pt'
                deps = (self.submit(f'pretrain-{parent}-seed-{seed}',TRAIN,'pretrain',
                                    '--variant',parent,'--output',enc,'--seed',seed,
                                    '--data',self.root/'data'/'demonstrations-fixed',
                                    self.root/'data'/'demonstrations-successive'),)
            ids.append(self.fit(f'{family}-seed-{seed}',variant,
                                self.root/'data'/'demonstrations-fixed',
                                self.root/'data'/'demonstrations-successive',
                                encoder=enc,seed=seed,deps=deps))
        self.next('replicate-eval',ids,family,variant)

    def replicate_eval(self,family,variant):
        for tag in (f'T{variant}',f'{family}-seed-3803',f'{family}-seed-3804'):
            path = self.root/'models'/f'{tag}.pt'
            if path.is_file():
                self.evaluate(f'bc-replication-{tag}',path,bank='student-test',shards=4)

    def model(self,family,variant,round):
        tag = f'T{variant}' if round==0 else f'{family}-dagger-{round}'
        return self.root/'models'/f'{tag}.pt'

    def dagger_collect(self,family,variant,round):
        old = self.model(family,variant,round-1)
        label = f'{family}-aggregation-{round}'
        # Offset reset seeds across rounds and from the original demonstration bank.
        job = self.submit(label,'--array=0-7%2',EVAL,self.root/'data',TEACHER,25000,'distill',
                          '--label',label,'--trace','metrics','--bank','teacher','--repeats',128,
                          '--seed-offset',1000+round*31,'--current-stock-teacher',
                          '--student',old,'--dagger-beta',ROUNDS[round-1],'--rescue-distance',.08)
        self.next('dagger-fit',[job],family,variant,round)

    def dagger_fit(self,family,variant,round):
        root = self.root/'data'
        if not self.ensure_data(f'{family}-aggregation-{round}',8,'dagger-fit',family,variant,round):
            return
        folds = [root/'demonstrations-fixed',root/'demonstrations-successive']
        folds += [root/f'{family}-aggregation-{i}' for i in range(1,round+1)]
        label = f'{family}-dagger-{round}'
        job = self.fit(label,variant,*folds,warm=self.model(family,variant,round-1),epochs=6)
        self.next('dagger-eval',[job],family,variant,round)

    def dagger_eval(self,family,variant,round):
        label = f'{family}-dagger-{round}'
        p = self.model(family,variant,round)
        if not p.is_file():
            raise ValueError(f'No trained checkpoint at {p}')
        job = self.evaluate(label,p)
        self.next('dagger-next',[job],family,variant,round)

    def dagger_next(self,family,variant,round):
        result = self.score(f'{family}-dagger-{round}')
        self.report(f'{family}-round-{round}',result)
        if round<len(ROUNDS):
            self.dagger_collect(family,variant,round+1)
        else:
            candidates = {0:self.score(f'T{variant}')['terminal_rate']}
            candidates.update({i:self.score(f'{family}-dagger-{i}')['terminal_rate']
                               for i in range(1,len(ROUNDS)+1)})
            self.final(family,variant,max(candidates,key=candidates.get))

    def final(self,family,variant,round):
        model = self.model(family,variant,round)
        score = self.score(f'{family}-dagger-{round}' if round else f'T{variant}')
        self.report(f'{family}-final-selection',dict(model=str(model),round=round,
                    autonomous_development_terminal=score['terminal_rate']))
        self.evaluate(f'{family}-test-clean',model,bank='student-test',shards=4)
        if score['terminal_rate']>.1 and score['strict_rate']>.25:
            for shift in ('gain_1.4','dead_middle','delay_2','noise_0.02'):
                self.evaluate(f'{family}-test-{shift}',model,bank='student-test',shift=shift,shards=4)
            for variable in ('mass','friction'):
                for scale in (.8,1.2):
                    self.evaluate(f'{family}-test-{variable}-{int(scale*100)}',model,bank='student-test',
                                  shards=4,extra=(f'--{variable}-scale',scale))
            for label,options in [('direct',()),('critic-first',('--critic-calibration',25))]:
                key=f'{family}-ppo-{label}'
                dest=self.root/'asymmetric'/key
                j=self.submit(key,TRAIN,'asymmetric','--current-stock-teacher','--teacher',TEACHER,
                              '--student',model,'--output',dest,'--geometry','stock','--updates',611,*options)
                self.next('ppo-eval',[j],key,611)
        else:
            self.report(f'{family}-ppo-gate',dict(status='pending adequate autonomous performance',
                         terminal_rate=score['terminal_rate'],strict_rate=score['strict_rate']))

    def ppo_root(self,key,step):
        return self.root/'asymmetric'/(key if step==611 else f'{key}-{step}')

    def ppo_eval(self,key,step):
        model = self.ppo_root(key,step)/'student.pt'
        if not model.is_file():
            raise ValueError(f'Asymmetric PPO failed to publish {model}')
        label=f'{key}-{step}'
        job=self.evaluate(label,model)
        self.next('ppo-continue',[job],key,step)

    def ppo_continue(self,key,step):
        family=key.split('-',1)[0]
        selected=json.loads((self.root/f'{family}-final-selection.json').read_text())
        initial=Path(selected['model'])
        baseline=self.score(initial.stem)
        result=self.score(f'{key}-{step}')
        level=ONLINE.index(step)
        previous=baseline if not level else self.score(f'{key}-{ONLINE[level-1]}')
        if level+1==len(ONLINE) or result['terminal_rate']<=previous['terminal_rate'] or                 result['drops']/result['n']>previous['drops']/previous['n']+.05:
            scored={0:baseline['terminal_rate']}
            scored.update({count:self.score(f'{key}-{count}')['terminal_rate'] for count in ONLINE[:level+1]})
            best=max(scored,key=scored.get)
            model=initial if best==0 else self.ppo_root(key,best)/'student.pt'
            self.report(f'{key}-selection',dict(development_terminal_by_update=scored,selected_update=best,model=str(model)))
            self.evaluate(key+'-test',model,bank='student-test',shards=4)
            return
        next_step=ONLINE[level+1]
        source=self.ppo_root(key,step)/f'update-{step:05d}.pt'
        options=('--critic-calibration',25) if key.endswith('critic-first') else ()
        # Select continuation only after observing improved autonomous development success.
        jid=self.submit(f'{key}-{next_step}', '--time=08:00:00',TRAIN,'asymmetric',
                        '--current-stock-teacher','--teacher',TEACHER,'--student',initial,
                        '--output',self.ppo_root(key,next_step),'--geometry','stock','--updates',
                        next_step,'--resume',source,*options)
        self.next('ppo-eval',[jid],key,next_step)

    def probes(self):
        self.submit('representation-probes',TRAIN,'probes','--data',self.root/'data',
                    '--models',self.root/'models','--output',self.root/'representation-probes.json')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('stage')
    p.add_argument('stage_args',nargs='*')
    args=p.parse_args()
    with (args.root/'pipeline.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        study = Study(args.root)
        fn = getattr(study,args.stage.replace('-','_'))
        params = [int(s) if s.isdecimal() else s for s in args.stage_args]
        fn(*params)
