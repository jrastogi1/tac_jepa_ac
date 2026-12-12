"""Submit the spatial sensing research matrix and advance measured dependencies."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import statistics
import subprocess

RUN=Path('runs/spatial-tactile-online-distillation')
JOB='scripts/spatial_tactile/launch.sbatch'
GATE='scripts/spatial_tactile/gate.sbatch'
OLD=Path('runs/tactile-control-diagnostics-20261127')
SENSORS=[f'F{i}' for i in range(9)]


def read(path):
    return json.loads(path.read_text())


def save(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temp.replace(path)


class Queue:
    def __init__(self):
        self.registry=RUN/'jobs.json'
        self.jobs=read(self.registry) if self.registry.exists() else {}

    def submit(self,label,options,program,*args):
        if label in self.jobs:
            return self.jobs[label]['id']
        command=['sbatch','--parsable',*options,program,*map(str,args)]
        job=subprocess.check_output(command,text=True).strip().split(';')[0]
        self.jobs[label]=dict(id=job,command=command)
        save(self.registry,self.jobs)
        print(label,job,flush=True)
        return job

    def receipt(self,name):
        return (RUN/(name+'.job')).read_text().strip()

    def gate(self,label,dependencies,command,*args):
        return self.submit(label,['--dependency=afterany:'+':'.join(dependencies)],GATE,command,*args)

    def evaluate(self,label,checkpoint=None,kind='student',shards=2,dependency=None,*flags):
        opts=[f'--array=0-{shards-1}%2','--exclude=tron11']
        if dependency:
            opts+=['--dependency=afterok:'+dependency]
        extra=['--checkpoint',checkpoint] if checkpoint else []
        return self.submit('eval-'+label,opts,JOB,'eval.py','--output',RUN/'evaluations'/label,
                           '--kind',kind,*extra,*flags)

    def launch(self):
        self.gate('sensor-validation',[self.receipt('sensor-audit-retry')],'sensor')
        self.gate('aggregate-validation',[self.receipt('smoke-O0'),self.receipt('smoke-OD1')],'aggregate')
        for size in (32,16,8):
            path=RUN/'factor'/f'factor-{size}'/'best.pt'
            self.evaluate(f'factor-{size}',path,'factor',4,self.receipt(f'factor-{size}'))
        self.evaluate('oracle-teacher',None,'teacher',4)
        dependencies=[self.jobs['eval-'+name]['id'] for name in ('factor-32','factor-16','factor-8','oracle-teacher')]
        self.gate('factor-qualification',dependencies,'qualify_factor')

    def revalidate(self):
        self.gate('sensor-validation-repaired',[self.receipt('sensor-audit-retry')],'sensor')
        self.gate('aggregate-validation-repaired',[self.receipt('smoke-O0'),self.receipt('smoke-OD1')],'aggregate')
        panels={}
        for name in ('factor-32','factor-16','factor-8','oracle-teacher'):
            factor=name.startswith('factor')
            path=RUN/'factor'/name/'best.pt' if factor else None
            panels[name]=self.evaluate(name,path,'factor' if factor else 'teacher',4,
                                       self.receipt(name) if factor else None)
        self.gate('factor-qualification-repaired',list(panels.values()),'qualify_factor')

    def repair_evaluations(self):
        pending=[]
        for name in ('factor-32','factor-16','factor-8','oracle-teacher'):
            label='eval-'+name
            if len(self.rows(name))==512:
                continue
            missing=[i for i in range(4) if not (RUN/'evaluations'/name/f'shard-{i:03d}'/'complete.json').exists()]
            is_factor=name.startswith('factor')
            opts=['--array='+','.join(map(str,missing))+'%2','--exclude=tron11,tron15']
            flags=['--checkpoint',RUN/'factor'/name/'best.pt'] if is_factor else []
            if is_factor:
                opts+=['--dependency=afterok:'+self.receipt(name)]
            pending.append(self.submit(label+'-corrected',opts,JOB,'eval.py','--output',
                RUN/'evaluations'/name,'--kind','factor' if is_factor else 'teacher',*flags))
        if pending:
            self.gate('factor-qualification-corrected',pending,'qualify_factor')

    def sensor(self):
        report=RUN/'sensor-audit'/'fixed'/'shard-000'/'complete.json'
        if not report.exists():
            raise RuntimeError('Detailed contact audit must publish a real simulator result')
        data=read(report)
        if data['max_contact_count']==0 or data['spatial_force_error_N']>=1e-3:
            raise RuntimeError('Detailed contact data failed the force conservation check')
        # Compare full audit-configuration teacher effectiveness on the same seeded resets.
        a=self.evaluate('detailed-teacher',None,'teacher',4,None,'--audit-sensor')
        self.gate('teacher-sensor-comparison',[a,self.jobs.get('eval-oracle-teacher-corrected',self.jobs['eval-oracle-teacher'])['id']],'teacher_sensor_check')
        j=self.submit('spatial-throughput',['--exclude=tron11','--time=01:00:00'],JOB,
                      'dagger.py','--output',RUN/'smoke-OD5','--sensor','F6','--envs',2048,'--iterations',4,'--smoke')
        self.gate('spatial-validation',[j,self.receipt('smoke-O0')],'spatial',2048,0)

    def teacher_sensor_check(self):
        retries=[j for label in ('oracle-teacher','detailed-teacher') if (j:=self.retry_panel(label))]
        if retries:
            gate=self.gate('teacher-sensor-comparison-missing',retries,'teacher_sensor_check')
            if 'collect-6000' in self.jobs:
                job=self.jobs['collect-6000']['id']
                subprocess.run(['scontrol','update',f'JobId={job}',f'Dependency=afterok:{gate}'],check=True)
            return
        plain=self.rows('oracle-teacher')
        detailed=self.rows('detailed-teacher')
        if len(plain)!=512 or len(detailed)!=512:
            raise RuntimeError('Both matched teacher panels must publish 512 trials')
        delta=sum(r['terminal'] for r in detailed)-sum(r['terminal'] for r in plain)
        save(RUN/'teacher-sensor-comparison.json',dict(n=512,terminal_difference=delta))
        if delta < -25:
            raise RuntimeError('Detailed sensing materially changed teacher performance on matched trials')
        j=self.submit('collect-6000',['--array=0-59%2','--time=01:00:00','--exclude=tron11'],
                      JOB,'collect.py','--output',RUN/'data','--panel','mixed')
        self.gate('collection-validate',[j],'collection')

    def queue_collection(self):
        teacher_gate=self.jobs['teacher-sensor-comparison']['id']
        j=self.submit('collect-6000',['--array=0-59%2','--time=01:00:00','--exclude=tron11',
                                    '--dependency=afterok:'+teacher_gate],JOB,'collect.py',
                      '--output',RUN/'data','--panel','mixed')
        self.gate('collection-validate',[j],'collection')

    def collection(self):
        root=RUN/'data'
        missing=[]
        for i in range(60):
            panel,start=next((p,s) for p,s in (('recovery',50),('explore',40),('successive',30),('fixed',0)) if i>=s)
            if not (root/panel/f'shard-{i-start:03d}'/'complete.json').exists():
                missing.append(i)
        if missing:
            if 'collect-retry' in self.jobs:
                raise RuntimeError(f'Missing matched data shards after retry {missing}')
            j=self.submit('collect-retry',['--array='+','.join(map(str,missing))+'%2','--exclude=tron11,tron15',
                                          '--time=01:00:00'],JOB,'collect.py','--output',root,'--panel','mixed')
            self.gate('collect-retry-validation',[j],'collection')
            return
        files=list(root.glob('*/shard-*/complete.json'))
        save(RUN/'dataset.json',dict(shards=len(files),episodes=sum(read(p)['lanes'] for p in files),
                                     recorded_active_decisions=sum(read(p)['steps'] for p in files)))
        self.submit('site-placement',[],GATE,'rank_sites')
        if (RUN/'qualified-factor.json').exists():
            self.latent_warmstart(read(RUN/'qualified-factor.json')['checkpoint'])
        jobs=[]
        for sensor in SENSORS:
            kinds=('constant','instant','persistent','recursive') if sensor in ('F0','F1','F6') else ('persistent',)
            for arch in kinds:
                name=f'estimate-{sensor}-{arch}'
                jobs.append(self.submit(name,['--time=20:00:00'],JOB,'estimate.py','--data',root,
                                        '--sensor',sensor,'--arch',arch,'--output',RUN/'estimates'/f'{sensor}-{arch}'))
        self.gate('choose-sensor',jobs,'choose_sensor')
        for sensor in ('F1','F6'):
            tag=f'{sensor}-rotation6d'
            self.submit('estimate-'+tag,['--time=18:00:00'],JOB,'estimate.py','--data',root,
                        '--sensor',sensor,'--arch','rotation6d','--output',RUN/'estimates'/tag)
            for tbptt in (32,128):
                tag=f'{sensor}-tbptt{tbptt}'
                self.submit('estimate-'+tag,['--time=18:00:00'],JOB,'estimate.py','--data',root,
                            '--sensor',sensor,'--tbptt',tbptt,'--output',RUN/'estimates'/tag)

    def rank_sites(self):
        path=RUN/'site-selection.json'
        subprocess.run(['.venv/bin/python','scripts/spatial_tactile/placement.py','--data',str(RUN/'data'),
                        '--output',str(path)],check=True)
        plan=read(RUN/'spatial-throughput.json')
        for sensor in ('FS10','FS50','FU50'):
            self.submit('estimate-'+sensor,['--time=18:00:00'],JOB,'estimate.py','--data',RUN/'data',
                        '--sensor',sensor,'--output',RUN/'estimates'/(sensor+'-persistent'),'--site-selection',path)
            if sensor!='FS10':
                self.train('placement-'+sensor,200,sensor,plan['seconds_per_iteration']*1.5,plan['envs'],
                           args=('--site-selection',path))

    def speed(self,smoke):
        source=RUN/smoke
        result=read(source/'complete.json')
        rows=[json.loads(s) for s in (source/'training.jsonl').read_text().splitlines()][-3:]
        if result['teacher_interventions'] or result['optimizer_updates']!=80 or len(rows)!=3:
            raise RuntimeError(f'Invalid online correctness or throughput evidence at {source}')
        return statistics.median(r['iteration_seconds'] for r in rows)

    def train(self,name,endpoint,sensor,speed,envs=2048,previous=None,args=()):
        iterations=math.ceil(endpoint*2048/envs)
        start=math.ceil(previous[1]*2048/envs) if previous else 0
        hours=math.ceil((iterations-start)*speed*1.4/3600+.5)
        if hours>23:
            middle=(endpoint+previous[1])//2 if previous else endpoint//2
            if middle in (0,endpoint):
                raise RuntimeError(f'No feasible Slurm time slice for {name}')
            self.train(name+'-prefix',middle,sensor,speed,envs,previous,args)
            return self.train(name,endpoint,sensor,speed,envs,(name+'-prefix',middle),args)
        launch=['--time='+f'{hours:02d}:00:00','--exclude=tron11']
        resume=[]
        if previous:
            old=self.jobs[previous[0]]['id']
            launch+=['--dependency=afterok:'+old]
            resume=['--resume',RUN/'online'/previous[0]/f'iter-{start:05d}.pt']
        command=['--envs',envs,'--iterations',iterations,'--sensor',sensor,
                 '--output',RUN/'online'/name,*resume,*args]
        job=self.submit(name,launch,JOB,'dagger.py',*command)
        checkpoints=(50,100,200,400,800,1125,1500,2000)
        # A completion gate publishes every saved milestone in the segment.
        targets=[(t,math.ceil(t*2048/envs)) for t in checkpoints if start<math.ceil(t*2048/envs)<=iterations]
        if not any(i==iterations for _,i in targets):
            targets.append((endpoint,iterations))
        pairs=','.join(f'{a}:{b}' for a,b in targets)
        self.gate(name+'-milestones',[job],'milestones',name,pairs,'factor' if '--factor-adapter' in args else 'student')
        return job

    def milestones(self,name,pairs,kind):
        root=RUN/'online'/name
        for item in pairs.split(','):
            logical,actual=map(int,item.split(':'))
            checkpoint=root/f'iter-{actual:05d}.pt'
            if not checkpoint.exists():
                continue
            label=f'{name}-{logical}'
            flags=('--tolerance',20) if name.startswith('relaxed-') else ()
            j=self.evaluate(label,checkpoint,kind,4 if logical>=400 else 2,None,*flags)
            if logical in (400,1125,2000) and name.startswith('OD'):
                self.gate(label+'-performance',[j],'performance',label,str(checkpoint))
            if logical==400 and name=='O0':
                self.gate(label+'-performance',[j],'privileged_control',label)
            if logical==200 and name in ('OD1-first','OD5-first'):
                for prefix in (8,25,60,120):
                    recovery=f'{label}-recover-{prefix}'
                    rjob=self.evaluate(recovery,checkpoint,kind,2,None,'--recover-at',prefix)
                    if prefix==25 and name=='OD1-first':
                        self.gate('aggregate-recovery-check',[rjob],'recovery_check',recovery)
            if logical==800 and name.startswith('LD'):
                self.gate(label+'-latent-score',[j],'latent_score',name,label)

    def aggregate(self):
        self.speed('smoke-O0')
        speed=self.speed('smoke-OD1')
        self.train('OD0',200,'F0',speed)
        self.train('OD1-first',200,'F1',speed)
        self.train('OD1',400,'F1',speed,previous=('OD1-first',200))
        self.train('OD7',200,'F1',speed,args=('--objective','D1'))
        for i in range(5):
            args=('--oracle',f'O{i}')
            if i==4:
                args+=('--estimator',OLD/'estimators'/'E6'/'estimator.pt')
            if i==0:
                args+=('--loss','A0')
            sensor='F1' if i else 'F0'
            self.train(f'O{i}-first',200,sensor,speed,args=args)
            self.train(f'O{i}',400,sensor,speed,previous=(f'O{i}-first',200),args=args)
        self.train('O5',400,'F1',speed,previous=('OD1-first',200))

    def retry_raw_aggregate(self):
        if (RUN/'online'/'OD1-first'/'training.jsonl').exists():
            raise RuntimeError('The aggregate arm has a training log and requires checkpoint-aware recovery')
        if 'OD1-first-startup-failed' in self.jobs:
            return
        for name in ('OD1-first','OD1','O5'):
            if name!='OD1-first':
                old=self.jobs[name]['id']
                subprocess.run(['scancel',old],check=False)
            for key in (name,name+'-milestones'):
                self.jobs[key+'-startup-failed']=self.jobs.pop(key)
        save(self.registry,self.jobs)
        speed=self.speed('smoke-OD1')
        self.train('OD1-first',200,'F1',speed)
        self.train('OD1',400,'F1',speed,previous=('OD1-first',200))
        self.train('O5',400,'F1',speed,previous=('OD1-first',200))

    def spatial(self,envs,attempt):
        if not (RUN/'smoke-OD5'/'complete.json').is_file():
            name=f'spatial-throughput-{envs}-same-size-retry'
            if not (RUN/'smoke-OD5'/'training.jsonl').exists() and name not in self.jobs:
                j=self.submit(name,['--nodelist=tron21','--time=01:00:00'],JOB,'dagger.py',
                              '--output',RUN/'smoke-OD5','--sensor','F6','--envs',envs,'--iterations',4,'--smoke')
                self.gate(name+'-gate',[j],'spatial',envs,attempt+1)
                return
            if envs<=512:
                raise RuntimeError('No validated 64-decision detailed-sensor run at 2048, 1024 or 512 lanes')
            envs//=2
            source=RUN/'smoke-OD5'
            if (source/'training.jsonl').exists():
                source.rename(RUN/f'smoke-OD5-failed-at-{envs*2}')
            j=self.submit(f'spatial-throughput-{envs}',['--nodelist=tron21','--time=01:00:00'],JOB,
                          'dagger.py','--output',RUN/'smoke-OD5','--sensor','F6','--envs',envs,'--iterations',4,'--smoke')
            self.gate(f'spatial-validation-{envs}',[j],'spatial',envs,attempt+1)
            return
        self.speed('smoke-O0')
        speed=self.speed('smoke-OD5')
        save(RUN/'spatial-throughput.json',dict(envs=envs,rollout=64,seconds_per_iteration=speed,production_decisions=147456000))
        if envs!=2048:
            # Shared physical budgets; maintain the same per-rollout update rule.
            save(RUN/'spatial-budget-adaptation.json',dict(envs=envs,rollout=64,episodes_per_batch=envs,
                                                     iterations_at_147m=147456000//(envs*64)))
        for i,sensor in ((2,'F2'),(3,'F3'),(4,'F5'),(5,'F6')):
            self.train(f'OD{i}-first',200,sensor,speed,envs)
            if i>=4:
                self.train(f'OD{i}',400,sensor,speed,envs,previous=(f'OD{i}-first',200))
        self.train('O6',400,'F6',speed,envs,previous=('OD5-first',200))
        self.train('aggregate-capacity-control',200,'F1',speed,envs,args=('--matched-width',576))
        self.train('relaxed-F6-20deg',200,'F6',speed,envs,args=('--tolerance',20))

    def recovery_check(self,label):
        rows=self.rows(label)
        if len(rows)!=256:
            raise RuntimeError('Recovery check needs all 256 switch trials')
        survivors=[r for r in rows if r['alive_at_recovery_switch']]
        outcomes=dict(survived_switch=len(survivors),n=len(rows),teacher_terminal=sum(r['terminal'] for r in survivors))
        save(RUN/'learner-state-recovery.json',outcomes)
        if outcomes['teacher_terminal']<.5*len(rows):
            self.train('OD1-annealed-mix',200,'F1',self.speed('smoke-OD1'),args=('--mix',))

    def privileged_control(self,label):
        retry=self.retry_panel(label)
        if retry:
            self.gate(label+'-control-missing',[retry],'privileged_control',label)
            return
        rows=self.rows(label)
        if len(rows)!=512:
            raise RuntimeError('The full-privileged online comparison needs 512 published trials')
        result=dict(n=len(rows),terminal=sum(r['terminal'] for r in rows),strict=sum(r['strict'] for r in rows))
        save(RUN/'full-privileged-online-control.json',result)
        self.production()

    def choose_sensor(self):
        root=RUN/'estimates'
        measured=[(p,read(p)) for sensor in SENSORS
                  if (p:=root/f'{sensor}-persistent'/'complete.json').exists()]
        if len(measured)!=len(SENSORS):
            raise RuntimeError(f'Only {len(measured)} of {len(SENSORS)} matched sensor results published')
        winner=min((d for _,d in measured if d['sensor'] in ('F2','F3','F4','F5','F6','F7','F8')),
                   key=lambda d:d['validation']['mean_deg'])
        save(RUN/'sensor-selection.json',winner)
        benchmark=read(RUN/'spatial-throughput.json')
        self.train('OD6',200,winner['sensor'],benchmark['seconds_per_iteration'],benchmark['envs'],
                   args=('--objective','D1'))
        self.train('sensor-random-init',200,winner['sensor'],benchmark['seconds_per_iteration'],benchmark['envs'])
        self.train('sensor-estimator-init',200,winner['sensor'],benchmark['seconds_per_iteration'],benchmark['envs'],
                   args=('--state-initialize',winner['checkpoint']))
        path=RUN/'offline-initialization'/'action'
        j=self.submit('offline-action-initialize',['--time=10:00:00'],JOB,'preinitialize.py','--data',RUN/'data',
                      '--sensor',winner['sensor'],'--output',path)
        self.gate('online-action-initialize',[j],'warmstart',winner['sensor'],str(path))
        for tag,changes in (('increment',('--objective','D2')),('state',('--objective','D3')),
                            ('replay',('--replay','--hidden','recompute')),('raw-action',('--loss','A0')),
                            ('clipped-action',('--loss','A1'))):
            self.train('sensor-'+tag,200,winner['sensor'],benchmark['seconds_per_iteration'],benchmark['envs'],
                       args=changes)
        if not (RUN/'representation-selection.json').exists():
            conventional=[(p,read(p)) for p in RUN.glob('OD[145]-400-physical.json')]
            eligible=[(p,d) for p,d in conventional if d['hard_strict']>=10]
            if eligible:
                p,_=max(eligible,key=lambda item:(item[1]['terminal'],item[1]['hard_strict']))
                label=p.name.removesuffix('-physical.json')
                self.start_representation({'OD1':'F1','OD4':'F5','OD5':'F6'}[label.split('-')[0]],label)

    def warmstart(self,sensor,path):
        init=read(Path(path)/'complete.json')['checkpoint']
        plan=read(RUN/'spatial-throughput.json')
        self.train('sensor-offline-init',200,sensor,plan['seconds_per_iteration'],plan['envs'],args=('--initialize',init))

    def rows(self,label):
        return [r for p in (RUN/'evaluations'/label).glob('shard-*/complete.json') for r in read(p)['episodes']]

    def retry_panel(self,label,shards=4):
        missing=[i for i in range(shards) if not (RUN/'evaluations'/label/f'shard-{i:03d}'/'complete.json').exists()]
        if not missing:
            return None
        key='eval-'+label
        retry=key+'-missing'
        if retry in self.jobs:
            raise RuntimeError(f'{label} has missing shards after a targeted retry: {missing}')
        previous=self.jobs.get(key+'-corrected',self.jobs[key])['command']
        args=previous[previous.index(JOB)+1:]
        return self.submit(retry,['--array='+','.join(map(str,missing))+'%2','--exclude=tron11,tron15'],JOB,*args)

    def qualify_factor(self):
        retries=[j for label in ('oracle-teacher','factor-8','factor-16','factor-32') if (j:=self.retry_panel(label))]
        if retries:
            self.gate('factor-qualification-missing',retries,'qualify_factor')
            return
        original=self.rows('oracle-teacher')
        if len(original)!=512:
            raise RuntimeError('Qualification requires the original teacher on all matched resets')
        for size in (8,16,32):
            rows=self.rows(f'factor-{size}')
            if self.factor_pass(rows,original):
                self.start_latent(RUN/'factor'/f'factor-{size}'/'best.pt')
                return
        if any(len(self.rows(f'factor-{size}'))!=512 for size in (8,16,32)):
            raise RuntimeError('Factorized teachers lack full physical qualification panels')
        speed=self.speed('smoke-OD1')
        args=('--oracle','O0','--loss','A0','--factor-adapter',RUN/'factor'/'factor-32'/'best.pt')
        job=self.train('factor-refine',400,'F0',speed,args=args)
        ev=self.evaluate('factor-refined',RUN/'online'/'factor-refine'/'iter-00400.pt','factor',4,job)
        self.gate('factor-refined-qualification',[ev],'qualify_refined')

    def factor_pass(self,rows,original):
        if len(rows)!=512:
            return False
        strict=sum(r['strict'] for r in rows)
        achieved=sum(r['terminal'] for r in rows)
        drops=sum(r['drop'] for r in rows)
        base_drops=sum(r['drop'] for r in original)
        hard=lambda rs:[r for r in rs if abs(r['requested_angle'])==180]
        hard_loss=sum(r['strict'] for r in hard(original))-sum(r['strict'] for r in hard(rows))
        return (achieved>=math.ceil(.9*512) and strict>=math.ceil(.95*512)
                and drops<=base_drops+16 and hard_loss<=max(1,math.floor(.1*len(hard(original)))))

    def qualify_refined(self):
        rows=self.rows('factor-refined')
        if self.factor_pass(rows,self.rows('oracle-teacher')):
            self.start_latent(RUN/'online'/'factor-refine'/'iter-00400.pt')
        else:
            if len(rows)!=512:
                raise RuntimeError('Privileged factorized policy needs a full qualification panel')
            path=RUN/'online'/'factor-refine'/'iter-00400.pt'
            j=self.submit('factor-ppo-check',['--time=00:30:00'],JOB,'factor_ppo.py',
                          '--checkpoint',path,'--output',RUN/'factor'/'ppo-check','--envs',128,'--iterations',4)
            self.gate('factor-ppo-production-gate',[j],'factor_ppo',str(path))

    def factor_ppo(self,checkpoint):
        if read(RUN/'factor'/'ppo-check'/'complete.json')['updates']!=4:
            raise RuntimeError('Factorized privileged PPO needs four verified updates')
        out=RUN/'factor'/'ppo-100m'
        j=self.submit('factor-ppo-100m',['--time=04:00:00'],JOB,'factor_ppo.py','--checkpoint',checkpoint,
                      '--output',out)
        ev=self.evaluate('factor-ppo-100m',out/'update-00763.pt','factor',4,j)
        self.gate('factor-ppo-qualification',[ev],'qualify_ppo')

    def qualify_ppo(self):
        if not self.factor_pass(self.rows('factor-ppo-100m'),self.rows('oracle-teacher')):
            raise RuntimeError('Factorized privileged PPO has not met latent-transfer qualification')
        self.start_latent(RUN/'factor'/'ppo-100m'/'update-00763.pt')

    def start_latent(self,path):
        save(RUN/'qualified-factor.json',dict(checkpoint=str(path)))
        speed=self.speed('smoke-OD1')
        for objective,motor,sensor in (('LD0','M0','F1'),('LD1','M0','F1'),('LD2','M0','F1'),('LD3','M0','F1'),
                                       ('LD1','M1','F1'),('LD1','M2','F1'),('LD1','M3','F1')):
            args=('--factor',path,'--latent-objective',objective,'--motor',motor)
            self.train(f'{objective}-{motor}-{sensor}',800,sensor,speed,args=args)
        if (RUN/'spatial-throughput.json').exists():
            plan=read(RUN/'spatial-throughput.json')
            self.train('LD1-M0-F6',800,'F6',plan['seconds_per_iteration'],plan['envs'],args=('--factor',path))
        for temporal in ('lstm','ar'):
            self.train(f'latent-{temporal}',200,'F1',speed,args=('--factor',path,'--temporal',temporal))
        if (RUN/'dataset.json').exists():
            self.latent_warmstart(path)

    def latent_warmstart(self,path):
        out=RUN/'offline-initialization'/'latent'
        j=self.submit('offline-latent-initialize',['--time=10:00:00'],JOB,'preinitialize.py','--data',RUN/'data',
                      '--sensor','F1','--factor',path,'--output',out)
        self.gate('online-latent-initialize',[j],'online_latent_warmstart',str(path),str(out))

    def online_latent_warmstart(self,factor,path):
        init=read(Path(path)/'complete.json')['checkpoint']
        self.train('latent-offline-init',800,'F1',self.speed('smoke-OD1'),
                   args=('--factor',factor,'--initialize',init))

    def latent_score(self,name,label):
        retry=self.retry_panel(label)
        if retry:
            self.gate(label+'-latent-missing',[retry],'latent_score',name,label)
            return
        rows=self.rows(label)
        if len(rows)!=512:
            raise RuntimeError(f'{label} requires 512 matched physical trials')
        save(RUN/(label+'-latent.json'),dict(terminal=sum(r['terminal'] for r in rows),
             strict=sum(r['strict'] for r in rows), coarse=sum(r['reach_30'] for r in rows),
             progress=statistics.mean(r['fraction_progress'] for r in rows)))
        measured=list(RUN.glob('LD*-800-latent.json'))
        if len(measured)<7:
            return
        key,d=max(((p.name.split('-800-')[0],read(p)) for p in measured),
                  key=lambda item: tuple(item[1][k] for k in ('terminal','strict','coarse','progress')))
        if d['strict']==0:
            return
        objective,motor,sensor=key.split('-')
        path=read(RUN/'qualified-factor.json')['checkpoint']
        plan=read(RUN/'spatial-throughput.json') if sensor!='F1' else None
        envs,speed=(plan['envs'],plan['seconds_per_iteration']) if plan else (2048,self.speed('smoke-OD1'))
        self.train(key+'-extended',1908,sensor,speed,envs,previous=(key,800),
                   args=('--factor',path,'--latent-objective',objective,'--motor',motor))

    def performance(self,label,checkpoint):
        retry=self.retry_panel(label)
        if retry:
            self.gate(label+'-performance-missing',[retry],'performance',label,checkpoint)
            return
        rows=self.rows(label)
        if len(rows)<512:
            raise RuntimeError(f'{label} has only {len(rows)} published trials')
        stats=dict(n=len(rows),hard_strict=sum(r['strict'] and abs(r['requested_angle'])>=30 for r in rows),
                   terminal=sum(r['terminal'] for r in rows),drops=sum(r['drop'] for r in rows),
                   coarse_30=sum(r['reach_30'] and abs(r['requested_angle'])>=60 for r in rows),
                   mean_progress=statistics.mean(r['fraction_progress'] for r in rows))
        save(RUN/(label+'-physical.json'),stats)
        if stats['hard_strict']>=10:
            for panel in ('random-180','haar','successive','world-y'):
                for ticks in (298,600):
                    self.evaluate(f'{label}-{panel}-{ticks}',checkpoint,'student',4,None,
                                  '--panel',panel,'--ticks',ticks,'--locked')
            name=label.split('-')[0]
            if not (RUN/'representation-selection.json').exists() and name in ('OD1','OD4','OD5'):
                self.start_representation({'OD1':'F1','OD4':'F5','OD5':'F6'}[name],label)
            if label.endswith('-1125'):
                for tag,flags in (('stock',()),('10cm',('--retention','10cm')),
                                  ('mass-low',('--mass-scale',.75)),('friction-low',('--friction-scale',.75)),
                                  ('dropout',('--dropout',.05)),('cuboid',('--geometry','target'))):
                    self.evaluate(f'{label}-{tag}',checkpoint,'student',4,None,'--locked',*flags)
        if label.endswith('-400'):
            self.production()
        if label.endswith('-1125'):
            name=label.split('-')[0]
            old=read(RUN/(name+'-400-physical.json'))
            improves=stats['terminal']>old['terminal'] or stats['hard_strict']>old['hard_strict'] or (
                stats['coarse_30']>old['coarse_30'] and stats['mean_progress']>old['mean_progress'])
            if improves and stats['drops']<=old['drops']+25:
                plan=read(RUN/'spatial-throughput.json')
                envs,speed=(2048,self.speed('smoke-OD1')) if name=='OD1' else (plan['envs'],plan['seconds_per_iteration'])
                self.train(name+'-extended',2000,{'OD1':'F1','OD4':'F5','OD5':'F6'}[name],speed,envs,
                           previous=(name+'-production',1125))
            if stats['hard_strict']>=10:
                plan=read(RUN/'spatial-throughput.json')
                envs,speed=(2048,self.speed('smoke-OD1')) if name=='OD1' else (plan['envs'],plan['seconds_per_iteration'])
                for seed in (5502,5503):
                    self.train(f'replicate-{name}-{seed}',1125,{'OD1':'F1','OD4':'F5','OD5':'F6'}[name],
                               speed,envs,args=('--seed',seed))

    def production(self):
        candidates=[(p.name,read(p)) for p in RUN.glob('OD[145]-400-physical.json')]
        control=RUN/'full-privileged-online-control.json'
        if len(candidates)!=3 or not control.exists():
            return
        full=read(control)
        if full['terminal']<.7*full['n']:
            raise RuntimeError('Full-privileged online DAgger fell below the 70% diagnostic threshold')
        spatial=max((k for k in candidates if not k[0].startswith('OD1')),
                    key=lambda pair:(pair[1]['terminal'],pair[1]['hard_strict'],pair[1]['mean_progress'],-pair[1]['drops']))
        plan=read(RUN/'spatial-throughput.json')
        selected=('OD1',spatial[0].split('-')[0])
        save(RUN/'production-selection.json',dict(selected=selected,development=dict(candidates)))
        for name in selected:
            f={'OD1':'F1','OD4':'F5','OD5':'F6'}[name]
            envs,speed=(2048,self.speed('smoke-OD1')) if name=='OD1' else (plan['envs'],plan['seconds_per_iteration'])
            self.train(name+'-production',1125,f,speed,envs,previous=(name,400))

    def start_representation(self,sensor,label):
        if not (RUN/'dataset.json').exists():
            return
        save(RUN/'representation-selection.json',dict(sensor=sensor,conventional_acquisition=label))
        jobs=[]
        for name,mode,horizons in [('reconstruction','reconstruction',[]),('observation','observation',[]),
                                    ('summary','summary',[]),('ordered','ordered',[]),('ordered-h1','ordered',['--horizons',1]),
                                    ('ordered-short','ordered',['--horizons',1,5,10])]:
            jobs.append(self.submit('representation-'+name,['--time=20:00:00'],JOB,'representation.py',
                                    '--output',RUN/'representation'/name,'--sensor',sensor,'--mode',mode,
                                    '--data',RUN/'data',*horizons))
        self.gate('representation-controls',jobs,'representation_controls',sensor)

    def representation_controls(self,sensor):
        plan=read(RUN/'spatial-throughput.json')
        envs,speed=(2048,self.speed('smoke-OD1')) if sensor=='F1' else (plan['envs'],plan['seconds_per_iteration'])
        arms=(('random','random',None),('learned','learned',None),('reconstruction','frozen','reconstruction'),
              ('observation','frozen','observation'),('ordered','frozen','ordered'),('ordered-finetune','finetune','ordered'))
        for name,mode,encoder in arms:
            flags=('--representation',mode)
            if encoder:
                path=RUN/'representation'/encoder/'encoder.pt'
                if not path.exists():
                    raise RuntimeError(f'Pretraining must publish {path}')
                flags+=('--encoder',path)
            self.train('representation-'+name+'-online',400,sensor,speed,envs,args=flags)
            factor=RUN/'qualified-factor.json'
            if factor.exists():
                self.train('representation-'+name+'-latent',400,sensor,speed,envs,
                           args=(*flags,'--factor',read(factor)['checkpoint']))
        for fraction in (.01,.05,.1,.25,.5,1.):
            for name in ('raw','ordered'):
                path=RUN/'representation'/'ordered'/'encoder.pt'
                args=('--encoder',path) if name=='ordered' else ()
                label=f'label-efficiency-{name}-{fraction}'
                self.submit(label,['--time=16:00:00'],JOB,'estimate.py','--data',RUN/'data',
                            '--sensor',sensor,'--fraction',fraction,'--steps',10000,
                            '--output',RUN/'label-efficiency'/label,*args)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command')
    p.add_argument('args',nargs='*')
    a=p.parse_args()
    with (RUN/'jobs.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        getattr(Queue(),a.command)(*[int(s) if s.isdecimal() else s for s in a.args])
