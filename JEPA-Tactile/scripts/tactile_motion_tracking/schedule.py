"""Submit and advance the motion study from verified artifacts."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

RUN=Path('runs/tactile-motion-tracking-and-control')
SOURCE=Path('runs/tactile-tracking-followup')
SCRIPT='scripts/tactile_motion_tracking'
JOB=SCRIPT+'/job.sbatch'
GATE=SCRIPT+'/gate.sbatch'
CPU=SCRIPT+'/cpu.sbatch'
CHECKPOINTS={'old':str(Path('runs/spatial-tactile-online-distillation/online/O2/iter-00400.pt')),
             'new':str(SOURCE/'relative-encoding/quat/step-000191.pt')}


def read(path):
    return json.loads(path.read_text())


def save(path,data):
    payload=json.dumps(data,indent=2,allow_nan=False)+'\n'
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,prefix=path.name+'.',delete=False) as f:
        f.write(payload)
        tmp=Path(f.name)
    tmp.replace(path)


class Registry:
    def __init__(self):
        self.path=RUN/'jobs.json'
        self.jobs=read(self.path) if self.path.exists() else {}

    def submit(self,label,options,program,*params):
        if label in self.jobs:
            return self.jobs[label]['id']
        cmd=['sbatch','--parsable',*map(str,options),program,*map(str,params)]
        jid=subprocess.check_output(cmd,text=True).strip().split(';')[0]
        self.jobs[label]=dict(id=jid,command=cmd)
        save(self.path,self.jobs)
        print(label,jid,flush=True)
        return jid

    def gate(self,label,jobs,command,*args):
        return self.submit(label,['--dependency=afterany:'+':'.join(jobs)],GATE,command,*args)

    def matrix(self,label,entry,data,wall='00:30:00',nice=0,throttle=2):
        path=RUN/(label+'-matrix.json')
        save(path,data)
        return self.submit(label,[f'--array=0-{len(data)-1}%{throttle}','--time='+wall,
                          '--exclude=tron11,tron15','--nice='+str(nice)],JOB,entry,'--matrix',path)

    def relative(self):
        cases=[]
        for model,ckpt in CHECKPOINTS.items():
            if not Path(ckpt).exists():
                raise FileNotFoundError(ckpt)
            for label,panel,n,extra in [('mixed','distill',4,{}),('dense','world-y',8,{}),
                  ('half-turn','random-180',2,{}),('haar','haar',4,{}),
                  ('excursion','distill',4,dict(retention='10cm'))]:
                cases.extend(dict(checkpoint=ckpt,output=str(RUN/'relative'/f'{model}-{label}'),
                                  index=i,panel=panel,**extra) for i in range(n))
        qualified=self.matrix('relative-qualified','relative_panel.py',cases)
        self.gate('relative-qualified-gate',[qualified],'finish_relative')
        tests=[]
        for mode,magnitudes in [('bias',(1,2,3,5,7.5,10,15,20)),('independent',(1,3,5,10)),
                                ('drift',(2,5,10)),('jump',(30,90)),('latency',(1,2,4))]:
            tests.extend(dict(checkpoint=CHECKPOINTS['new'],output=str(RUN/'relative'/f'new-{mode}-{deg}'),
                              index=i,noise=mode,amount=deg) for deg in magnitudes for i in range(2))
        sensitivity=self.matrix('relative-sensitivity','relative_panel.py',tests,nice=300)
        self.gate('relative-sensitivity-gate',[sensitivity],'finish_sensitivity')

    def finish_sensitivity(self,attempt='0'):
        self.check_relative_matrix('relative-sensitivity','finish_sensitivity',attempt)

    def check_relative_matrix(self,label,advance,attempt):
        from results import snapshot
        specs=read(RUN/(label+'-matrix.json'))
        missing=[i for i,s in enumerate(specs) if not (Path(s['output'])/f"shard-{s['index']:03d}"/'complete.json').is_file()]
        if missing:
            self.retry_matrix(label,'relative_panel.py',missing,advance,attempt)
            return None
        result=snapshot(RUN)
        save(RUN/'results.json',result)
        return result['panels'][label]

    def finish_relative(self,attempt='0'):
        rows=self.check_relative_matrix('relative-qualified','finish_relative',attempt)
        if rows is None:
            return
        new=rows['new-mixed']['metrics']
        if new['terminal']/new['n']<.9:
            path=RUN/'relative-stabilization'/'smoke'
            jid=self.submit('relative-stabilization-smoke',['--time=00:30:00','--exclude=tron11,tron15'],JOB,
                     'adapt_dagger.py','--oracle-local','--envs',256,'--iterations',4,'--out',path)
            self.gate('relative-stabilization-smoke-gate',[jid],'rel_stabilization_fit')

    def rel_stabilization_fit(self,smoke='smoke'):
        path=RUN/'relative-stabilization'
        if not (path/smoke/'complete.json').exists() and smoke=='smoke':
            retry='smoke-replay-exact'
            jid=self.submit('relative-stabilization-replay-smoke',['--time=00:30:00','--exclude=tron11,tron15'],JOB,
                        'adapt_dagger.py','--oracle-local','--envs',256,'--iterations',4,'--out',path/retry)
            self.gate('relative-stabilization-replay-smoke-gate',[jid],'rel_stabilization_fit',retry)
            return
        if not (path/smoke/'complete.json').exists():
            raise RuntimeError('R87 local stabilization DAgger compatibility smoke did not complete')
        full=path/'10M'
        jid=self.submit('relative-stabilization-10M',['--time=05:00:00','--exclude=tron11,tron15'],JOB,
                        'adapt_dagger.py','--oracle-local','--envs',2048,'--iterations',77,'--out',full)
        self.gate('relative-stabilization-10M-gate',[jid],'rel_stabilization_eval')

    def rel_stabilization_eval(self):
        ckpt=RUN/'relative-stabilization'/'10M'/'iter-00077.pt'
        if not ckpt.exists():
            raise RuntimeError('R87 stabilization checkpoint missing')
        rows=[dict(checkpoint=str(ckpt),output=str(RUN/'relative'/f'stabilized-{label}'),index=i,panel=panel)
              for label,panel,count in [('mixed','distill',4),('half-turn','random-180',2)] for i in range(count)]
        self.matrix('relative-stabilized','relative_panel.py',rows,nice=70)

    def finite_pilot(self):
        report=read(RUN/'replay-pilot-matched-30hz.json')['tracking']
        if report['learned']['progress_drift']['mean']>=report['constant-speed']['progress_drift']['mean']:
            raise RuntimeError('Pilot does not justify exploratory signed-progress stopping')
        ckpt=RUN/'motion'/'pilot'/'retrospective-spatial'/'best.pt'
        methods=[('pilot-fixed-time','STOP0',None),('pilot-learned-progress','F-progress',str(ckpt)),
                 ('pilot-oracle-angle','STOP1',None)]
        rows=[dict(root=str(RUN/'motor'),name=name,task='stop',method=method,motion_estimator=motion,
                   n=64,shard=i) for name,method,motion in methods for i in range(2)]
        jid=self.matrix('autonomous-finite-pilot','motor_eval.py',rows,nice=70)
        self.gate('autonomous-finite-pilot-gate',[jid],'finish_motor_panel','autonomous-finite-pilot')

    def motors(self):
        root=str(RUN/'motor')
        rows=[dict(root=root,name=f'ST0-{k}-{v}',task=k,speed=v,n=64,shard=i)
              for k in ('fixed','brake') for v in (0,15,30,60,90,120) for i in range(2)]
        j=self.matrix('speed-ST0','motor_eval.py',rows,nice=150)
        self.gate('speed-ST0-gate',[j],'speed_screen','ST0')
        rows=[dict(root=root,name=f'CT0-axis-{direction}',task='axis',axis=direction,n=64,shard=i)
              for direction in ('x','y','z','oblique','random') for i in range(2)]
        j=self.matrix('principal-axis-teacher','motor_eval.py',rows,nice=200)
        self.gate('principal-axis-gate',[j],'qualify_axes')
        stops=[dict(root=root,name=k,task='stop',method=k,shard=i)
               for k in ('STOP0','STOP1','STOP2','STOP5','STOP6') for i in range(4)]
        jid=self.matrix('oracle-stopping','motor_eval.py',stops,nice=200)
        self.gate('oracle-stopping-gate',[jid],'finish_motor_panel','oracle-stopping')

    def finish_motor_panel(self,label,attempt='0'):
        from results import snapshot
        _,missing=self.motor_results(label)
        if missing:
            self.retry_matrix(label,'motor_eval.py',missing,'finish_motor_panel',attempt,label)
            return
        report=snapshot(RUN)
        save(RUN/(label+'-summary.json'),report['panels'][label])
        save(RUN/'results.json',report)
        if label=='autonomous-finite-pilot':
            self.stopping_counterfactual()

    def stopping_counterfactual(self):
        summary=RUN/'autonomous-finite-pilot-summary.json'
        if not summary.exists():
            raise RuntimeError('Signed-progress passive stopping panel has not completed')
        panel=read(summary)
        if panel['pilot-learned-progress']['metrics']['terminal']>panel['pilot-fixed-time']['metrics']['terminal']:
            return
        prior=RUN/'motion'/'pilot'/'retrospective-spatial'/'best.pt'
        cases=[('handoff-oracle','STOP6',None),('handoff-progress','F-progress-oracle-stabilize',str(prior))]
        rows=[dict(root=str(RUN/'motor'),name=name,task='stop',method=method,motion_estimator=motion,
                   n=64,shard=i) for name,method,motion in cases for i in range(2)]
        jid=self.matrix('autonomous-finite-handoff-diagnostic','motor_eval.py',rows,nice=150)
        self.gate('autonomous-finite-handoff-gate',[jid],'finish_motor_panel','autonomous-finite-handoff-diagnostic')

    def reproduce(self):
        jobs=[]
        for sensor in ('CT0','F0','F1','F6'):
            out=RUN/'reproduce'/sensor
            if sensor=='CT0':
                args=('../tactile_tracking_followup/continuous.py','--output',out)
            else:
                checkpoint=SOURCE/'continuous'/f'student-{sensor}'/'iter-00382.pt'
                args=('../tactile_tracking_followup/continuous_student.py','--output',out,'--sensor',sensor,
                      '--evaluate',checkpoint,'--envs',64)
            jobs.append(self.submit('reproduce-'+sensor,['--array=0-3%2','--exclude=tron11,tron15','--time=00:20:00'],JOB,*args))
        self.gate('reproduction-gate',jobs,'after_reproduction')

    def after_reproduction(self):
        report={}
        for kind in ('CT0','F0','F1','F6'):
            base=RUN/'reproduce'/kind
            rows=[r for f in base.glob('shard-*/complete.json') for r in read(f)['episodes']]
            if len(rows)!=256:
                raise RuntimeError(f'{kind} reproduction has {len(rows)}/256 trials')
            if sum(x['complete_revolutions']>=1 for x in rows)<200 or sum(x['retained'] for x in rows)<200:
                raise RuntimeError(f'{kind} did not reproduce continuous manipulation')
            report[kind]=dict(episodes=len(rows),revolution=sum(x['complete_revolutions']>=1 for x in rows),
                              retained=sum(x['retained'] for x in rows),mean_net_deg=sum(x['net_deg'] for x in rows)/len(rows))
        save(RUN/'reproduction-summary.json',report)
        rows=[dict(source=source,shard=i,envs=32,ticks=600,physics=source=='F6' and i==1,
                   output=str(RUN/'corpus-pilot')) for source in ('CT0','F0','F1','F6') for i in range(2)]
        j=self.matrix('corpus-pilot','collect.py',rows,wall='00:45:00')
        self.gate('corpus-pilot-gate',[j],'validate_pilot')

    def validate_pilot(self,attempt='0'):
        import numpy as np
        label='corpus-pilot'
        rows=read(RUN/(label+'-matrix.json'))
        paths=[Path(x['output'])/x['source']/f"shard-{x['shard']:03d}" for x in rows]
        missing=[i for i,p in enumerate(paths) if not (p/'complete.json').is_file()]
        if missing:
            self.retry_matrix(label,'collect.py',missing,'validate_pilot',attempt,wall='00:45:00')
            return
        summaries=[]
        for p,row in zip(paths,rows,strict=True):
            report=read(p/'complete.json')
            with np.load(p/'observations.npz') as obs, np.load(p/'supervision.npz') as truth:
                active=obs['active']
                if (obs['common'].shape!=(600,32,68) or not np.array_equal(active,truth['active'])
                    or not (np.diff(obs['physics_tick'])==4).all()
                    or not (np.diff(active.astype(np.int8),axis=0)<=0).all()
                    or not obs['F2'][active].any()):
                    raise RuntimeError(f'Observation or timing contract did not pass in {p}')
            if report['correct_axis_revolution']<20 or report['retained']<20:
                raise RuntimeError(f'Pilot lacks continuous, retained manipulation in {p}')
            if row['physics'] and (report['substep_count']!=2400 or report['substep_alignment_max_deg']>.05):
                raise RuntimeError(f'Physics capture did not align in {p}')
            report['bytes']=sum(x.stat().st_size for x in p.glob('*.npz'))
            summaries.append(report)
        regular=[x['bytes']/x['n'] for x in summaries if not x['substep_count']]
        ratio=max(regular)*1.25
        free=shutil.disk_usage(RUN).free
        capacity=int((free-2*1024**3)/ratio)
        desired=min(3000,50*(capacity//50))
        save(RUN/'pilot-summary.json',dict(shards=summaries,episodes=256,
             estimated_bytes_per_episode=ratio,available_bytes=free,planned_full_episodes=desired))
        if desired<1000:
            raise RuntimeError(f'Pilot passed, available disk supports {desired} full episodes with operational reserve')
        weights=dict(CT0=8,F0=8,F1=10,F6=20,recovery=8,controlled=6)
        full=[dict(source=source,shard=100+i,envs=50,ticks=600,physics=False,
              output=str(RUN/'corpus-full')) for source,total in weights.items()
              for i in range(round(total*desired/3000))]
        jid=self.matrix('corpus-full','collect.py',full,wall='00:50:00',nice=50,throttle=3)
        self.gate('corpus-full-gate',[jid],'validate_full')
        self.motion_fit('pilot')

    def motor_results(self,label):
        matrix=read(RUN/(label+'-matrix.json'))
        panels={}
        missing=[]
        for i,spec in enumerate(matrix):
            path=Path(spec['root'])/spec['name']/f"shard-{spec['shard']:03d}"/'complete.json'
            if path.is_file():
                panels.setdefault(spec['name'],[]).extend(read(path)['episodes'])
            else:
                missing.append(i)
        return panels,missing

    def speed_screen(self,teacher,attempt='0'):
        import numpy as np
        label='speed-'+teacher
        panels,missing=self.motor_results(label)
        if missing:
            self.retry_matrix(label,'motor_eval.py',missing,'speed_screen',attempt,teacher)
            return
        table={}
        for name,rows in panels.items():
            target=int(name.rsplit('-',1)[-1])
            brake='-brake-' in name
            retain=np.mean([r['retained'] for r in rows])
            mae=np.mean([r['speed_mae_deg_s'] for r in rows])
            bias=np.mean([r['speed_steady_deg_s'] for r in rows])-(0 if brake else target)
            displacement=[abs(r['brake_displacement_deg']) for r in rows if r['brake_displacement_deg'] is not None]
            passed=retain>=.90 and mae<=max(15.,.25*target) and abs(bias)<=max(8.,.2*target)
            if brake:
                passed=passed and len(displacement)>=.90*len(rows) and np.median(displacement)<=15.
            table[name]=dict(n=len(rows),retention=float(retain),speed_mae=float(mae),steady_bias=float(bias),
                             brake_distance=float(np.median(displacement)) if displacement else None,passed=bool(passed))
        qualified=all(r['passed'] for r in table.values())
        save(RUN/(label+'-summary.json'),dict(qualified=qualified,cases=table,
             requirements=dict(retention=.90,steady_bias_floor_deg_s=8,speed_mae_floor_deg_s=15,max_brake_deg=15)))
        if qualified:
            self.staged_speed_students(teacher)
            axis=RUN/'principal-axis-teacher-summary.json'
            if teacher=='ST1' and axis.exists() and not read(axis)['qualified']:
                self.stage_axis_teacher()
        elif teacher=='ST0':
            self.start_st1_smoke()

    def start_st1_smoke(self):
        panels,_=self.motor_results('speed-ST0')
        matches=panels.get('ST0-fixed-120',[])
        if len(matches)!=128 or sum(r['speed_mae_deg_s'] for r in matches)/128<=30.:
            raise RuntimeError('Both ST0 fixed 120 deg/s shards must establish velocity-tracking failure')
        jid=self.submit('ST1-compatibility-smoke',['--time=00:25:00','--exclude=tron11,tron15','--nice=10'],JOB,'speed_train.py',
             '--output',RUN/'speed-teacher'/'smoke','--iterations',4,'--envs',256)
        self.gate('ST1-compatibility-gate',[jid],'start_st1')

    def start_st1(self):
        path=RUN/'speed-teacher'/'smoke'
        if not (path/'complete.json').exists():
            raise RuntimeError('ST1 compatibility / four-update PPO smoke failed')
        if read(path/'warm-start.json').get('initial_action_noise_std')!=.18:
            corrected=RUN/'speed-teacher'/'smoke-controlled-noise'
            jid=self.submit('ST1-controlled-noise-smoke',['--time=00:25:00','--exclude=tron11,tron15'],JOB,'speed_train.py',
                            '--output',corrected,'--iterations',4,'--envs',256)
            self.gate('ST1-controlled-noise-smoke-gate',[jid],'start_supported_st1')
            return
        self.start_supported_st1('smoke')

    def start_supported_st1(self,smoke='smoke-controlled-noise'):
        check=RUN/'speed-teacher'/smoke
        finished=(check/'complete.json').is_file() and (check/'warm-start.json').is_file()
        if not finished and smoke=='smoke-controlled-noise':
            retry='smoke-controlled-noise-retry'
            jid=self.submit('ST1-controlled-noise-retry',['--time=00:25:00','--exclude=tron11,tron15'],JOB,'speed_train.py',
                            '--output',RUN/'speed-teacher'/retry,'--iterations',4,'--envs',256)
            if 'ST1-25M' in self.jobs:
                job=self.jobs['ST1-25M']['id']
                subprocess.run(['scontrol','update','JobId='+job,'Dependency=afterok:'+jid],check=True)
            self.gate('ST1-controlled-noise-retry-gate',[jid],'start_supported_st1',retry)
            return
        if not finished or read(check/'warm-start.json')['initial_action_noise_std']!=.18:
            raise RuntimeError('Controlled exploration velocity-teacher smoke did not pass')
        path=RUN/'speed-teacher'/'ST1-25M'
        jid=self.submit('ST1-25M',['--time=06:00:00','--exclude=tron11,tron15'],JOB,'speed_train.py',
             '--output',path,'--iterations',382,'--envs',4096)
        self.gate('ST1-25M-gate',[jid],'eval_st1')

    def eval_st1(self):
        checkpoint=RUN/'speed-teacher'/'ST1-25M'/'teacher.pt'
        if not checkpoint.is_file():
            raise RuntimeError('ST1 25M checkpoint missing')
        rows=[dict(root=str(RUN/'motor'),name=f'ST1-{k}-{v}',task=k,speed=v,n=64,shard=i,teacher=str(checkpoint))
              for k in ('fixed','brake') for v in (0,15,30,60,90,120) for i in range(2)]
        jid=self.matrix('speed-ST1','motor_eval.py',rows,nice=50)
        self.gate('speed-ST1-gate',[jid],'speed_screen','ST1')

    def qualify_axes(self,attempt='0'):
        import numpy as np
        label='principal-axis-teacher'
        panels,missing=self.motor_results(label)
        if missing:
            self.retry_matrix(label,'motor_eval.py',missing,'qualify_axes',attempt)
            return
        table={}
        for name,rows in panels.items():
            # X/Y/Z and oblique balanced panels are scored independently in each direction.
            subsets={'all':rows} if name.endswith('random') else {'positive':rows[::2],'negative':rows[1::2]}
            table[name]={}
            for direction,subset in subsets.items():
                retained=np.mean([r['retained'] for r in subset])
                rev=np.mean([r['signed_deg']>=360. for r in subset])
                off=np.mean([r['off_axis_deg_s'] for r in subset])
                table[name][direction]=dict(n=len(subset),retained=float(retained),revolution=float(rev),
                     median_net_deg=float(np.median([r['signed_deg'] for r in subset])),off_axis_deg_s=float(off),
                     passed=bool(retained>=.85 and rev>=.85 and off<=120.))
        qualified=all(d['passed'] for row in table.values() for d in row.values())
        save(RUN/(label+'-summary.json'),dict(qualified=qualified,cases=table))
        if qualified:
            self.staged_axis_student()
        elif (RUN/'speed-ST1-summary.json').exists() and read(RUN/'speed-ST1-summary.json')['qualified']:
            self.stage_axis_teacher()

    def stage_axis_teacher(self):
        path=RUN/'speed-teacher'/'ST1-25M'/'teacher.pt'
        if not path.is_file():
            raise RuntimeError('Arbitrary-axis teacher requires a qualified speed teacher checkpoint')
        output=RUN/'axis-teacher'/'25M'
        jid=self.submit('axis-teacher-25M',['--time=06:00:00','--exclude=tron11,tron15'],JOB,
                 'speed_train.py','--output',output,'--resume',path,'--arbitrary-axis','--envs',4096,'--iterations',382)
        self.gate('axis-teacher-25M-gate',[jid],'estimate_axis_teacher')

    def estimate_axis_teacher(self):
        path=RUN/'axis-teacher'/'25M'/'teacher.pt'
        if not path.exists():
            raise RuntimeError('25M arbitrary-axis teacher checkpoint missing')
        rows=[dict(root=str(RUN/'motor'),name='ST1-axis-'+axis,task='axis',axis=axis,n=64,shard=i,teacher=str(path))
              for axis in ('x','y','z','oblique','random') for i in range(2)]
        jid=self.matrix('axis-teacher-eval','motor_eval.py',rows,nice=90)
        self.gate('axis-teacher-eval-gate',[jid],'qualified_axis_teacher')

    def qualified_axis_teacher(self,attempt='0'):
        panels,missing=self.motor_results('axis-teacher-eval')
        if missing:
            self.retry_matrix('axis-teacher-eval','motor_eval.py',missing,'qualified_axis_teacher',attempt)
            return
        out={}
        for k,rows in panels.items():
            retained=sum(r['retained'] for r in rows)/len(rows)
            revolution=sum(r['signed_deg']>=360 for r in rows)/len(rows)
            off_axis=sum(r['off_axis_deg_s'] for r in rows)/len(rows)
            out[k]=dict(n=len(rows),retention=retained,revolution=revolution,off_axis_deg_s=off_axis,
                        passed=retained>=.85 and revolution>=.85 and off_axis<=120)
        qualified=all(r['passed'] for r in out.values())
        save(RUN/'axis-teacher-qualified.json',dict(qualified=qualified,cases=out))
        if qualified:
            self.staged_axis_student(str(RUN/'axis-teacher'/'25M'/'teacher.pt'))

    def validate_full(self,attempt='0'):
        from collections import Counter
        import numpy as np
        label='corpus-full'
        rows=read(RUN/(label+'-matrix.json'))
        paths=[Path(x['output'])/x['source']/f"shard-{x['shard']:03d}" for x in rows]
        missing=[i for i,p in enumerate(paths) if not (p/'complete.json').is_file()]
        if missing:
            self.retry_matrix(label,'collect.py',missing,'validate_full',attempt,wall='00:50:00')
            return
        reports=[read(p/'complete.json') for p in paths]
        ids=[k for r in reports for k in r['reset_ids']]
        if len(ids)!=len(set(ids)) or len(ids)<1000:
            raise RuntimeError('Full corpus has duplicate resets or insufficient episodes')
        count=Counter()
        for p,r,spec in zip(paths,reports,rows,strict=True):
            if len(r['reset_ids'])!=spec['envs'] or r['negative_pairs']<=0 or not r['active_decisions']:
                raise RuntimeError(f'Invalid contact or episode inventory in {p}')
            with np.load(p/'observations.npz') as obs,np.load(p/'supervision.npz') as truth:
                if (obs['action'].shape!=(spec['ticks'],spec['envs'],16) or obs['common'].shape[-1]!=68
                    or not np.array_equal(obs['active'],truth['active']) or not (np.diff(obs['physics_tick'])==4).all()):
                    raise RuntimeError(f'Invalid published timeline in {p}')
            count[spec['source']]+=r['n']
        save(RUN/'corpus-summary.json',dict(episodes=len(ids),shards=reports,
             active_decisions=sum(r['active_decisions'] for r in reports),episode_source_counts=dict(count)))
        self.motion_fit('full')

    def staged_speed_students(self,teacher):
        expert=None if teacher=='ST0' else str(RUN/'speed-teacher'/'ST1-25M'/'teacher.pt')
        variants=[('V0','F0',True,None),('V1','F1',True,None),('V2','F6',True,None),('V2-random','F6',False,None)]
        motion=RUN/'motion'/'full'/'retrospective-spatial'/'best.pt'
        if motion.exists():
            variants.append(('V3','F6',True,str(motion)))
        rows=[dict(name=kind,sensor=sensor,warm=warm,motion=prior,teacher=expert,
                   out=str(RUN/'speed-students'/kind),iterations=382) for kind,sensor,warm,prior in variants]
        jid=self.matrix('speed-students','speed_dagger.py',rows,wall='08:00:00',nice=55)
        self.gate('speed-students-gate',[jid],'validate_speed_students')

    def validate_speed_students(self):
        matrix=read(RUN/'speed-students-matrix.json')
        variants=[]
        for s in matrix:
            for step in (77,191,382):
                path=Path(s['out'])/f'iter-{step:05d}.pt'
                if not path.is_file():
                    continue
                for case,speed in [('fixed',0),('fixed',15),('fixed',60),('fixed',120),('brake',60),('brake',120)]:
                    variants.append(dict(root=str(RUN/'motor'),name=f"{s['name']}-{step}-{case}-{speed}",task=case,
                          speed=speed,shard=0,n=64,speed_student=str(path),sensor=s['sensor'],motion_estimator=s['motion']))
        if not variants:
            raise RuntimeError('No speed students at any evaluation checkpoint')
        jid=self.matrix('speed-student-eval','motor_eval.py',variants,nice=180)
        self.gate('speed-student-eval-gate',[jid],'qualify_speed_student')

    def qualify_speed_student(self):
        panels,missing=self.motor_results('speed-student-eval')
        if missing:
            raise RuntimeError(f'Unverified speed-student evaluation shards {missing}')
        table={}
        for name,rows in panels.items():
            variant,case,target=name.rsplit('-',2)
            score=table.setdefault(variant,{'cases':{},'pass':True})
            mae=sum(r['speed_mae_deg_s'] for r in rows)/len(rows)
            retained=sum(r['retained'] for r in rows)/len(rows)
            score['cases'][case+'-'+target]=dict(mae=mae,retained=retained)
            score['pass'] &= mae<max(16.,int(target)*.25) and retained>=.9
        save(RUN/'speed-student-eval-summary.json',table)
        viable=[(n,x) for n,x in table.items() if x['pass'] and n.startswith('V2-') and 'random' not in n]
        if not viable:
            return
        name,_=min(viable,key=lambda item:sum(r['mae'] for r in item[1]['cases'].values()))
        checkpoint=RUN/'speed-students'/'V2'/f"iter-{int(name.split('-')[-1]):05d}.pt"
        save(RUN/'speed-student-qualified.json',dict(checkpoint=str(checkpoint),case=name))
        rows=[dict(root=str(RUN/'motor'),name=method,task='stop',method=method,shard=i,
                   speed_student=str(checkpoint),sensor='F6') for method in ('STOP3','STOP4','F-command') for i in range(4)]
        jid=self.matrix('speed-student-stopping','motor_eval.py',rows,nice=80)
        self.gate('speed-student-stopping-gate',[jid],'finish_motor_panel','speed-student-stopping')
        self.integrated_speed_panel()

    def staged_axis_student(self,teacher=None):
        row=dict(out=str(RUN/'axis-students'/'A-axis-25M'),sensor='F6',warm=True,arbitrary=True,iterations=191,
                 teacher=teacher)
        jid=self.matrix('axis-student-25M','speed_dagger.py',[row],wall='05:00:00',nice=80)
        self.gate('axis-student-25M-gate',[jid],'evaluate_axis_student')

    def evaluate_axis_student(self):
        path=RUN/'axis-students'/'A-axis-25M'/'complete.json'
        if not path.is_file():
            raise RuntimeError('Arbitrary-axis warm student not saved')
        rows=[dict(root=str(RUN/'motor'),name='axis-student-'+axis,task='axis',axis=axis,n=64,shard=i,
                   speed_student=read(path)['checkpoint'],sensor='F6')
              for axis in ('x','y','z','oblique','random') for i in range(2)]
        rows.extend(dict(root=str(RUN/'motor'),name='axis-student-switching',task='axis-switch',axis='y',n=64,shard=i,
                         speed_student=read(path)['checkpoint'],sensor='F6') for i in range(2))
        jid=self.matrix('axis-student-eval','motor_eval.py',rows,nice=200)
        self.gate('axis-student-eval-gate',[jid],'finish_motor_panel','axis-student-eval')

    def retry_matrix(self,label,entry,missing,advance,attempt,*args,wall='00:35:00'):
        if int(attempt)>=1:
            save(RUN/(label+'-blocked.json'),dict(missing=missing,attempt=attempt))
            raise RuntimeError(f'Missing {label} shards {missing} after retry')
        jid=self.submit(label+'-retry',['--array='+','.join(map(str,missing))+'%2','--time='+wall,
                        '--exclude=tron11,tron15'],JOB,entry,'--matrix',RUN/(label+'-matrix.json'))
        self.gate(label+'-retry-gate',[jid],advance,*args,'1')

    def motion_fit(self,stage):
        ready=Path(SCRIPT)/'motion_fit.py'
        if not ready.exists():
            raise RuntimeError('Motion training entry point is missing')
        rows=[dict(data=str(RUN/f'corpus-{stage}'),out=str(RUN/'motion'/stage/f'{mode}-{features}'),
                   mode=mode,features=features,iterations=500 if stage=='pilot' else 5000,seed=6105)
              for mode in ('predictive','retrospective') for features in ('proprio','force','centroid','spatial')]
        if stage=='full':
            rows.extend(dict(data=str(RUN/'corpus-full'),out=str(RUN/'motion'/'full'/f'{mode}-{label}'),
                        mode=mode,features=field,iterations=5000,recurrent=recurrent,seed=6105)
                        for mode in ('predictive','retrospective') for label,field,recurrent in
                        (('mlp','proprio',False),('gait','gait',True)))
            rows.append(dict(data=str(RUN/'corpus-full'),out=str(RUN/'motion'/'full'/'retrospective-zero-centroid'),
                        mode='retrospective',features='zero-centroid',iterations=5000,seed=6105))
            for row in rows:
                row['velocity']=True
        jid=self.matrix('motion-'+stage,'motion_fit.py',rows,wall='03:00:00' if stage=='full' else '00:40:00',nice=45)
        self.gate('motion-'+stage+'-gate',[jid],'validate_motion',stage)

    def validate_motion(self,stage,attempt='0'):
        rows=read(RUN/(f'motion-{stage}-matrix.json'))
        paths=[Path(s['out'])/'complete.json' for s in rows]
        missing=[i for i,path in enumerate(paths) if not path.is_file()]
        if missing:
            self.retry_matrix('motion-'+stage,'motion_fit.py',missing,'validate_motion',attempt,stage,
                              wall='03:00:00' if stage=='full' else '00:40:00')
            return
        results={p.parent.name:read(p) for p in paths}
        save(RUN/f'motion-{stage}-summary.json',results)
        candidates=[]
        for key,r in results.items():
            if not key.startswith('retrospective'):
                continue
            actual=read(Path(r['spec']['out'])/f"update-{r['best_update']:06d}.json")['dev']
            one={k:x['all']['1']['rotation_deg'] for k,x in actual.items()}
            if one['learned']<min(one['zero'],one['command_average']):
                candidates.append((one['learned'],r['checkpoint']))
        ckpt=min(candidates)[1] if candidates else None
        data=RUN/f'corpus-{stage}'
        opts=['--checkpoint',ckpt] if ckpt else []
        jid=self.submit('tracking-'+stage,['--time=00:55:00'],CPU,'tracking_run.py','--data',data,'--limit',24,
                    '--out',RUN/f'tracking-{stage}-30hz.json','--with-dev',*opts)
        if stage=='full':
            self.gate('tracking-full-gate',[jid],'qualify_tracking',ckpt or 'none')
            self.representations()

    def qualify_tracking(self,checkpoint):
        path=RUN/'tracking-full-30hz.json'
        if not path.is_file():
            raise RuntimeError('Held-out autonomous tracking failed to complete')
        result=read(path)
        track=result['tracking']
        dev=result['development_tracking']
        best=min((x for x in dev if x!='persistence'),key=lambda x:dev[x]['full']['mean'])
        trained=checkpoint!='none' and 'learned' in track
        progress=trained and track['learned']['progress_drift']['mean']<track['constant-speed']['progress_drift']['mean']
        full=trained and best.startswith(('learned','hybrid')) and track[best]['full']['mean']<=12 and track[best]['wrong_identity_fraction']<=.05
        save(RUN/'tracking-gate-summary.json',dict(best=best,mean_full_deg=track[best]['full']['mean'],
             progress_eligible=progress,full_pose_eligible=full,checkpoint=checkpoint))
        if progress:
            methods=['F-progress']+(['F-pose','F-relative'] if full else [])
            rows=[dict(root=str(RUN/'motor'),name=m,task='stop',method=m,shard=i,motion_estimator=checkpoint,
                       tracker_variant=best,normal_sign=read(path)['normal_sign'])
                  for m in methods for i in range(4)]
            jid=self.matrix('autonomous-finite','motor_eval.py',rows,nice=50)
            self.gate('autonomous-finite-gate',[jid],'qualify_adaptation',checkpoint)
            self.integrated_speed_panel()

    def integrated_speed_panel(self):
        speed=RUN/'speed-student-qualified.json'
        pose=RUN/'tracking-gate-summary.json'
        if not speed.is_file() or not pose.is_file() or not read(pose)['progress_eligible']:
            return
        ckpt=read(pose)['checkpoint']
        sign=read(RUN/'tracking-full-30hz.json')['normal_sign']
        rows=[dict(root=str(RUN/'motor'),name=method,task='stop',method=method,shard=i,
                   tracker_variant='hybrid',normal_sign=sign,
                   motion_estimator=None if method=='F-contact-speed' else ckpt,
                   speed_student=read(speed)['checkpoint'],sensor='F6')
              for method in ('F-learned-speed','F-contact-speed','F-hybrid-speed') for i in range(4)]
        jid=self.matrix('autonomous-finite-speed','motor_eval.py',rows,nice=80)
        self.gate('autonomous-finite-speed-gate',[jid],'finish_motor_panel','autonomous-finite-speed')

    def representations(self):
        variants=['reconstruction','masked','observation','acted','shuffled','history']
        rows=[dict(data=str(RUN/'corpus-full'),out=str(RUN/'representations'/name),representation=name,
                   iterations=2000,seed=7161) for name in variants]
        jid=self.matrix('representation-pretrain','jepa_motion.py',rows,wall='02:00:00',nice=90)
        self.gate('representation-pretrain-gate',[jid],'representation_heads')

    def representation_heads(self,attempt='0'):
        base=read(RUN/'representation-pretrain-matrix.json')
        missing=[i for i,s in enumerate(base) if not (Path(s['out'])/'complete.json').is_file()]
        if missing:
            self.retry_matrix('representation-pretrain','jepa_motion.py',missing,'representation_heads',attempt,wall='02:00:00')
            return
        variants=[('J0-raw',None,False,False),('J1-projection',None,True,True),('J2-random',None,True,False)]
        names=dict(reconstruction='J3',masked='J4',observation='J5',acted='J6',shuffled='J6-shuffled',history='J7')
        for s in base:
            mode=s['representation']
            encoder=str(Path(s['out'])/'encoder.pt')
            variants.append((names[mode]+'-'+mode,encoder,True,False))
            if mode=='acted':
                variants.append(('J8-finetuned',encoder,True,True))
        rows=[dict(data=str(RUN/'corpus-full'),out=str(RUN/'representation-heads'/name),
                 mode='retrospective',features='spatial',iterations=5000,seed=6105,velocity=True,
                 projection=projection,tune_encoder=tune,encoder_checkpoint=path,history_encoder=name.startswith('J7-'))
                 for name,path,projection,tune in variants]
        jid=self.matrix('representation-heads','motion_fit.py',rows,wall='03:00:00',nice=100)
        self.gate('representation-heads-gate',[jid],'representation_replay')

    def representation_replay(self,attempt='0'):
        rows=read(RUN/'representation-heads-matrix.json')
        missing=[i for i,s in enumerate(rows) if not (Path(s['out'])/'complete.json').is_file()]
        if missing:
            self.retry_matrix('representation-heads','motion_fit.py',missing,'representation_replay',attempt,wall='03:00:00')
            return
        save(RUN/'representation-results.json',{Path(s['out']).name:read(Path(s['out'])/'complete.json') for s in rows})
        for s in rows:
            path=Path(s['out'])
            name=path.name
            self.submit('replay-'+name,['--time=00:55:00'],CPU,'tracking_run.py','--data',RUN/'corpus-full',
                        '--out',path/'tracker.json','--checkpoint',path/'best.pt','--limit',24)
        variants=[]
        for spec in rows:
            name=Path(spec['out']).name
            if name in ('J0-raw','J6-acted'):
                for fraction in (.01,.05,.1,.25,.5):
                    variants.append(dict(spec,train_fraction=fraction,
                         out=str(RUN/'label-efficiency'/name/f'{round(100*fraction)}pct')))
        self.matrix('representation-label-efficiency','motion_fit.py',variants,wall='02:30:00',nice=160)

    def qualify_adaptation(self,checkpoint):
        from collections import defaultdict
        base,missing=self.motor_results('oracle-stopping')
        estimated,missing_estimated=self.motor_results('autonomous-finite')
        if missing_estimated or missing:
            save(RUN/'adaptation-gate-summary.json',dict(eligible=False,reason='Incomplete paired stopping panels',
                 missing_baseline=missing,missing_estimated=missing_estimated))
            return
        summary={}
        for name,rows in (base|estimated).items():
            by=defaultdict(list)
            for r in rows:
                by[str(int(r['requested_deg']))].append(r)
            summary[name]=dict(n=len(rows),terminal=sum(r['terminal'] for r in rows),strict=sum(r['strict'] for r in rows),
                  retained=sum(r['retained'] for r in rows),angles={a:dict(n=len(item),terminal=sum(r['terminal'] for r in item))
                  for a,item in by.items()})
        eligible='F-pose' in summary and summary['F-pose']['terminal']>summary['STOP0']['terminal']+25
        save(RUN/'adaptation-gate-summary.json',dict(eligible=eligible,stopping=summary))
        if eligible:
            tracker=read(RUN/'tracking-gate-summary.json')['best']
            jid=self.submit('estimator-aware-dagger-smoke',['--time=00:35:00','--exclude=tron11,tron15'],JOB,
                        'adapt_dagger.py','--motion',checkpoint,'--tracker',tracker,'--envs',256,'--iterations',4,
                        '--out',RUN/'adaptation'/'A2-smoke')
            self.gate('estimator-aware-dagger-smoke-gate',[jid],'train_adaptation',checkpoint,tracker)

    def train_adaptation(self,motion,tracker):
        if not (RUN/'adaptation'/'A2-smoke'/'complete.json').is_file():
            raise RuntimeError('Estimator-aware DAgger compatibility smoke failed')
        output=RUN/'adaptation'/'A2-10M'
        jid=self.submit('estimator-aware-dagger-10M',['--time=06:00:00','--exclude=tron11,tron15'],JOB,
                        'adapt_dagger.py','--motion',motion,'--tracker',tracker,'--envs',2048,'--iterations',77,'--out',output)
        self.gate('estimator-aware-dagger-10M-gate',[jid],'eval_adaptation',motion,tracker)

    def eval_adaptation(self,motion,tracker):
        path=RUN/'adaptation'/'A2-10M'/'complete.json'
        if not path.exists():
            raise RuntimeError('10M adaptation checkpoint unavailable')
        rows=[dict(root=str(RUN/'motor'),name='A2-10M',task='stop',method='F-pose',shard=i,
                    motion_estimator=motion,tracker_variant=tracker,relative_checkpoint=read(path)['checkpoint'],
                    normal_sign=read(RUN/'tracking-full-30hz.json')['normal_sign']) for i in range(4)]
        jid=self.matrix('autonomous-finite-A2','motor_eval.py',rows,nice=80)
        self.gate('autonomous-finite-A2-gate',[jid],'ppo_adaptation',motion,tracker)

    def ppo_adaptation(self,motion,tracker):
        baseline,base_missing=self.motor_results('autonomous-finite')
        adapted,new_missing=self.motor_results('autonomous-finite-A2')
        if base_missing or new_missing:
            raise RuntimeError('Paired A1/A2 control evaluation is incomplete')
        a1=sum(r['terminal'] for r in baseline['F-pose'])
        a2=sum(r['terminal'] for r in adapted['A2-10M'])
        advance=a2 >= a1+15
        save(RUN/'adaptation'/'ppo-eligibility.json',dict(A1_terminal=a1,A2_terminal=a2,n=len(adapted['A2-10M']),eligible=advance))
        if advance:
            for name,opts in [('A3',['--noise','bias','--amount',5]),
                              ('A4',['--motion',motion,'--tracker',tracker]),
                              ('A5',['--motion',motion,'--tracker',tracker,'--uncertainty']),
                              ('A6',['--motion',motion,'--tracker',tracker,'--online-motion'])]:
                self.submit('estimator-aware-ppo-'+name+'-smoke',['--time=00:45:00','--exclude=tron11,tron15'],JOB,
                      'adapt_ppo.py','--output',RUN/'adaptation'/f'{name}-smoke',
                      '--envs',256,'--iterations',6,'--calibrate',1,*opts)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command')
    p.add_argument('args',nargs='*')
    a=p.parse_args()
    with (RUN/'jobs.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        getattr(Registry(),a.command)(*a.args)
