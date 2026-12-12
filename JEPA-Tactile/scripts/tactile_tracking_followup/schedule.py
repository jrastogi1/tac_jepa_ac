"""Idempotent job registry and measurement-driven follow-up gates."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess

RUN=Path('runs/tactile-tracking-followup')
SCRIPTS='scripts/tactile_tracking_followup'
JOB=SCRIPTS+'/job.sbatch'
GATE=SCRIPTS+'/gate.sbatch'
P0=Path('runs/tactile-control-diagnostics-20261127/clones/P1-raw-raw/best.pt')
O2=Path('runs/spatial-tactile-online-distillation/online/O2/iter-00400.pt')


def write(path,obj):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    temp.replace(path)


class Registry:
    def __init__(self):
        self.path=RUN/'jobs.json'
        self.jobs=json.loads(self.path.read_text()) if self.path.exists() else {}

    def submit(self,label,opts,script,*args):
        if label in self.jobs:
            return self.jobs[label]['id']
        command=['sbatch','--parsable',*map(str,opts),script,*map(str,args)]
        jid=subprocess.check_output(command,text=True).strip().split(';')[0]
        self.jobs[label]=dict(id=jid,command=command)
        write(self.path,self.jobs)
        print(label,jid,flush=True)
        return jid

    def gate(self,label,ids,command,*args):
        return self.submit(label,['--dependency=afterany:'+':'.join(ids)],GATE,command,*args)

    def panels(self,label,groups):
        path=RUN/(label+'-matrix.json')
        rows=[dict(output=str(RUN/'panels'/name),shard=i,**spec)
              for name,count,spec in groups for i in range(count)]
        write(path,rows)
        j=self.submit(label,[f'--array=0-{len(rows)-1}%2','--exclude=tron11,tron15'],JOB,
                      'panel.py','--matrix',path,'--output',RUN/'panels')
        self.gate(label+'-verify',[j],'verify',label)
        return j

    def verify(self,label):
        path=RUN/(label+'-matrix.json')
        matrix=json.loads(path.read_text())
        missing=[i for i,spec in enumerate(matrix) if not
                 (Path(spec['output'])/f"shard-{spec['shard']:03d}"/'complete.json').exists()]
        if not missing:
            if label in ('repair-first-panels','fixed-data-panels','references'):
                self.advance_repair(label)
            if label=='relative-continued-panels':
                self.consider_relative_ppo()
            if label in ('estimated-relative','learned-estimator-baselines'):
                if 'estimated-relative' in self.jobs:
                    self.consider_adaptation()
            return
        retry=label+'-missing'
        if retry in self.jobs:
            raise RuntimeError(f'{label} has incomplete panels after retry: {missing}')
        indices=','.join(map(str,missing))
        j=self.submit(retry,[f'--array={indices}%2','--exclude=tron11,tron15'],JOB,
                      'panel.py','--matrix',path,'--output',RUN/'panels')
        self.gate(retry+'-verify',[j],'verify',label)

    def baselines(self):
        self.panels('references',[('P0',4,dict(kind='clone',checkpoint=str(P0))),
                                  ('O2-clean',4,dict(checkpoint=str(O2)))])
        spec=[(f'{kind}-{amount:g}',2,dict(noise=kind,amount=amount))
              for kind,amounts in [('bias',(1,2,3,5,7.5,10,15,20,30,45)),
                                   ('independent',(1,2,3,5,7.5,10,15,20,30,45)),
                                   ('drift',(2,5,10,20)),('jump',(15,30,90)),('latency',(1,2,4,8))]
              for amount in amounts]
        self.panels('sensitivity',spec)
        self.panels('stabilization',[(f'hold-{s}',4,dict(hold=s)) for s in ('strict','dwell','slow','hysteresis')])

    def confirm_bias(self):
        self.panels('bias-transition',[(f'bias-{amount:g}',4,dict(noise='bias',amount=amount)) for amount in (3,5,7.5)])

    def repairs(self):
        initial=[('P1',dict(initialize=str(P0))),('P2',dict(initialize=str(P0),replay=.25)),
                 ('P3',dict(initialize=str(P0),replay=.5)),('P5',{}),('P6',dict(arch='gru'))]
        # The 1M check starts before optimizer selection. Longer continuations use the frozen-data evidence.
        rows=[dict(output=str(RUN/'repair'/name),iterations=8,batch=8192,**cfg) for name,cfg in initial]
        j=self.training_matrix('repair-first',rows,'02:00:00')
        self.gate('repair-first-evals',[j],'repair_panels','repair-first','8')
        rows=[]
        for size in (512,2048,8192,32768):
            for lr in (.0001,.0003):
                rows.append(dict(output=str(RUN/'fixed'/f'GRU-{size}-{lr:g}'),arch='gru',batch=size,lr=lr))
        for loss in ('L0','L1','L2','L3'):
            rows.append(dict(output=str(RUN/'fixed'/loss),loss=loss,batch=2048))
        rows.append(dict(output=str(RUN/'fixed'/'P4-offline'),initialize=str(P0),batch=2048))
        j=self.training_matrix('fixed-data',rows,'08:00:00')
        self.gate('fixed-data-evals',[j],'repair_panels','fixed-data','1000,5000,10000')

    def training_matrix(self,label,rows,wall):
        path=RUN/(label+'-train.json')
        write(path,rows)
        return self.submit(label,[f'--array=0-{len(rows)-1}%2','--time='+wall,'--exclude=tron11,tron15'],
                           JOB,'repair.py','--output',RUN/'scratch','--matrix',path)

    def repair_panels(self,label,steps):
        actual=[]
        for row in json.loads((RUN/(label+'-train.json')).read_text()):
            folder=Path(row['output'])
            for item in steps.split(','):
                stem=int(item)
                path=folder/f'step-{stem:06d}.pt'
                if path.exists():
                    actual.append((f'{folder.name}-{item}',4 if stem==8 else 2,
                                   dict(kind='student' if row.get('arch')=='gru' else 'clone',checkpoint=str(path))))
        if not actual:
            raise RuntimeError(f'No published checkpoints for {label}')
        j=self.panels(label+'-panels',actual)
        if label in ('repair-first','fixed-data'):
            self.gate(label+'-next',[j],'advance_repair',label)

    def rows(self,name):
        return [r for path in (RUN/'panels'/name).glob('shard-*/complete.json')
                for r in json.loads(path.read_text())['episodes']]

    def advance_repair(self,trigger):
        p0=self.rows('P0')
        reference=sum(row['terminal'] for row in p0)
        arms={f'P{i}':self.rows(f'P{i}-8') for i in (1,2,3,5,6)}
        if len(p0)!=512:
            return
        rows={k:dict(n=len(v),terminal=sum(r['terminal'] for r in v),strict=sum(r['strict'] for r in v),
                     drops=sum(r['drop'] for r in v)) for k,v in arms.items()}
        write(RUN/'preservation.json',dict(P0=reference,arms=rows))
        ref_strict=sum(r['strict'] for r in p0)
        ref_drops=sum(r['drop'] for r in p0)
        passing=[k for k in ('P1','P2','P3') if rows[k]['n']==512 and rows[k]['terminal']>=reference-25
                 and rows[k]['strict']>=ref_strict-25 and rows[k]['drops']<=ref_drops+25]
        if not passing:
            if all(rows[k]['n']==512 for k in ('P1','P2','P3')):
                self.training_matrix('repair-low-lr',[dict(output=str(RUN/'repair'/'P2-low-lr'),iterations=8,
                    batch=8192,lr=.00003,replay=.25,initialize=str(P0))],'02:00:00')
            return
        if 'P1' in passing:
            self.continue_preserved()
        frozen={p.parent.name:json.loads(p.read_text()) for p in (RUN/'fixed').glob('*/complete.json')}
        configs=[(k,v) for k,v in frozen.items() if k.startswith('GRU-')]
        if len(configs)<8:
            return
        chosen=min(configs,key=lambda item:item[1]['validation'][3])[0]
        _,batch,lr=chosen.split('-')
        selected=max(passing,key=lambda k:rows[k]['terminal'])
        write(RUN/'repair-selection.json',dict(online_arm=selected,optimizer=chosen,point='1M preservation screen'))
        onward=[]
        for name in ('P1','P2','P3','P5','P6'):
            path=RUN/'repair'/name/'step-000008.pt'
            if path.exists():
                extra=dict(arch='gru') if name=='P6' else {}
                if name in ('P1','P2','P3'):
                    extra.update(initialize=str(P0),replay={'P1':0.,'P2':.25,'P3':.5}[name])
                onward.append(dict(output=str(RUN/'repair'/f'{name}-continued'),resume=str(path),
                                   iterations=191,batch=int(batch),lr=float(lr),**extra))
        j=self.training_matrix('repair-continued',onward,'10:00:00')
        self.gate('repair-continued-evals',[j],'repair_panels','repair-continued','39,77,191')
        losses=[dict(output=str(RUN/'loss-online'/k),loss=k,iterations=191,batch=int(batch),lr=float(lr))
                for k in ('L0','L1','L2','L3') if k in frozen]
        if losses:
            j=self.training_matrix('loss-online',losses,'10:00:00')
            self.gate('loss-online-evals',[j],'repair_panels','loss-online','39,77,191')
        arms=[dict(output=str(RUN/'relative'/f'O2-replay-{fraction:g}'),oracle='O2',arch='gru',
                   loss='bounded-physical',replay=fraction,iterations=382,batch=int(batch),lr=float(lr),initialize=str(O2))
              for fraction in (0.,.25)]
        j=self.training_matrix('relative-continued',arms,'12:00:00')
        self.gate('relative-continued-evals',[j],'repair_panels','relative-continued','39,77,191,382')
        arms=[dict(output=str(RUN/'relative-encoding'/kind),oracle='O2',representation=kind,arch='gru',
                   loss='bounded-physical',iterations=191,batch=int(batch),lr=float(lr),replay=.25)
              for kind in ('quat','vector','sixd','matrix','absolute')]
        j=self.training_matrix('relative-encodings',arms,'10:00:00')
        self.gate('relative-encodings-evals',[j],'repair_panels','relative-encodings','39,77,191')
        for condition in ('CT0','CT1'):
            if (RUN/f'continuous-{condition}-qualification.json').exists():
                data=json.loads((RUN/f'continuous-{condition}-qualification.json').read_text())
                if all(v['retained']>=.8*v['n'] and v['revolutions']>=.5*v['n'] for v in data.values()):
                    self.continuous_students(condition)

    def continue_preserved(self):
        reference=self.rows('P0')
        candidate=self.rows('P1-8')
        if len(reference)!=512 or len(candidate)!=512:
            return
        if any(sum(r[key] for r in candidate)<sum(r[key] for r in reference)-25 for key in ('terminal','strict')):
            return
        if sum(r['drop'] for r in candidate)>sum(r['drop'] for r in reference)+25:
            return
        choices=[dict(output=str(RUN/'repair'/'P1-five-million'),resume=str(RUN/'repair/P1/step-000008.pt'),
                      initialize=str(P0),batch=8192,iterations=39)]
        j=self.training_matrix('preserved-five-million',choices,'02:00:00')
        self.gate('preserved-five-million-panel',[j],'repair_panels','preserved-five-million','39')

    def consider_relative_ppo(self):
        candidates=[]
        for method in ('O2-replay-0','O2-replay-0.25'):
            records=self.rows(method+'-382')
            if len(records)==512:
                candidates.append((sum(r['terminal'] for r in records),method))
        if not candidates or max(candidates)[0]>=461:
            return
        name=max(candidates)[1]
        ckpt=RUN/'relative'/name/'step-000382.pt'
        check=self.submit('relative-ppo-smoke',['--time=00:30:00','--exclude=tron11,tron15'],JOB,
                          'adapt.py','--checkpoint',ckpt,'--envs',128,'--iterations',4,'--calibrate',1,
                          '--output',RUN/'adaptation'/'relative-smoke')
        self.gate('relative-ppo-smoke-gate',[check],'relative_ppo',str(ckpt))

    def relative_ppo(self,checkpoint):
        if not (RUN/'adaptation/relative-smoke/complete.json').exists():
            raise RuntimeError('Relative PPO integration did not complete')
        path=RUN/'adaptation'/'relative-ppo'
        j=self.submit('relative-ppo',['--time=03:00:00','--exclude=tron11,tron15'],JOB,
                     'adapt.py','--checkpoint',checkpoint,'--output',path,'--envs',8192,'--iterations',763)
        self.gate('relative-ppo-evals',[j],'relative_ppo_eval')

    def relative_ppo_eval(self):
        arms=[]
        for i in (191,382,763):
            ckpt=RUN/'adaptation'/'relative-ppo'/f'update-{i:05d}.pt'
            if ckpt.exists():
                arms.append((f'relative-ppo-{i}',4,dict(checkpoint=str(ckpt))))
        if arms:
            self.panels('relative-ppo-panels',arms)

    def independent(self):
        self.submit('replay-estimates',['--array=0-2%2','--time=02:00:00','--nice=10000'],JOB,
                    'tracking_replay.py','--output',RUN/'tracking-replay')
        j=self.submit('continuous-CT0',['--array=0-3%2','--nice=10000','--exclude=tron11,tron15'],JOB,
                      'continuous.py','--output',RUN/'continuous/CT0')
        self.gate('continuous-CT0-gate',[j],'continuous_ready','CT0')
        self.panels('learned-estimator-baselines',[(f'estimate-{k}',4,dict(tracker=k)) for k in
                                                  ('constant','proprio','aggregate','spatial')])

    def contact_entry(self):
        jid=(RUN/'contact-pilot.job').read_text().strip()
        self.gate('contact-pilot-gate',[jid],'contact_validated')

    def contact_buffer_retry(self):
        jid=self.submit('contact-buffer-retry',['--exclude=tron11,tron15'],JOB,'contacts.py',
                        '--output',RUN/'contact-pilot','--envs',16,'--ticks',150)
        self.gate('contact-buffer-retry-gate',[jid],'contact_validated')

    def geo(self,label,rows):
        matrix=RUN/(label+'-geo.json')
        write(matrix,rows)
        return self.submit(label,[f'--array=0-{len(rows)-1}%2','--exclude=tron11,tron15','--time=01:00:00'],JOB,
                           'geometric.py','--matrix',matrix,'--input',RUN/'scratch','--output',RUN/'scratch','--device','cuda:0')

    def contact_validated(self):
        pilot=RUN/'contact-pilot/stock/teacher/shard-000'
        if not (pilot/'complete.json').is_file():
            if 'contact-pilot-retry' in self.jobs:
                raise RuntimeError('Exact contact pilot has no published evidence after retry')
            j=self.submit('contact-pilot-retry',['--exclude=tron11,tron15'],JOB,'contacts.py',
                         '--output',RUN/'contact-pilot','--envs',16,'--ticks',150)
            self.gate('contact-pilot-retry-gate',[j],'contact_validated')
            return
        config=[('local',{}),('position-only',dict(objective='position')),('normal-only',dict(objective='normal')),
                ('oracle-previous',dict(previous_oracle=True)),('quantized',dict(quantized=True)),
                ('no-palm',dict(exclude_palm=True)),('constant-velocity',dict(motion='velocity'))]
        j=self.geo('geometric-pilot',[dict(input=str(pilot),output=str(RUN/'geometry'/name),**opts) for name,opts in config])
        self.gate('geometric-pilot-gate',[j],'geometry_validated')
        captures=[('stock',tag,i) for tag,num in [('teacher',4),('half-turn',4),('recovery',2),('controlled',2)]
                  for i in range(num)]
        captures.extend((geometry,'teacher',i) for geometry in ('aspect-mild','target') for i in range(4))
        matrix=RUN/'contact-matrix.json'
        write(matrix,captures)
        j=self.submit('contact-corpus',[f'--array=0-{len(captures)-1}%2','--exclude=tron11,tron15','--time=01:00:00'],JOB,
                     'contacts.py','--output',RUN/'contact-corpus','--matrix',matrix)
        self.gate('contact-corpus-gate',[j],'analyze_corpus')
        self.panels('geometry-zero-shot',[(f'teacher-{g}',4,dict(kind='teacher',geometry=g)) for g in ('aspect-mild','target')])

    def geometry_validated(self):
        pilot=RUN/'contact-pilot/stock/teacher/shard-000'
        fit=RUN/'geometry/local/complete.json'
        if not fit.exists():
            raise RuntimeError('Conventional geometry pilot needs a finite physical result')
        rows=[]
        for k in (8,32,128):
            for motion in ('pose','velocity'):
                rows.append(dict(input=str(pilot),output=str(RUN/'belief'/f'{motion}-{k}'),particles=k,motion=motion))
        rows.append(dict(input=str(pilot),output=str(RUN/'belief'/'unrefined-32'),particles=32,unrefined=True,motion='velocity'))
        for m in ('contact','normal-seeded'):
            rows.append(dict(input=str(pilot),output=str(RUN/'belief'/m),particles=8,motion=m))
        rows.append(dict(input=str(pilot),output=str(RUN/'belief'/'symmetry-continuity'),particles=8,
                         symmetry_continuity=True))
        rows.append(dict(input=str(pilot),output=str(RUN/'belief'/'static-32'),particles=32,
                         single_frame=True,objective='normal-guided'))
        j=self.geo('belief-pilot',rows)
        self.gate('belief-pilot-gate',[j],'frozen_deployment')

    def analyze_corpus(self):
        paths=list((RUN/'contact-corpus').glob('*/*/shard-*/complete.json'))
        if not paths:
            raise RuntimeError('No contact corpus shards published')
        rows=[]
        for p in paths:
            src=p.parent
            geom,mode,shard=src.parts[-3:]
            for label,opts in [('local',{}),('oracle',dict(previous_oracle=True)),('multi',dict(particles=8,motion='velocity'))]:
                rows.append(dict(input=str(src),output=str(RUN/'geometry-corpus'/geom/mode/shard/label),**opts))
        j=self.geo('geometry-corpus-evaluations',rows)
        self.gate('geometry-corpus-evaluations-gate',[j],'consider_motion')

    def frozen_deployment(self):
        complete=list((RUN/'belief').glob('*/complete.json'))
        if not complete:
            raise RuntimeError('No validated multi-hypothesis result')
        choices=('local','multi','quantized','no-palm')
        j=self.panels('estimated-relative',[(f'estimate-{k}',4,dict(tracker=k,palm=True)) for k in choices])
        self.gate('estimated-relative-adaptation',[j],'consider_adaptation')

    def consider_adaptation(self):
        zero=self.rows('estimate-constant')
        counts={k:self.rows('estimate-'+k) for k in ('proprio','aggregate','spatial','local','multi','quantized','no-palm')}
        complete={k:v for k,v in counts.items() if len(v)==512}
        if len(zero)!=512 or not complete:
            return
        def quality(rows):
            return sum(r['terminal'] for r in rows),sum(r['strict'] for r in rows)
        method,rows=max(complete.items(),key=lambda item:quality(item[1]))
        if quality(rows)<=quality(zero):
            return
        write(RUN/'adaptation-selection.json',dict(method=method,terminal_strict=quality(rows),baseline=quality(zero)))
        if quality(rows)[1]<10:
            return
        smoke=self.submit('adapt-smoke',['--exclude=tron11,tron15','--time=00:30:00'],JOB,'adapt.py',
                  '--method',method,'--envs',128,'--iterations',4,'--calibrate',1,'--output',RUN/'adaptation'/'smoke')
        self.gate('adapt-smoke-gate',[smoke],'adaptation_pilot',method)

    def adaptation_pilot(self,method):
        if not (RUN/'adaptation/smoke/complete.json').exists():
            raise RuntimeError('PPO integration check did not publish')
        for name,extra in (('frozen',('--method',method)),('uncertainty',('--method',method,'--uncertainty')),
                           ('oracle-noise',('--noise','drift','--amount',5))):
            self.launch_adaptation(name,method,extra)
        if method in ('proprio','aggregate','spatial'):
            self.launch_adaptation('online-estimator',method,('--method',method,'--update-estimator'))

    def launch_adaptation(self,name,method,opts):
        target=RUN/'adaptation'/name
        j=self.submit('adapt-'+name,['--time=06:00:00','--exclude=tron11,tron15'],JOB,'adapt.py',
                      '--iterations',763,'--output',target,*opts)
        self.gate('adapt-'+name+'-eval',[j],'adaptation_evaluations',name,method)

    def adaptation_evaluations(self,name,method):
        available=[]
        for i in (306,763):
            path=RUN/'adaptation'/name/f'update-{i:05d}.pt'
            if path.is_file():
                available.append((f'adapt-{name}-{i}',4,dict(checkpoint=str(path),tracker=method,palm=True)))
        if available:
            self.panels('adapt-'+name+'-panels',available)

    def continuous_ready(self,label):
        records=[r for path in (RUN/'continuous'/label).glob('shard-*/complete.json')
                 for r in json.loads(path.read_text())['episodes']]
        if len(records)!=256:
            raise RuntimeError(f'{label} requires 256 physical trials before continuous distillation')
        results={str(sign):dict(n=sum(r['direction']==sign for r in records),
                   retained=sum(r['direction']==sign and r['retained'] for r in records),
                   revolutions=sum(r['direction']==sign and r['complete_revolutions']>=1 for r in records))
                 for sign in (-1,1)}
        write(RUN/f'continuous-{label}-qualification.json',results)
        if all(v['retained']>=.8*v['n'] and v['revolutions']>=.5*v['n'] for v in results.values()):
            self.continuous_students(label)
        elif label=='CT0':
            j=self.submit('continuous-CT1-smoke',['--time=00:30:00','--exclude=tron11,tron15'],JOB,
                          'continuous_ppo.py','--output',RUN/'continuous/CT1-smoke','--envs',128,'--iterations',4)
            self.gate('continuous-CT1-smoke-gate',[j],'continuous_refine')

    def continuous_refine(self):
        if not (RUN/'continuous/CT1-smoke/complete.json').exists():
            raise RuntimeError('Continuous privileged PPO smoke did not finish')
        path=RUN/'continuous/CT1-train'
        j=self.submit('continuous-CT1-train',['--time=04:00:00','--exclude=tron11,tron15'],JOB,
                      'continuous_ppo.py','--output',path)
        e=self.submit('continuous-CT1-eval',['--array=0-3%2','--dependency=afterok:'+j],JOB,'continuous.py',
                      '--output',RUN/'continuous/CT1','--checkpoint',path/'update-00763.pt')
        self.gate('continuous-CT1-gate',[e],'continuous_ready','CT1')

    def continuous_students(self,label):
        if not (RUN/'repair-selection.json').exists():
            return
        src=RUN/'continuous/CT1-train/update-00763.pt'
        teacher=['--checkpoint',src] if label=='CT1' else []
        for sensor in ('F0','F1','F6'):
            j=self.submit('continuous-student-'+sensor,['--time=04:00:00','--exclude=tron11,tron15'],JOB,
                        'continuous_student.py','--sensor',sensor,'--output',RUN/'continuous'/('student-'+sensor),*teacher)
            self.gate('continuous-student-'+sensor+'-eval',[j],'continuous_student_eval',sensor)

    def continuous_student_eval(self,sensor):
        for i in (77,191,382):
            source=RUN/'continuous'/f'student-{sensor}'/f'iter-{i:05d}.pt'
            if source.is_file():
                self.submit(f'continuous-{sensor}-{i}-eval',['--array=0-3%2'],JOB,
                    'continuous_student.py','--sensor',sensor,'--evaluate',source,'--envs',64,
                    '--output',RUN/'continuous'/f'{sensor}-{i}-eval')

    def consider_motion(self):
        results=[json.loads(p.read_text()) for p in (RUN/'geometry-corpus'/'stock').glob('*/*/local/complete.json')]
        if not results or sum(d['mean_deg']<d['constant_reset_deg'] for d in results)<=len(results)//2:
            return
        jobs=[]
        for horizon in (1,5,10,30):
            jobs.append(self.submit(f'raw-motion-{horizon}',['--time=08:00:00'],JOB,'motion.py','--horizon',horizon,
                                    '--output',RUN/'motion'/f'raw-{horizon}'))
        self.gate('raw-motion-gate',jobs,'consider_jepa')

    def consider_jepa(self):
        p=RUN/'motion/raw-1/complete.json'
        if not p.exists():
            return
        raw=json.loads(p.read_text())['validation']
        if raw['mean_deg']>=raw['constant_motion_deg']:
            return
        jobs=[]
        for mode in ('observation','summary','ordered','reconstruction'):
            jobs.append(self.submit('jepa-'+mode,['--time=08:00:00'],JOB,'../spatial_tactile/representation.py',
                                '--mode',mode,'--sensor','F1','--data','runs/spatial-tactile-online-distillation/data',
                                '--output',RUN/'jepa'/mode))
        self.gate('jepa-motion-gate',jobs,'jepa_motion')

    def jepa_motion(self):
        jobs=[]
        for feature in ('random','learned','observation','summary','ordered','reconstruction'):
            required=RUN/'jepa'/feature/'encoder.pt'
            if feature not in ('random','learned') and not required.is_file():
                continue
            for horizon in (1,5,10,30):
                flags=('--feature',feature) if feature in ('random','learned') else ('--feature','frozen','--encoder',required)
                jobs.append(self.submit(f'motion-{feature}-{horizon}',['--time=08:00:00'],JOB,'motion.py',*flags,
                      '--horizon',horizon,'--output',RUN/'motion'/f'{feature}-{horizon}'))
        for fraction in (.01,.05,.1,.25,.5):
            for feature in ('raw','ordered'):
                flags=('--feature','frozen','--encoder',RUN/'jepa/ordered/encoder.pt') if feature=='ordered' else ()
                self.submit(f'motion-labels-{feature}-{fraction}',['--time=08:00:00'],JOB,'motion.py',*flags,
                            '--fraction',fraction,'--output',RUN/'motion-labels'/f'{feature}-{fraction}')
        self.gate('jepa-geometry-gate',jobs,'jepa_geometry')

    def jepa_geometry(self):
        rows=[]
        for path in (RUN/'contact-corpus/stock/teacher').glob('shard-*/complete.json'):
            for name in ('raw','observation','ordered','random','reconstruction'):
                checkpoint=RUN/'motion'/f'{name}-1'/'prior.pt'
                if checkpoint.exists():
                    rows.append(dict(input=str(path.parent),output=str(RUN/'geometry-jepa'/path.parent.name/name),
                                     motion_checkpoint=str(checkpoint)))
        if rows:
            self.geo('jepa-geometry',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command')
    p.add_argument('args',nargs='*')
    args=p.parse_args()
    with (RUN/'registry.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        getattr(Registry(),args.command)(*args.args)
