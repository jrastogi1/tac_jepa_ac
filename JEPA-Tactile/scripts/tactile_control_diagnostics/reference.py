"""Use archived closed-loop trajectories to re-rank failed imitation policies."""
import json
from pathlib import Path
import sys
import numpy as np

SOURCE=Path('runs/tactile-precision-current-teacher-20261126')
BASE=Path('runs/precision-ppo-followup-20261126/continuation/training/checkpoints/update-25000.pt')


def radians(a,b):
    return 2*np.arccos(np.clip(np.abs(np.sum(a*b,axis=-1)),0,1))


def retrospective(path):
    folder=SOURCE/'evaluation'
    rows={}
    for d in sorted(folder.iterdir()):
        if not (d.name in [f'T{i}' for i in range(1,10)] or '-dagger-' in d.name or d.name=='teacher'):
            continue
        records=[]
        for p in sorted(d.glob('shard-*/complete.json')):
            m=json.loads(p.read_text())
            with np.load(p.parent/'trajectory.npz') as f, np.load(p.parent/'initial.npz') as i:
                trace=f['trace']; init=i['object'][:,3:7]; goal=i['goal']
            for row in m['episodes']:
                n=row['lane']
                t=trace[:,n]
                t=t[t[:,6].astype(bool)]
                q=np.vstack((init[n],t[:,13:17]))
                ini=float(np.rad2deg(radians(init[n],goal[n])))
                records.append(dict(terminal=row['terminal'],strict=row['strict'],drop=row['drop'],
                  minimum=row['error_minimum'],final=row['error_final'],
                  progress=(ini-row['error_minimum'])/max(1,ini),
                  rotation=float(np.rad2deg(radians(q,init[n])).max()),
                  path=float(np.rad2deg(radians(q[:-1],q[1:])).sum()),
                  stationary=float(np.mean(np.linalg.norm(t[:,7:10],axis=-1)<.15)),
                  saturation=float(t[:,2].mean())))
        if records:
            values={k:float(np.mean([r[k] for r in records])) for k in records[0]}
            rows[d.name]=dict(n=len(records),**values)
    ranked=sorted([n for n in rows if n!='teacher'],key=lambda k:(
        -rows[k]['terminal'],-rows[k]['strict'],rows[k]['minimum'],-rows[k]['progress'],
        rows[k]['final'],rows[k]['drop']))
    (path/'student-trajectory-retrospective.json').write_text(json.dumps(dict(
        matched_development=True,scope='Existing autonomous shard records and measured paths',
        ranking=ranked,metrics=rows),indent=2)+'\n')


def main(path):
    with (SOURCE/'dataset-validation.json').open() as f: data=json.load(f)
    def panel(name):
        return json.loads((SOURCE/'evaluation'/name/'summary.json').read_text())['by_horizon']['600']
    models={}
    for n in ('T4','T7','T8'):
        v=json.loads((SOURCE/'models'/f'{n}.json').read_text())
        models[n]=v['losses'][-1]['validation']
    probe=json.loads((SOURCE/'representation-probes.json').read_text())
    result=dict(source=str(SOURCE),teacher_checkpoint=str(BASE),dataset=data,
        teacher=panel('teacher-test'),raw=panel('raw-test-clean'),jepa=panel('jepa-test-clean'),
        cloning_validation=models,orientation_probes={k:v['test']['relative_orientation'] for k,v in probe['models'].items()},
        asymmetric_ppo_smoke=json.loads((SOURCE/'pilot-asymmetric/complete.json').read_text()))
    (path/'reference-baseline.json').write_text(json.dumps(result,indent=2)+'\n')
    retrospective(path)


if __name__=='__main__':
    main(Path(sys.argv[1]))
