"""Launch the next phase only when its prerequisite artifacts support it."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

EVAL = 'scripts/precision_ppo_followup/evaluate.sbatch'
TRAIN = 'scripts/precision_ppo_followup/train.sbatch'
BASE = Path('runs/precision-stock-production-20261124/segment-20000/checkpoints/update-20000.pt')


def load(file):
    return json.loads(file.read_text())


def queue(root,label,*args):
    marker = root/f'{label}.job'
    if marker.is_file():
        return marker.read_text().strip()
    job = subprocess.check_output(['sbatch','--parsable',*map(str,args)],text=True).strip().split(';')[0]
    marker.write_text(job+'\n')
    print(label,job,flush=True)
    return job


def baseline_zero_shot(root):
    dest = root/'geometry'
    reports = {}
    for name in ('stock','target'):
        d = load(dest/f'{name}-hold/shard-0/complete.json')
        valid = [r for r in d['episodes'] if not r['drop'] and r['max_displacement']<.1]
        reports[name] = dict(asset=d['asset'],n=len(d['episodes']),passive_retained=len(valid))
    target = reports['target']
    boxes = [c['dimensions_m'] for c in target['asset']['collision']]
    target['verified_dimensions'] = any(np.allclose(sorted(x),[.035,.045,.055],atol=.0005) for x in boxes)
    report = dest/'asset-validation.json'
    report.write_text(json.dumps(reports,indent=2)+'\n')
    if not target['verified_dimensions']:
        raise ValueError(f'Collision dimensions did not match the target. Inspect {report}')
    # The check uses the same 10 cm departure metric for both reset banks.
    if target['passive_retained'] == 0 or target['passive_retained'] < .5*reports['stock']['passive_retained']:
        raise ValueError(f'Target reset is substantially less stable than stock. Inspect {report}')
    jobs = []
    for geometry in ('target-volume-cube','aspect-mild','aspect-intermediate','target'):
        for panel in ('D1','D2','D3','D4') if geometry=='target' else ('D1','D4'):
            jobs.append(queue(root,f'zero-{geometry}-{panel}','--array=0-3%2',EVAL,dest,BASE,20000,
                              panel,'--label',f'{geometry}-{panel}','--bank','geometry',
                              '--geometry',geometry,'--repeats',4,'--trace','metrics'))
    for label, flags in [('stock',()),('project',('--project',))]:
        jobs.append(queue(root,f'zero-target-so3-{label}','--array=0-19%2',EVAL,dest,BASE,20000,
                    'so3-geometry','--label',f'target-so3-{label}','--bank','geometry',
                    '--geometry','target','--trace','metrics',*flags))
    queue(root,'cuboid-launch-gate','--dependency=afterany:'+':'.join(jobs),
          'scripts/precision_ppo_followup/dependents.sbatch',root,'cuboid')


def cuboid(root):
    # Verify all requested independent shards exist before fine-tuning.
    for p,count in [('target-D1',4),('target-D2',4),('target-D3',4),('target-D4',4),
                    ('target-so3-stock',20),('target-so3-project',20)]:
        d = load(root/'geometry'/p/'summary.json')
        if len(d['completed_shards'])!=count:
            raise ValueError(f'{p} is incomplete')
    adaptation = []
    for label,flags in [('C1',('--initialize',BASE,'--restore-optimizer')),
                        ('C2',('--initialize',BASE)),('C3',())]:
        adaptation.append(queue(root,f'cuboid-{label}','--time=06:00:00',TRAIN,'cuboid',root/'geometry'/label,
              '--geometry','target','--end-update',3800,*flags))
    held = ('target-volume-cube','near-target','small-cube','large-cube','wide','long')
    for name in held:
        adaptation.append(queue(root,f'hold-{name}','--array=0-0',EVAL,root/'geometry',BASE,20000,'hold',
                                '--label',f'{name}-hold','--bank','geometry','--repeats',128,'--geometry',name,
                                '--trace','metrics','--inspect-asset'))
    smoke = root/'generalist-smoke.job'
    if smoke.exists():
        adaptation.append(smoke.read_text().strip())
    queue(root,'generalist-launch-gate','--dependency=afterany:'+':'.join(adaptation),
          'scripts/precision_ppo_followup/dependents.sbatch',root,'generalist')


def generalist(root):
    root_geo = root/'geometry'
    guards = ('stock','target','target-volume-cube','near-target','small-cube','large-cube','wide','long')
    for name in guards:
        data = load(root_geo/f'{name}-hold/shard-0/complete.json')
        if not any(not r['drop'] and r['max_displacement']<.1 for r in data['episodes']):
            raise ValueError(f'No passively retained resets for {name}')
    if load(root_geo/'generalist-smoke/training/complete.json')['completed'] != 3:
        raise ValueError('Mixed geometry integration check is incomplete')
    for label,flags in [('unconditioned',()),('conditioned',('--condition',))]:
        queue(root,'generalist-'+label,'--time=16:00:00',TRAIN,'generalist',root_geo/label,
              '--geometry','mixture','--initialize',BASE,'--end-update',10000,*flags)


def difficult(root):
    summary = load(root/'baseline/D4/summary.json')
    if len(summary['completed_shards']) != 10:
        raise ValueError('D4 development qualification is incomplete')
    angles = summary['by_horizon']['600']['worst_angles_ranked'][:10]
    queue(root,'D4-difficult','--array=10-29%2',EVAL,root/'baseline',BASE,20000,'D4',
          '--label','D4-difficult','--trace','metrics','--angles',*map(int,angles))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('phase',choices=['zero-shot','cuboid','difficult','generalist'])
    a=p.parse_args()
    {'zero-shot':baseline_zero_shot,'cuboid':cuboid,'difficult':difficult,'generalist':generalist}[a.phase](a.root)
