"""Summarize only results that published a valid completion record."""
import argparse
import json
from pathlib import Path
from statistics import mean

from base import RUN, atomic
from analysis import group


def read(path):
    return json.loads(path.read_text())


def last(path):
    rows=path.read_text().splitlines()
    while rows:
        try:
            return json.loads(rows.pop())
        except json.JSONDecodeError:
            pass
    return {}


def main(root):
    panels={}
    regimes={}
    for directory in sorted((root/'evaluations').glob('*')):
        files=sorted(directory.glob('shard-*/complete.json'))
        if not files:
            continue
        shards=[read(p) for p in files]
        rows=[r for d in shards for r in d['episodes']]
        output=group(rows,1)
        output.update(terminal_at={t:sum(r[f'terminal_{t}'] for r in rows) for t in (5,10,15,20,30)},
                      reach_at={t:sum(r[f'reach_{t}'] for r in rows) for t in (5,10,15,20,30)},
                      endpoint_error_deg=mean(r['error_final'] for r in rows),
                      mean_progress=mean(r['fraction_progress'] for r in rows),
                      physical_rmse_rad=mean(r['target_rmse_rad'] for r in rows),
                      shards=[str(p) for p in files],simulation_seconds=sum(d['seconds'] for d in shards))
        if shards[0]['panel']=='world-y':
            output['by_angle']={v:group([r for r in rows if r['requested_angle']==v]) for v in
                                sorted({r['requested_angle'] for r in rows})}
            output['worst_angle_terminal_rate']=min(v['terminal_rate'] for v in output['by_angle'].values())
        if shards[0]['panel']=='successive':
            maximum=max(r['verified_goals'] for r in rows)
            output['successive_goals']={i:sum(r['verified_goals']>=i for r in rows) for i in range(1,maximum+1)}
        panels[directory.name]=output
        regimes[directory.name]=(shards[0]['panel'],shards[0]['retention'],shards[0]['ticks'])
    training={}
    for path in sorted((root/'online').glob('*/training.jsonl')):
        d=last(path)
        if d:
            training[path.parent.name]=dict(**d,completed=(path.parent/'complete.json').exists())
    factors={}
    for path in sorted((root/'factor').glob('factor-*/complete.json')):
        fit=read(path)
        curve=[json.loads(l) for l in (path.parent/'learning.jsonl').read_text().splitlines()]
        fit['selected_validation']=min(curve,key=lambda r:r['objective'])
        factors[path.parent.name]=fit
    state={p.parent.name:read(p) for p in sorted((root/'estimates').glob('*/complete.json'))}
    facts=dict(evaluations=panels,regimes=regimes,online=training,factors=factors,estimates=state)
    atomic(root/'results.json',facts)
    report=['# Spatial tactile online distillation results','','## Published online updates','',
            '| Run | Iteration | Expert queries | Updates | Last physical target RMSE | Budget completed |',
            '|---|---:|---:|---:|---:|---|']
    for name,m in training.items():
        report.append(f"| {name} | {m['iteration']:,} | {m['expert_queries']:,} | {m['optimizer_updates']:,} | "
                      f"{m['physical_rmse_rad']:.3f} rad | {'Yes' if m['completed'] else 'Pending'} |")
    report+=['','## Physical evaluations','','| Panel | Published trials | Terminal within 5° | Strict reach | Drops |',
             '|---|---:|---:|---:|---:|']
    for name,data in panels.items():
        report.append(f"| {name} | {data['n']:,} | {data['terminal']:,} | {data['strict']:,} | {data['drops']:,} |")
    report+=['','## Factorized teacher offline validation','','| Latent dimensions | Selected update | Target RMSE |',
             '|---:|---:|---:|']
    for fit in factors.values():
        result=fit['selected_validation']
        report.append(f"| {fit['latent']} | {result['step']:,} | {result['target_rmse_rad']:.4f} rad |")
    report+=['','## Offline orientation tracking','','| Sensor and architecture | Validation mean | Test mean |',
             '|---|---:|---:|']
    for name,result in state.items():
        report.append(f"| {name} | {result['validation']['mean_deg']:.2f}° | {result['test']['mean_deg']:.2f}° |")
    temp=root/'progress.pending'
    temp.write_text('\n'.join(report)+'\n')
    temp.replace(root/'progress.md')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=RUN)
    main(p.parse_args().root)
