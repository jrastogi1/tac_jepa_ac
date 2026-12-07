"""Publish learning curves and checkpoint references from completed evaluations."""
import argparse
import fcntl
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from monitor import publish



def load(path):
    return json.loads(path.read_text())


def main(root):
    with (root/'plot.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        generate(root)


def generate(root):
    training = sorted((json.loads(line) for p in root.glob('segment-*/training.jsonl')
                       for line in p.read_text().splitlines() if line.endswith('}')),key=lambda r:r['updates'])
    results = [load(p) for p in root.glob('eval-*/evaluation.json')]
    publish(root, training, results)
    panels = {kind:sorted([r for r in results if r['protocol']==kind and r['drop_criterion']=='stock'
                          and r['ticks']==ticks],key=lambda r:r['completed'])
              for kind,ticks in [('native',300),('fixed',298)]}
    fixed,native = panels['fixed'],panels['native']
    stock = Path('runs')
    baseline = []
    for job in (8552079,8552081,8552107,8552128,8552130,8552159,8552177,8559782,8559800,8559832,8559847):
        path = stock/f'contact-hierarchy-{job}'/'evaluation.json'
        if path.exists():
            r = load(path)
            rows = r['per_angle']['298'].values()
            n = sum(a['samples'] for a in rows)
            q = r['per_angle']['298']['180']
            baseline.append((r['training_decisions']/1e6,sum(a['strict_reached'] for a in rows)/n,
                             sum(a['terminal'] for a in rows)/n,q['strict_reached']/q['samples'],
                             q['terminal']/q['samples']))

    fig,axes = plt.subplots(4,4,figsize=(19,13),layout='constrained')
    fig.suptitle('Precision stock Allegro PPO learning curves',fontsize=22)
    axes = list(axes.flat)
    metrics = [('Strict reach','strict'),('Terminal success','terminal'),
        ('Exact 180° strict reach','exact_strict'),('Exact 180° terminal success','exact_terminal'),
        ('Terminal success given strict reach','stabilization'),('Native goals per episode','native_goals'),
        ('Mean minimum angular error (°)','minimum_error'),('Median final angular error (°)','median_final_error'),
        ('Mean longest dwell (ticks)','longest_dwell'),('Time within tolerance','time_in_tolerance'),
        ('Drop rate','drop')]
    for i,(title,key) in enumerate(metrics):
        ax = axes[i]
        chosen = native if key=='native_goals' else fixed
        x = [r['decisions']/1e6 for r in chosen]
        if key.startswith('exact'):
            y = [(r['exact_180'] or {}).get(key.split('_')[1]) for r in chosen]
        else:
            y = [r['aggregate'][key] for r in chosen]
        if x:
            ax.plot(x,y,'o-',label='Precision PPO')
        if baseline and i<4:
            ax.plot([r[0] for r in baseline],[r[i+1] for r in baseline],'s--',ms=3,label='Stock PPO')
            ax.legend(fontsize=8)
        if i in (0,1,2,3,4,9,10):
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_ylim(0,1.02)
        ax.set_title(title)
    x = [r['decisions']/1e6 for r in training]
    for ax,title,keys in [
        (axes[11],'Reward components',sorted({k for r in training for k in r if k.startswith('reward/')})),
        (axes[12],'Entropy and action standard deviation',['entropy','action_std']),
        (axes[13],'PPO losses',['value','surrogate'])]:
        for key in keys:
            points = [(a,r[key]) for a,r in zip(x,training) if key in r]
            if points:
                ax.plot(*zip(*points),label=key.removeprefix('reward/'),lw=.8)
        if ax.lines:
            ax.legend(fontsize=8)
        ax.set_title(title)
        ax.set_yscale('symlog',linthresh=.01)
    for i,(title,key) in enumerate([('Per-angle terminal success','terminal'),
                                    ('Per-angle strict reach','strict')],14):
        ax = axes[i]
        if fixed:
            rows = fixed[-1]['per_angle']
            angles = sorted(rows,key=float)
            ax.plot([float(a) for a in angles],[rows[a][key] for a in angles],'o-')
            title += f" ({fixed[-1]['completed']:,} updates)"
        ax.set(title=title,xlabel='World-Y goal (°)',ylim=(0,1.02))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes[:14]:
        ax.set_xlabel('Environment decisions (millions)')
        transitions = {r['updates']-1 for prev,r in zip(training,training[1:])
                       if r['stage']!=prev['stage']}
        for update in sorted(transitions):
            boundary = update*131072/1e6
            ax.axvline(boundary,color='gray',lw=.7,ls=':')
            ax.text(boundary, .98, f'{update:,}',transform=ax.get_xaxis_transform(),
                    ha='right',va='top',rotation=90,fontsize=7,color='gray')
        ax.set_xlim(0,max(1000, max(x,default=0),max([r['decisions']/1e6 for r in fixed],default=0))*1.03)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.savefig(root/'learning-curves.tmp',format='png',dpi=140)
    (root/'learning-curves.tmp').replace(root/'learning-curves.png')
    refs = {}
    checkpoints = sorted(root.glob('segment-*/checkpoints/update-*.pt'),key=lambda p:p.name)
    if checkpoints:
        refs['latest'] = str(checkpoints[-1])
    if native:
        refs['best_native'] = max(native,key=lambda r:r['aggregate']['native_goals'])['checkpoint']
    if fixed:
        refs.update(best_strict=max(fixed,key=lambda r:r['aggregate']['strict'])['checkpoint'],
                    best_terminal=max(fixed,key=lambda r:(r['aggregate']['terminal'],r['worst_angle']))['checkpoint'],
                    best_worst_angle=max(fixed,key=lambda r:(r['worst_angle'],r['aggregate']['terminal']))['checkpoint'])
        major = [r for r in fixed if r['aggregate']['n']>=352] or fixed
        refs['primary_candidate'] = max(major,key=lambda r:(r['aggregate']['terminal'],
            r['worst_angle'],r['large']['terminal'] if r['large'] else 0))['checkpoint']
    (root/'checkpoints.tmp').write_text(json.dumps(refs,indent=2)+'\n')
    (root/'checkpoints.tmp').replace(root/'checkpoints.json')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    main(p.parse_args().root)
