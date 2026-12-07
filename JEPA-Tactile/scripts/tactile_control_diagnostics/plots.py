"""Plot the recorded learning curves, including partial runs."""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
from program import DECISIONS


def records(path):
    rows=[]
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def clone_plot(root):
    fig,ax=plt.subplots(figsize=(8.5,4.4),layout='constrained')
    colors={'P1-bounded-clipped':'#124e79','P2-bounded-clipped':'#ad5017'}
    for name,color in colors.items():
        source=root/'clones'/name/'learning.jsonl'
        if not source.exists():
            continue
        rows=records(source)
        updates=[r['step'] for r in rows]
        if not rows:
            continue
        label=name.split('-')[0]
        ax.plot(updates,[r['train_objective'] for r in rows],color=color,alpha=.55,label=f'{label} train minibatch')
        ax.plot(updates,[r['validation']['objective'] for r in rows],color=color,linewidth=2,label=f'{label} validation')
    ax.set(title='Privileged behavior cloning',xlabel='Optimizer updates',ylabel='Clipped action MSE')
    ax.grid(alpha=.2)
    if ax.lines:
        ax.legend()
    fig.savefig(root/'privileged-clone-learning.png',dpi=180)
    plt.close(fig)


def ppo_plot(root):
    rows=[r for source in sorted((root/'direct').glob('R3-production-*/training.jsonl')) for r in records(source)]
    if not rows:
        return
    rows.sort(key=lambda r:r['updates'])
    rollout_size=rows[-1]['decisions']//rows[-1]['updates']
    decisions=np.array([r['decisions'] for r in rows])/1e6
    fig,(loss,rate)=plt.subplots(2,1,figsize=(8.5,6.2),layout='constrained',sharex=True)
    loss.plot(decisions,[r['value_function'] for r in rows],color='#124e79',label='Value loss')
    loss.set(title='Direct recurrent tactile PPO',ylabel='Training value loss')
    counts=np.cumsum(np.array([r['metrics'][0] for r in rows]),axis=0)
    counts=np.vstack((np.zeros((1,counts.shape[1])),counts))
    smoothed=counts[1:]-counts[np.maximum(np.arange(1,len(rows)+1)-25,0)]
    completed=smoothed[:,0]>0
    rate.plot(decisions[completed],100*smoothed[completed,2]/smoothed[completed,0],
              color='#124e79',label='Fixed-goal training, last 25 updates')
    for folder in sorted((root/'rollouts').glob('R3-*')):
        shards=[json.loads(p.read_text()) for p in folder.glob('shard-*/complete.json')]
        update=int(folder.name.split('-')[-1])
        major=(100_000_000,500_000_000,1_000_000_000,DECISIONS)
        expected=4 if any(update==math.ceil(budget/rollout_size) for budget in major) else 2
        if len(shards)!=expected:
            continue
        samples=[r for shard in shards for r in shard['episodes']]
        rate.scatter(update*rollout_size/1e6,
                     100*sum(r['terminal'] for r in samples)/len(samples),color='#ad5017',zorder=3,
                     label='Independent fixed-goal evaluation' if not rate.collections else None)
    rate.set(xlabel='Environment decisions (millions)',ylabel='Within 5° at episode end (%)',ylim=(-.5,100.5))
    if not rate.collections:
        rate.text(.99,.92,'First independent evaluation pending',transform=rate.transAxes,ha='right',va='top')
    for ax in (loss,rate):
        ax.grid(alpha=.2)
        ax.legend(loc='upper left')
    fig.savefig(root/'direct-ppo-learning.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    clone_plot(args.root)
    ppo_plot(args.root)
