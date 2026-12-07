"""Export learning curves for the online tactile pilots; no model selection."""
import json
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib-autoresearch'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

paths=sorted((ROOT/'runs/autoresearch-v1/tactile-ppo').glob('*/history.json'))
figure,axes=plt.subplots(1,3,figsize=(16,5),layout='constrained')
for path in paths:
    records=json.loads(path.read_text())
    train=[r for r in records if 'train_error' in r]
    validation=[r for r in records if 'validation' in r]
    name=path.parent.name
    lineage_path=path.parent/'initialization-audit.json'
    inherited=json.loads(lineage_path.read_text())['source_online_transitions'] if lineage_path.exists() else 0
    if train:
        axes[0].plot([(inherited+r['transitions'])/1e6 for r in train],[r['train_error'] for r in train],label=name,alpha=.8)
    if validation:
        axes[1].plot([(inherited+r['transitions'])/1e6 for r in validation],
                     [r['validation']['success']*100 for r in validation],marker='o',label=name)
        axes[2].plot([(inherited+r['transitions'])/1e6 for r in validation],
                     [r['validation']['mean_error'] for r in validation],marker='o',label=name)
axes[0].set(title='Training final error',ylabel='Degrees')
axes[1].set(title='Validation success, four goals pooled',ylabel='Percent',ylim=(0,100))
axes[2].set(title='Validation final error',ylabel='Degrees')
for axis in axes:
    axis.set_xlabel('Online transitions including inherited training (millions)')
    axis.grid(alpha=.2)
axes[0].legend(fontsize=7)
figure.suptitle('One seed per pilot; synergy scale 0.30; 50 physical actions per episode\nMacro policies use training-only teacher supervision; forks share inherited training',fontsize=11)
out=ROOT/'docs/autoresearch-figures'
out.mkdir(exist_ok=True)
figure.savefig(out/'online-policy-learning.png',dpi=180)
plt.close(figure)
print(out/'online-policy-learning.png')
