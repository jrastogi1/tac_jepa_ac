"""Standalone scientific figure: final frozen-encoder transfer across three seeds."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
arms = ('terminal', 'contact', 'mae', 'random')
names = ('JEPA\nendpoint', 'JEPA\ncontact masks', 'Predictive\nreconstruction', 'Random\nfeatures')
colors = ('#3264a8', '#8060a8', '#d18b39', '#858585')
physical = json.loads((ROOT/'docs/contact-jepa-online-results.json').read_text())['physical']
friction = json.loads((ROOT/'docs/contact-jepa-friction-results.json').read_text())['rows']
assert len(physical) == 60 and len(friction) == 24
panels = []
for domain in ('clean', 'sensor', 'friction'):
    values = []
    for arm in arms:
        per_seed = []
        for seed in (1, 2, 3):
            selected = [r['success'] for r in (friction if domain == 'friction' else physical)
                if r['seed'] == seed and r['arm'] == arm and
                (domain == 'friction' or (r['condition'] == 'clean') == (domain == 'clean'))]
            assert len(selected) == {'clean': 1, 'sensor': 4, 'friction': 2}[domain]
            per_seed.append(np.mean(selected)*100)
        values.append(per_seed)
    panels.append(np.asarray(values))
fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), sharey=True)
for ax, title, values in zip(axes, ('Nominal physics and sensors', 'Four unseen sensor shifts', 'Two unseen friction values'), panels):
    x = np.arange(4)
    ax.bar(x, values.mean(1), color=colors, alpha=.75, width=.65)
    for i in range(3):
        ax.scatter(x+(i-1)*.12, values[:, i], s=20, color='black', zorder=3)
    ax.set_xticks(x, names, fontsize=8)
    ax.set_ylim(0, 100)
    ax.set_title(title, fontsize=10)
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
axes[0].set_ylabel('Continuous task success (%)')
fig.suptitle('Frozen tactile representations: matched final policy budgets', fontsize=12)
fig.text(.5, .015, 'Bars: means; dots: three training seeds. Ten reused validation grasps. All final policies: 640,000 online transitions.\nResearch controls do not satisfy the required JEPA candidate constraint; no novel-object/task claim.', ha='center', fontsize=8)
fig.tight_layout(rect=(0, .10, 1, .94))
output = ROOT/'docs/contact-jepa-figures'
output.mkdir(exist_ok=True)
for suffix in ('png', 'svg'):
    fig.savefig(output/f'generalization.{suffix}', dpi=180, bbox_inches='tight')
np.savez_compressed(output/'generalization-data.npz', arms=np.asarray(arms), clean=panels[0], sensor=panels[1], friction=panels[2])
print(output/'generalization.png')
