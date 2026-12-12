"""Plot the dense validation panel and snapshot replay coverage."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot(evaluation, graph, output):
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), layout='constrained', sharex=True)
    colors = {'50': '#7586a8', '160': '#42848b', '600': '#aa4d3d'}
    angles = np.array(evaluation['angles'])
    for tick, color in colors.items():
        cells = [evaluation['per_angle'][str(angle)][tick] for angle in angles]
        axes[0].plot(angles, [c['successes'] / c['episodes'] for c in cells],
                     label=f'{tick} ticks', color=color, lw=1.5)
    axes[0].axhline(.95, color='#333333', lw=1, ls='--', label='95% requirement')
    axes[0].set(ylabel='Terminal success rate', ylim=(-.04, 1.04), title='Frozen policy on 1,440 validation episodes')
    axes[0].legend(ncols=4, loc='upper center')

    all_bins = np.arange(-180, 181, 5)
    bins = graph['signed_orientation_bins']
    counts = [bins.get(str(angle), {}).get('endpoints', 0) for angle in all_bins]
    axes[1].bar(all_bins, counts, width=4, color='#42848b')
    axes[1].set(xlabel='World-Y angle (degrees)', ylabel='Accepted edge endpoints',
                title='Training graph coverage by projected endpoint orientation')
    axes[1].set_xticks(np.arange(-180,181,30))
    for ax in axes:
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evaluation', type=Path)
    parser.add_argument('graph', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    plot(json.loads(args.evaluation.read_text()), json.loads(args.graph.read_text()), args.output)
