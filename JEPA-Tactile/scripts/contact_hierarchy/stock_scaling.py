"""Summarize stock PPO scaling using actual decisions and separate evaluation protocols."""
import argparse
import csv
import json
from pathlib import Path
import re
from statistics import mean


def training_curve(path):
    rows = []
    metric = None
    for line in path.read_text().splitlines():
        if 'Learning iteration' in line:
            metric = None
        if match := re.search(r'Mean episode consecutive_successes:\s+([\d.]+)', line):
            metric = float(match[1])
        if (match := re.search(r'Total timesteps:\s+(\d+)', line)) and metric is not None:
            rows.append((int(match[1]), metric))
    return rows


def evaluations(run):
    results = {}
    for path in sorted(run.parent.glob('contact-hierarchy-*/*.json')):
        if path.name not in ('native.json', 'evaluation.json'):
            continue
        data = json.loads(path.read_text())
        checkpoint = Path(data.get('checkpoint', ''))
        if run.name not in checkpoint.parts or not re.fullmatch(r'model_\d+', checkpoint.stem):
            continue
        updates = int(checkpoint.stem.removeprefix('model_')) + 1
        panel = data.get('per_angle')
        if panel:
            final = panel[max(panel, key=int)]
            count = sum(row['samples'] for row in final.values())
            row = dict(updates=updates, decisions=updates*8192*16, protocol='fixed',
                       n=count, terminal_rate=sum(r['terminal'] for r in final.values())/count,
                       worst_angle_rate=min(r['terminal']/r['samples'] for r in final.values()),
                       native_goals_per_episode='', source=str(path))
        else:
            count = len(data['per_episode'])
            row = dict(updates=updates, decisions=updates*8192*16, protocol='native',
                       n=count, terminal_rate='', worst_angle_rate='',
                       native_goals_per_episode=mean(len(r['goal_ticks']) for r in data['per_episode']),
                       source=str(path))
        key = (updates,row['protocol'])
        if key not in results or count >= results[key]['n']:
            results[key] = row
    return [results[key] for key in sorted(results)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('log', type=Path)
    args = parser.parse_args()
    rows = evaluations(args.run)
    curve = training_curve(args.log)
    if not curve:
        raise ValueError('No training updates parsed')
    columns = ('updates','decisions','protocol','n','terminal_rate','worst_angle_rate',
               'native_goals_per_episode','source')
    with (args.run/'checkpoint-scaling.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle,columns)
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,(native,fixed) = plt.subplots(2,1,sharex=True,layout='constrained',figsize=(9,6))
    million = 1e6
    native.plot([x/million for x,_ in curve], [y for _,y in curve],
                alpha=.75,label='Native training metric')
    stock = [row for row in rows if row['protocol']=='native']
    if stock:
        native.plot([r['decisions']/million for r in stock],
                    [r['native_goals_per_episode'] for r in stock], 'o-',label='Native evaluation goals per episode')
    native.set(ylabel='Goals', title='Stock Allegro PPO learning curve')
    native.legend()
    panel = [row for row in rows if row['protocol']=='fixed']
    if panel:
        x = [r['decisions']/million for r in panel]
        fixed.plot(x,[r['terminal_rate'] for r in panel],'o-',label='Overall terminal rate')
        fixed.plot(x,[r['worst_angle_rate'] for r in panel],'o-',label='Worst tested angle')
        fixed.legend()
    else:
        fixed.text(.5,.5,'Fixed-goal checkpoint evaluations pending',ha='center',transform=fixed.transAxes)
    fixed.set(xlabel='Training decisions (millions)', ylabel='Fixed-goal success',ylim=(-.03,1.03))
    fig.savefig(args.run/'checkpoint-scaling.png',dpi=160)


if __name__ == '__main__':
    main()
