"""Summarize published stock-cube distillation artifacts without treating queued jobs as results."""
import argparse
import json
from pathlib import Path


def publish(root):
    def read(p):
        return json.loads(p.read_text())
    result = {}
    for name in ('data','sensor-collector-smoke','pilot-evaluation','evaluation'):
        panels = {}
        base = root/name
        for path in sorted(base.rglob('summary.json')):
            actual = read(path)
            panels[str(path.parent.relative_to(root))] = {
                'shards':len(actual['completed_shards']),
                **{clock:{key:a[key] for key in ('n','strict','terminal','drops','terminal_rate',
                                                 'conditional_terminal','expert_queries','expert_interventions',
                                                 'active_tactile_decisions') if key in a}
                   for clock,a in actual['by_horizon'].items()},
            }
        result[name] = panels
    result['models'] = {}
    for name in ('pilot','models'):
        for p in sorted((root/name).glob('*.json')):
            n=read(p)
            if 'optimizer_steps' not in n:
                continue
            result['models'][p.stem]=dict(seed=n['seed'],optimizer_steps=n['optimizer_steps'],
                                          split_counts=n['split_counts'],
                                          last_metrics=(n.get('losses') or n.get('metrics'))[-1])
    result['jobs'] = read(root/'jobs.json') if (root/'jobs.json').is_file() else {}
    tmp=root/'progress.tmp'
    tmp.write_text(json.dumps(result,indent=2)+'\n')
    tmp.replace(root/'progress.json')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    h=publish(p.parse_args().root)
    for section in ('sensor-collector-smoke','data','pilot-evaluation','evaluation'):
        for name,panel in h[section].items():
            for tick,values in panel.items():
                if tick.isdigit():
                    print(name,'ticks',tick,values['terminal'],'/',values['n'],'terminal',flush=True)
