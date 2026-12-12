"""Report published evidence without interpreting missing shards as failures."""
import json
import os
from pathlib import Path
from statistics import mean

RUN=Path('runs/tactile-tracking-followup')


def gather():
    scores={}
    for path in sorted((RUN/'panels').glob('*')):
        files=sorted(path.glob('shard-*/complete.json'))
        if not files:
            continue
        shards=[json.loads(f.read_text()) for f in files]
        rows=[row for result in shards for row in result['episodes']]
        n=len(rows)
        strictly=sum(r['strict'] for r in rows)
        scores[path.name]=dict(n=n,terminal=sum(r['terminal'] for r in rows),strict=strictly,
                    drop=sum(r['drop'] for r in rows),strict_and_terminal=sum(r['strict'] and r['terminal'] for r in rows),
                    stages={t:dict(reach=sum(r[f'reach_{t}'] for r in rows),terminal=sum(r[f'terminal_{t}'] for r in rows))
                            for t in (5,10,20,30)},mean_final_deg=mean(r['error_final'] for r in rows),
                    near_goal_action_mean_rad=mean(v) if (v:=[r['near_goal_command_delta_rad'] for r in rows
                            if r['near_goal_command_delta_rad'] is not None]) else None,
                    shard_count=len(shards),gpu_seconds=sum(r['seconds'] for r in shards))
    models={}
    for source in ('repair','fixed','loss-online','relative','relative-encoding','geometry','geometry-cpu','belief','tracking-replay','motion','adaptation'):
        for p in (RUN/source).glob('*/complete.json'):
            models[str(p.parent.relative_to(RUN))]=json.loads(p.read_text())
    diagnostics={}
    files=list((RUN/'contact-pilot').glob('*/*/shard-*/complete.json'))
    if files:
        diagnostics['contact']=json.loads(files[0].read_text())
    for name in ('archived-centroid-audit','preservation','adaptation-selection','retrospective','repair-selection'):
        p=RUN/(name+'.json')
        if p.exists():
            diagnostics[name]=json.loads(p.read_text())
    temp=RUN/f'results.{os.getpid()}.tmp'
    temp.write_text(json.dumps(dict(panels=scores,models=models,diagnostics=diagnostics),indent=2,allow_nan=False)+'\n')
    temp.replace(RUN/'results.json')
    lines=['# Tactile tracking follow-up results','','## Independent physical panels','',
           '| Panel | Trials | Terminal within 5° | Strict reach | Drops |','|---|---:|---:|---:|---:|']
    for name,row in scores.items():
        lines.append(f"| {name} | {row['n']} | {row['terminal']} | {row['strict']} | {row['drop']} |")
    lines+=['','## Geometric tracking','',
            '| Configuration | Full error | Symmetry-aware error | Reset-only reference | Translation error |',
            '|---|---:|---:|---:|---:|']
    for name,row in models.items():
        if 'constant_reset_deg' in row:
            lines.append(f"| {name} | {row['mean_deg']:.2f}° | {row['symmetry_mean_deg']:.2f}° | "
                         f"{row['constant_reset_deg']:.2f}° | {row['mean_mm']:.2f} mm |")
    lines+=['','## Published supervised models','',
            '| Configuration | Expert queries | Optimizer steps | Validation physical target RMSE |',
            '|---|---:|---:|---:|']
    for name,row in models.items():
        if 'expert_queries' in row:
            lines.append(f"| {name} | {row['expert_queries']:,} | {row['optimizer_steps']:,} | "
                         f"{row['validation'][3]**.5:.4f} rad |")
    temp=RUN/f'progress.{os.getpid()}.tmp'
    temp.write_text('\n'.join(lines)+'\n')
    temp.replace(RUN/'progress.md')


if __name__=='__main__':
    gather()
