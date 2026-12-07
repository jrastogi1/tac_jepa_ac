"""Summarize published shards without counting unfinished trials as failures."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime,timezone
import json
from pathlib import Path

import numpy as np
from schedule import RUN,read,save


def bins(rows,field):
    groups=defaultdict(list)
    for row in rows:
        if row.get(field) is not None:
            groups[str(round(row[field],3))].append(row)
    return {key:endpoints(a) for key,a in groups.items()}


def endpoints(rows):
    n=len(rows)
    hits=sum(r['strict'] for r in rows)
    pair=sum(r['strict'] and r['terminal'] for r in rows)
    dropped_before=sum(r['drop'] and r['first_tick'] is None for r in rows)
    dropped_after=sum(r['drop'] and r['first_tick'] is not None for r in rows)
    first=[r['first_tick'] for r in rows if r['first_tick'] is not None]
    velocity=[np.linalg.norm(r['omega_first']) for r in rows if r.get('omega_first') is not None]
    failure=Counter(t for r in rows for t in r.get('failure_labels',[]))
    return dict(n=n,terminal=sum(r['terminal'] for r in rows),strict=hits,
                conditional_terminal=pair/hits if hits else None,
                drops=sum(r['drop'] for r in rows),retained=sum(not r['drop'] for r in rows),
                drops_before_first_reach=dropped_before,drops_after_first_reach=dropped_after,
                median_first_reach_tick=float(np.median(first)) if first else None,
                median_angular_speed_at_first_reach_deg_s=float(np.rad2deg(np.median(velocity))) if velocity else None,
                failure_counts=dict(failure),
                median_final_error_deg=float(np.median([r['error_final'] for r in rows])),
                p95_final_error_deg=float(np.quantile([r['error_final'] for r in rows],.95)),
                median_longest_dwell=float(np.median([r['longest_dwell'] for r in rows])))


def motor_metrics(rows):
    main=endpoints(rows)
    for field in ('signed_deg','speed_mae_deg_s','speed_rmse_deg_s','speed_steady_deg_s','off_axis_deg_s',
                  'brake_displacement_deg','rise_time_seconds','brake_time_seconds','brake_path_deg','hold_drift_deg'):
        v=[r[field] for r in rows if r.get(field) is not None]
        if v:
            main[field]=dict(n=len(v),mean=float(np.mean(v)),median=float(np.median(v)))
    main['angles']=bins(rows,'requested_deg')
    return main


def matrices(root):
    panel_metrics={}
    for matrix in sorted(root.glob('*-matrix.json')):
        label=matrix.name.removesuffix('-matrix.json')
        if not label.startswith(('relative-','oracle-stopping','speed-ST','principal-axis','speed-student','axis-student','autonomous-finite')):
            continue
        cases={}
        for spec in read(matrix):
            if 'checkpoint' in spec and label.startswith('relative-'):
                output=Path(spec['output'])
                index=spec['index']
                case=output.name
            else:
                index=spec['shard']
                case=spec['name']
                output=Path(spec['root'])/case
            path=output/f'shard-{index:03d}'/'complete.json'
            row=cases.setdefault(case,dict(expected_shards=0,expected_episodes=0,missing_shards=[],episodes=[]))
            row['expected_shards']+=1
            row['expected_episodes']+=spec.get('n',128) if not label.startswith('relative-') else (144 if spec.get('panel')=='world-y' else 128)
            if path.is_file():
                row['episodes'].extend(read(path)['episodes'])
            else:
                row['missing_shards'].append(index)
        for row in cases.values():
            episodes=row.pop('episodes')
            row['observed_episodes']=len(episodes)
            row['state']='complete' if not row['missing_shards'] and len(episodes)==row['expected_episodes'] else 'partial' if episodes else 'pending'
            if episodes:
                row['metrics']=dict(**endpoints(episodes),angles=bins(episodes,'requested_angle')) if label.startswith('relative-') else motor_metrics(episodes)
        panel_metrics[label]=cases
    return panel_metrics


def snapshot(root):
    selected=('reproduction-summary','correctness','previous-pose-paired','pilot-summary','paired-new-pilot',
              'replay-pilot-120hz','replay-pilot-matched-30hz','corpus-summary','speed-ST0-summary','speed-ST1-summary',
              'principal-axis-teacher-summary','tracking-gate-summary','adaptation-gate-summary','motion-pilot-summary','motion-full-summary')
    reports={k:read(root/(k+'.json')) for k in selected if (root/(k+'.json')).exists()}
    models={str(p.parent.relative_to(root)):read(p) for k in ('motion','pilot-cpu-comparisons','representation-heads')
            for p in (root/k).rglob('complete.json')}
    jobfile=root/'jobs.json'
    accounting=root/'slurm-accounting.txt'
    elapsed=Counter()
    if accounting.is_file():
        for line in accounting.read_text().splitlines():
            _,_,state,seconds,resources,_=line.split('|',5)
            if 'gres/gpu=1' in resources:
                elapsed[state]+=int(seconds)
    return dict(updated_utc=datetime.now(timezone.utc).isoformat(),reports=reports,learned_models=models,
                slurm_gpu_seconds_by_state=dict(elapsed),
                panels=matrices(root),jobs=read(jobfile) if jobfile.exists() else {})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=RUN)
    a=p.parse_args()
    path=a.root/'results.json'
    save(path,snapshot(a.root))
    print(path)
