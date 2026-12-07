"""Refresh the experiment registry from Slurm IDs and published artifacts."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess

PARENT = Path('runs/precision-stock-production-20261124/segment-20000/checkpoints/update-20000.pt')
M = 72


def phases(root):
    return {
        '1-qualification': {'status':'running' if (root/'D4.job').exists() else 'planned',
                            'primary':'baseline/D4','development_resets_per_angle':100,
                            'locked_resets_per_angle':500,'locked_seed_range':[73001,73050],
                            'locked_method':'One-sided exact Bonferroni bounds across 72 angles at alpha=.05'},
        '2-action-audit': {'status':'running' if (root/'reference-audit.json').exists() else 'planned',
                          'reference':'reference-audit.json'},
        '3-failures': {'status':'submitted' if (root/'failure-videos.job').exists() else 'planned'},
        '4-continuation': {'status':'submitted','start_update':20000,'end_update':25000,
                           'additional_environment_decisions':655360000},
        '5-zero-shot-geometry': {'status':'submitted' if (root/'geometry-launch-gate.job').exists() else 'planned'},
        '6-cuboid-adaptation': {'status':'submitted' if (root/'cuboid-C1.job').exists() else 'blocked',
                                'prerequisite':'Verified object-only transfer and reset artifacts'},
        '7-generalist': {'status':'submitted' if (root/'generalist-smoke.job').exists() else 'planned',
                         'prerequisite':'Actuator-equivalent expansion and validated mixed-geometry resets'},
        '8-successive': {'status':'submitted' if (root/'successive-20000-300.job').exists() else 'planned'},
        '9-seed-replication': {'status':'submitted','seeds':[2503,2504],
                               'budget_each':2621440000},
        '10-tactile': {'status':'blocked','prerequisite':'Exact task-matched teacher qualification on the locked bank',
                       'sensor_audit_independent':(root/'tactile-audit.job').exists()},
    }


def collect(root,slurm):
    jobs = {str(p.relative_to(root)):p.read_text().strip() for p in root.rglob('*.job') if p.is_file()}
    ids = sorted(set(jobs.values())-set(['']))
    previous = root/'registry.json'
    scheduler = json.loads(previous.read_text()).get('scheduler',{}) if previous.exists() and not slurm else {}
    if slurm and ids:
        result = subprocess.check_output(['sacct','-X','-n','-P','-j',','.join(ids),
                                           '--format=JobID,State,ElapsedRaw,AllocTRES'],text=True)
        for line in result.splitlines():
            jid,status,elapsed,allocation = line.split('|')[:4]
            scheduler[jid] = dict(state=status,elapsed_seconds=int(elapsed or 0),allocation=allocation)
    completions = {}
    training = {}
    live = {}
    for p in root.rglob('training/training.jsonl'):
        with p.open('rb') as f:
            offset = max(0,p.stat().st_size-8192)
            f.seek(offset)
            lines = f.read().splitlines()
        for line in reversed(lines[bool(offset):]):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            live[str(p.parent.relative_to(root))] = {k:d[k] for k in ('updates','decisions','stage','physics_steps')}
            break
    for p in root.rglob('training/complete.json'):
        try:
            d = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        d['physics_steps'] = d['decisions']*4
        d['optimizer_updates'] = d['completed']*20
        training[str(p.parent.relative_to(root))] = d
    for p in root.rglob('summary.json'):
        d = json.loads(p.read_text())
        completions[str(p.parent.relative_to(root))] = dict(
            completed_shards=d.get('completed_shards'),
            horizons={k:{m:h[m] for m in ('n','terminal','strict','drops','terminal_rate')}
                      for k,h in d.get('by_horizon',{}).items()},
            simulation_gpu_hours=d.get('simulation_gpu_hours'))
    labels = phases(root)
    for label in ('4-continuation','9-seed-replication'):
        need = ['continuation/training'] if label=='4-continuation' else [f'seed-{s}/training' for s in (2503,2504)]
        expected = 25000 if label=='4-continuation' else 20000
        if all(training.get(k,{}).get('completed')==expected for k in need):
            labels[label]['status'] = 'completed'
    if all(len(completions.get(f'baseline/{p}',{}).get('completed_shards') or [])==(20 if p=='so3' else 10)
           for p in ('D1','D2','D3','D4','so3')):
        labels['1-qualification']['status'] = 'completed'
    if all(f'audit/{i}-{mode}' in completions for i in (5000,10000,15000,20000)
           for mode in ('deterministic','sampled')):
        labels['2-action-audit']['status'] = 'completed'
    if slurm:
        for label,marker in [('4-continuation','continuation.job'),('9-seed-replication','seed-2503.job')]:
            job=jobs.get(marker)
            if job in scheduler and labels[label]['status']!='completed':
                value=scheduler[job]['state'].split()[0]
                labels[label]['status']={'RUNNING':'running','PENDING':'submitted','FAILED':'failed',
                                         'TIMEOUT':'failed','CANCELLED':'failed'}.get(value,labels[label]['status'])
    if (root/'failure-videos/manifest.json').is_file():
        labels['3-failures']['status'] = 'completed'
    d = dict(parent_checkpoint=str(PARENT),parent_sha256=hashlib.sha256(PARENT.read_bytes()).hexdigest(),
             source_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             environment='Isaac-Repose-Cube-Allegro-Precision-Direct-v0',parent_geometry='stock cube',
             action='16 absolute normalized joint commands, physical clipping after scaling',
             observations='146 privileged features for stock and cuboid specialists',
             launch_gpu='one RTX A4000 per GPU allocation',phases=labels,job_ids=jobs,
             scheduler=scheduler,training=training,training_progress=live,completed_panels=completions,
             limitations=['Simulator and RNG state restart on continuation',
                          'Locked evaluation is reserved for final qualification',
                          'A completed evaluation does not imply the population qualified'])
    tmp = root/'registry.tmp'
    tmp.write_text(json.dumps(d,indent=2)+'\n')
    tmp.replace(root/'registry.json')
    text = ["# Precision PPO follow-up progress", "",
            "Completed counts below include only published evaluation shards.", "",
            "| Panel | Ticks | Trials | Terminal success | Drops |",
            "|---|---:|---:|---:|---:|"]
    for name,panel in sorted(completions.items()):
        for tick,row in panel['horizons'].items():
            text.append(f"| {name} | {tick} | {row['n']:,} | {row['terminal']:,} ({row['terminal_rate']:.1%}) | {row['drops']} |")
    text.extend(('', '## Latest logged training updates', ''))
    for name,data in sorted(live.items()):
        text.append(f"- {name} · {data['updates']:,} completed updates · stage {data['stage']}")
    text.extend(('', '## Phase status', ''))
    for phase,meta in labels.items():
        text.append(f"- {phase} · {meta['status']}")
    text.extend(('', 'The locked test bank remains reserved for final qualification. The job registry records the active IDs and dependencies.'))
    tmp = root/'progress.tmp'
    tmp.write_text('\n'.join(text)+'\n')
    tmp.replace(root/'progress.md')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--slurm',action='store_true')
    a=p.parse_args()
    with (a.root/'registry.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        collect(a.root,a.slurm)
