"""Report actual task success, failed trajectories, checkpoints and data counts."""
import argparse,json,math
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--experiment',type=Path,required=True);p.add_argument('--data',type=Path,required=True)
a=p.parse_args();groups={};details=[]
for path in sorted(a.data.rglob('results.json')):
    r=json.loads(path.read_text());directory=path.parent.name
    if directory in ('primary','retry'):directory=path.parent.parent.name
    group='teacher' if directory.startswith(('train-','validation-')) else 'dagger-data-'+directory.split('-')[1] if directory.startswith('dagger-') else directory.rsplit('-',1)[0]
    g=groups.setdefault(group,dict(attempts=0,successes=0,accepted_transitions=0))
    g['attempts']+=len(r['attempts']);g['successes']+=r['accepted'];g['accepted_transitions']+=r['transitions']
    details.append(dict(path=str(path),complete=r['complete'],attempts=len(r['attempts']),successes=r['accepted']))
for g in groups.values():
    n=g['attempts'];k=g['successes'];rate=k/n if n else 0;z=1.96;denom=1+z*z/max(n,1)
    center=(rate+z*z/(2*max(n,1)))/denom;half=z*math.sqrt(rate*(1-rate)/max(n,1)+z*z/(4*max(n,1)**2))/denom
    g['success_rate']=rate;g['wilson_95']=[center-half,center+half]
checkpoints={}
for stage in ('bc','dagger-1','dagger-2'):
    metrics=a.experiment/stage/'metrics.json';checkpoint=a.experiment/stage/'bc.pt'
    checkpoints[stage]=dict(checkpoint=str(checkpoint),exists=checkpoint.exists(),
        training=json.loads(metrics.read_text()) if metrics.exists() else None)
report=dict(groups=groups,collections=details,models=checkpoints,
            protocol='5 cm search region, tabletop goal, robot base mounted 15 cm; object state restricted to evaluation',
            limitations='Small development experiment; held-out success is measured, not guaranteed. Not the original home-reset/full-workspace benchmark.')
a.experiment.mkdir(parents=True,exist_ok=True);(a.experiment/'report.json').write_text(json.dumps(report,indent=2)+'\n')
lines=['# Recurrent tactile BC and DAgger results','',report['protocol'],'',
       '| Rollouts | Successes | Attempts | Success rate |','|---|---:|---:|---:|']
for key,g in groups.items():lines.append(f'| {key} | {g["successes"]} | {g["attempts"]} | {g["success_rate"]:.1%} |')
lines+=['',report['limitations']]
(a.experiment/'report.md').write_text('\n'.join(lines)+'\n');print(json.dumps(groups,indent=2))
