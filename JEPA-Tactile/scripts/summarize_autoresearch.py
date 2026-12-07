"""Recompute physical scores from saved trajectories and summarize active cycles."""
import hashlib
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from jepa_tactile.reorientation.progress import angular_error

run=ROOT/'runs/autoresearch-v1'
report={'status':'active; final objective not achieved','physical':[],'pretraining':[],'feasibility':[],'corrective_collection':[],'corrective_audits':[],'online_policy':[],'prediction_audits':[],'tactile_interventions':[],'policy_comparisons':[]}
for result in sorted(run.rglob('results.json')):
    data=json.loads(result.read_text())
    trajectory=result.with_name('trajectories.npz')
    if trajectory.exists() and 'rows' in data:
        with np.load(trajectory) as arrays:
            for row in data['rows']:
                angle=row['goal_degrees']
                key=f'{row["method"]}__{angle:g}' if 'method' in row else str(int(angle))
                states=arrays[key+'__states']
                initial=arrays[key+'__initial']
                goal=arrays[key+'__goal']
                error=angular_error(states[-1,:,3:7],goal)
                dropped=(np.linalg.norm(states[:,:,:3]-initial[None,:,:3],axis=-1)>=.1).any(0)
                success=(error<=5)&~dropped
                np.testing.assert_allclose(error,[e['error_degrees'] for e in row['episodes']],rtol=1e-5,atol=1e-4)
                assert np.array_equal(success,[e['success'] for e in row['episodes']])
                assert np.array_equal(dropped,[e['dropped'] for e in row['episodes']])
                report['physical'].append(dict(source=str(result.relative_to(ROOT)),
                    method=row.get('method',result.parent.parent.parent.name+':'+data.get('planner','cem')),angle=angle,
                    split=data.get('split','reused test'),success=float(success.mean()),
                    error=float(error.mean()),drop=float(dropped.mean()),episodes=len(error),
                    unique_grasps=len(set(e['grasp_id'] for e in row['episodes']))))
    elif 'privilege' in data:
        for angle in (-30,-15,15,30):
            rows=[r for r in data['episodes'] if r['goal_degrees']==angle]
            section='corrective_collection' if data.get('path_policy')=='student' else 'feasibility'
            report[section].append(dict(source=str(result.relative_to(ROOT)),split=data['split'],angle=angle,
                success=float(np.mean([r['success'] for r in rows])),episodes=len(rows),privileged=True,
                action_scale=data.get('action_scale',.15),branches=data.get('branches_per_decision',32)))
for path in sorted((run/'replication').glob('seed-*/*/metrics.json')):
    m=json.loads(path.read_text())
    v=m['history'][-1]['validation']
    report['pretraining'].append(dict(seed=m['seed'],arm=path.parent.name,rank=v['effective_rank'],
        ratios=[v['horizons'][str(k)]['prediction_over_history_shift'] for k in (1,3,5)],
        action_ratios=[v['horizons'][str(k)]['shuffled_over_correct'] for k in (1,3,5)]))
for path in sorted((run/'tactile-ppo').glob('*/history.json')):
    records=json.loads(path.read_text())
    initialization=path.parent/'initialization-audit.json'
    lineage=json.loads(initialization.read_text()) if initialization.exists() else None
    for record in records:
        if 'validation' not in record:
            continue
        v=record['validation']
        trajectory=path.parent/f'validation-{record["iteration"]}.npz'
        if trajectory.is_symlink():
            continue # Continuations link old evaluations; do not count them twice.
        with np.load(trajectory) as f:
            error=angular_error(f['states'][-1,:,3:7],f['goal'])
            drop=(np.linalg.norm(f['states'][:,:,:3]-f['initial'][None,:,:3],axis=-1)>=.1).any(0)
            success=(error<=5)&~drop
            states=f['states']
            force=f['forces'][1:,:,-1]
            contacts=(np.linalg.norm(force.reshape(len(force),-1,4,4,3).sum(-2),axis=-1)>.05).sum(-1)
            trajectory_goal=np.broadcast_to(f['goal'][None],states[:,:,3:7].shape)
            all_errors=angular_error(states[:,:,3:7],trajectory_goal)
            held=(all_errors[-10:]<=5).all(0)&(contacts[-10:]>=2).all(0)&~drop
            hold_audit=dict(final_with_two_finger_groups=float((success&(contacts[-1]>=2)).mean()),
                last_ten_step_hold=float(held.mean()),last_ten_step_hold_by_goal={str(int(g)):float(held[f['angles']==g].mean()) for g in (15,-15,30,-30)},
                successful_final_angular_speed_rad_s=float(np.linalg.norm(states[-1,:,10:13],axis=-1)[success].mean()) if success.any() else None)
            for row in v['rows']:
                mask=f['angles']==row['goal_degrees']
                np.testing.assert_allclose(success[mask].mean(),row['success'],atol=1e-6)
                np.testing.assert_allclose(drop[mask].mean(),row['drops'],atol=1e-6)
                np.testing.assert_allclose(error[mask].mean(),row['error'],atol=.01)
        report['online_policy'].append(dict(arm=path.parent.name,iteration=record['iteration'],
            transitions=record['transitions'],initialization=lineage,validation=v,holding_audit=hold_audit))
for path in sorted((run/'tactile-interventions').glob('*/audit.json')):
    audit=json.loads(path.read_text())
    metadata=json.loads(path.with_name('results.json').read_text())
    report['tactile_interventions'].append(dict(source=str(path.relative_to(ROOT)),
        name=path.parent.name,reset_mode=metadata.get('reset_mode','Independent ten-step warmup at each condition'),**audit))
for path in sorted((run/'student-corrections').glob('*/audit.json')):
    report['corrective_audits'].append(dict(source=str(path.relative_to(ROOT)),name=path.parent.name,**json.loads(path.read_text())))
for path in sorted((run/'tactile-ppo').glob('*/prediction-audit-*.json')):
    report['prediction_audits'].append(dict(source=str(path.relative_to(ROOT)),arm=path.parent.name,**json.loads(path.read_text())))
for path in sorted((run/'policy-comparison').glob('*/audit.json')):
    report['policy_comparisons'].append(dict(source=str(path.relative_to(ROOT)),name=path.parent.name,**json.loads(path.read_text())))
protocol=json.loads((ROOT/'runs/reorientation-progress-v1/protocol.json').read_text())
protected={**protocol['protected_sha256'],**{v['path']:v['sha256'] for v in protocol['models'].values()}}
report['protected_input_hashes_unchanged']={str(path):hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected for path,expected in protected.items()}
assert all(report['protected_input_hashes_unchanged'].values())
(run/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
lines=['# Autonomous tactile JEPA: measured progress','',
    'Active research, started 2026-11-06. Harder reorientation and general tactile manipulation remain unsolved.',
    'Protocol: [autoresearch.md](autoresearch.md). Original inputs/checkpoints passed SHA-256 preservation checks.',
    'Continuous deployment scores below were recomputed from saved trajectories. Collection tables summarize saved branch/path outcomes. Success is final full quaternion error <=5 degrees with no displacement drop.',
    '', '## Continuous deployment', '',
    '| Evaluation | Controller | Goal ° | Success | Final error ° | Drops | Episodes / unique grasps |',
    '|---|---|---:|---:|---:|---:|---:|']
for r in report['physical']:
    lines.append(f'| {r["split"]} | {r["method"]} | {r["angle"]:g} | {r["success"]:.1%} | {r["error"]:.2f} | {r["drop"]:.1%} | {r["episodes"]} / {r["unique_grasps"]} |')
lines+=['','Pilot results: one training seed. Repeats are clustered by grasp, not independent test examples. The earlier progress-head baselines lack goal magnitude. '
    'The new causal rotation belief receives explicit goal magnitude and has offline pose/retention supervision; its encoder is frozen. '
    'Baseline and belief-controller tables use different splits and do not establish a matched improvement.',
    '', '## JEPA pretraining validation', '',
    'Each ratio is within that model\'s target coordinate space; raw latent errors are not compared across encoders. '
    'Lower prediction/history-shift ratio is better. Terminal targets make history-shift and last-frame persistence identical. '
    'Three seeds and a target × residual factorial design distinguish architectural effects from target changes.', '',
    '| Arm | Seeds completed | Prediction/history-shift k1/k3/k5, mean | Shuffled/correct k1/k3/k5, mean |',
    '|---|---:|---|---|']
for arm in sorted(set(r['arm'] for r in report['pretraining'])):
    rows=[r for r in report['pretraining'] if r['arm']==arm]
    ratio=np.mean([r['ratios'] for r in rows],axis=0)
    action=np.mean([r['action_ratios'] for r in rows],axis=0)
    lines.append(f'| {arm} | {len(rows)} | '+ ' / '.join(f'{x:.3f}' for x in ratio)+' | '+' / '.join(f'{x:.3f}' for x in action)+' |')
lines+=['','Prediction ratios and action sensitivity are diagnostics, not physical success. No terminal-target checkpoint is yet promoted to a successful controller.']
if report['online_policy']:
    lines+=['','## Online policy pilots','',
        'Synergy scale 0.30; 128 environments; each episode has 50 actions. Actor inputs are tactile forces, command history and explicit goal magnitude. '
        'Rewards and a separate training critic use simulator state. One training seed per arm; no JEPA superiority claim. All validation scores were independently recomputed from physical trajectories.', '',
        'Table shows initial (when available), best pooled validation and latest evaluated checkpoints. The JSON retains every evaluation.', '',
        '| Arm | Selection | Iteration | Transitions | +15° | -15° | +30° | -30° | Drops | 10-step hold |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm in sorted({r['arm'] for r in report['online_policy']}):
        rows=[r for r in report['online_policy'] if r['arm']==arm]
        best=max(rows,key=lambda r:r['validation']['success'])['iteration']
        latest=max(r['iteration'] for r in rows)
        for r in rows:
            if r['iteration'] not in (0,best,latest):continue
            labels=[]
            if r['iteration']==0:labels.append('initial')
            if r['iteration']==best:labels.append('best')
            if r['iteration']==latest:labels.append('latest')
            v=r['validation']
            values={row['goal_degrees']:row['success'] for row in v['rows']}
            lines.append(f'| {r["arm"]} | {" / ".join(labels)} | {r["iteration"]} | {r["transitions"]} | '+
                ' | '.join(f'{values[g]:.1%}' for g in (15,-15,30,-30))+f' | {v["drop_rate"]:.1%} | {r["holding_audit"]["last_ten_step_hold"]:.1%} |')
    lines+=['','The 10-step hold diagnostic requires error <=5 degrees and at least two loaded finger groups throughout the final ten control steps, without a displacement drop. '
        'It was added after the early pilots and does not replace their original final-error selection rule. Detailed per-goal hold rates are in the JSON summary. '
        'Continuation rows omit linked prior evaluations. Fork rows count new transitions; inherited training exposure and checkpoint hashes are recorded in each initialization entry.']
if report['tactile_interventions']:
    lines+=['','## Tactile feedback interventions','',
        '| Evaluation | Normal | Frozen | Shuffled | Zero | Normal repeat |',
        '|---|---:|---:|---:|---:|---:|']
    for r in report['tactile_interventions']:
        c=r['conditions']
        cells=[f'{c[k]["success"]:.1%}' if k in c else '—' for k in ('normal','frozen','shuffle','zero','normal_repeat')]
        lines.append(f'| {r["name"]} | '+' | '.join(cells)+' |')
    lines+=['','Matched runs restore identical measured initial states and histories. An unmodified repeat estimates residual solver variation. '
        'Each audit also reproduces saved actions from tactile history, previous commands and explicit goal alone. '
        'These exploratory interventions use one checkpoint and ten validation grasp clusters; they do not establish cross-task generalization. '
        'Grasp-cluster bootstrap intervals, initial-pose differences and action replay errors are in the JSON summary.']
if report['policy_comparisons']:
    lines+=['','## Matched final-checkpoint comparison','',
        '| Comparison | Policy | Success | 10-step hold | Error ° | Drops |','|---|---|---:|---:|---:|---:|']
    for r in report['policy_comparisons']:
        for name,c in r['conditions'].items():
            lines.append(f'| {r["name"]} | {name} | {c["success"]:.1%} | {c["last_ten_step_hold"]:.1%} | {c["mean_error"]:.2f} | {c["drops"]:.1%} |')
    lines+=['','Final checkpoints and run order were declared before evaluation. Conditions restore identical measured snapshots and genuine tactile histories; solver caches remain imperfectly restored. '
        'Actions were reproduced from permitted inputs only. Paired grasp-cluster uncertainty and per-goal outcomes are in the JSON summary.']
if report['prediction_audits']:
    lines+=['','## Online prediction diagnostics','',
        '| Arm | Iteration | Horizon | Prediction/persistence | Shuffled/correct | Zero memory/correct | Target rank |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in report['prediction_audits']:
        for h in r['horizons']:
            reset=f'{h["zero_memory_over_correct"]:.3f}' if 'zero_memory_over_correct' in h else '—'
            lines.append(f'| {r["arm"]} | {r["iteration"]} | {h["horizon"]} | {h["prediction_over_persistence"]:.3f} | {h["shuffled_over_correct"]:.3f} | {reset} | {r["target_effective_rank"]:.2f} |')
    lines+=['','Ratios compare predictions within each model\'s target space on its own validation trajectories. Different policies visit different states; these diagnostics do not establish a controlled cross-policy advantage.']
if report['feasibility']:
    lines+=['','## Privileged feasibility (not deployment)','',
        'Teacher selects actual future outcomes from simulator branches at each decision; selected paths have 50 actions. This is optimistic feasibility plus offline training data.', '',
        '| Split | Synergy scale | Branches/decision | Goal ° | Success | Unique paths |','|---|---:|---:|---:|---:|---:|']
    for r in report['feasibility']:
        lines.append(f'| {r["split"]} | {r["action_scale"]} | {r["branches"]} | {r["angle"]:g} | {r["success"]:.1%} | {r["episodes"]} |')
if report['corrective_collection']:
    lines+=['','## Corrective collection','',
        'Student commands are fixed from causal tactile prefixes before privileged teacher queries. Repeated branch restoration changes simulator caches, so these collection outcomes are not continuous deployment scores. '
        'The teacher supplies training labels only; corrections are audited separately in each collection directory.']
    if report['corrective_audits']:
        lines+=['','| Collection | Prefixes | Training grasps | Median teacher gain ° | Gain >=2° | Retained candidate |',
            '|---|---:|---:|---:|---:|---:|']
        for r in report['corrective_audits']:
            lines.append(f'| {r["name"]} | {r["prefixes"]} | {r["unique_grasps"]} | {r["teacher_advantage_median_degrees_including_drop_penalty"]:.2f} | {r["fraction_with_at_least_two_degree_correction"]:.1%} | {r["prefixes_with_retained_candidate"]/r["prefixes"]:.1%} |')
(ROOT/'docs/autoresearch-results.md').write_text('\n'.join(lines)+'\n')
print(json.dumps({k:(len(v) if isinstance(v,list) else v) for k,v in report.items() if k!='protected_input_hashes_unchanged'},indent=2))
