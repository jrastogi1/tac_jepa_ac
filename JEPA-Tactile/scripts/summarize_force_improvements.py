"""Summarize completed v2 artifacts without treating missing trials as failures."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from jepa_tactile.learning.replay import load_episode, split_name
    from jepa_tactile.learning.robot_prior import finger_contact
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT / 'runs/force-jepa-v2')
    args = parser.parse_args()
    run = args.run
    report = {'scope': 'Small simulation pilot; teacher success is separate from actor-only control.',
              'demonstrations': [], 'prediction': {}, 'observable_prediction': {}, 'control': {}, 'missing': []}
    if (run / 'world.pt').exists():
        old = torch.load(ROOT / 'runs/force-jepa-v1/world.pt', map_location='cpu', weights_only=False)
        new = torch.load(run / 'world.pt', map_location='cpu', weights_only=False)
        frozen = old['representation'].keys() == new['representation'].keys() and all(
            torch.equal(value, new['representation'][key]) for key, value in old['representation'].items())
        assert frozen, 'Representation changed; matched latent-space comparison is invalid'
        report['checkpoint_checks'] = dict(representation_exactly_unchanged=frozen,
            additional_dynamics_steps=new['steps'], source_dynamics_steps=old['steps'],
            new_model_tensors=[key for key in new['world_model'] if key not in old['world_model']])
        del old, new
    for path in sorted((ROOT / 'data/progress-v2').glob('*.npz')):
        episode = load_episode(path)
        meta = episode['metadata']
        report['demonstrations'].append(dict(
            file=str(path.relative_to(ROOT)), actions=len(episode['actions']),
            split=split_name(meta['split_group']), success=meta['task_success'],
            teacher_uses_privileged_state=meta['teacher_uses_privileged_state']))
    for version in ('v1', 'v2'):
        path = run / f'prediction-{version}-h8.json'
        if path.exists():
            source = json.loads(path.read_text())
            report['prediction'][version] = {
                split: {mode: errors['multistep_l1'] for mode, errors in values['errors'].items()}
                for split, values in source['splits'].items() if 'errors' in values}
            report['observable_prediction'][version] = {
                split: {mode: {key.replace('_by_horizon', ''): sum(errors) / len(errors)
                    for key, errors in metrics.items()} for mode, metrics in values['observable_errors'].items()}
                for split, values in source['splits'].items() if 'observable_errors' in values}
        else:
            report['missing'].append(str(path.relative_to(ROOT)))
    for task in ('grasp', 'door', 'valve'):
        report['control'][task] = {}
        for kind in ('baseline', 'hybrid', 'prior'):
            directory = run / f'baseline-full-{task}' if kind == 'baseline' else run / 'evaluation' / task / kind
            paths = list(directory.glob('evaluate-*.json'))
            if not paths:
                report['missing'].append(str(directory.relative_to(ROOT)))
                continue
            trials = []
            for path in sorted(paths):
                result = json.loads(path.read_text())
                for entry in result['episodes']:
                    row = {k: entry.get(k) for k in ('seed', 'success', 'total_control_steps',
                        'exploration_steps_to_first_contact', 'final_evaluator_diagnostics')}
                    row['phase_counts'] = dict(Counter(d['phase'] for d in entry.get('controller_diagnostics', [])))
                    candidates = [p for p in directory.glob('*.npz') if p.stem.endswith(f"-{entry['seed']}")]
                    if len(candidates) == 1:
                        episode = load_episode(candidates[0])
                        contacts = finger_contact(torch.as_tensor(episode['history'])).numpy().astype(bool)
                        row.update(finger_contact_frames=int(contacts.any(-1).sum()),
                            opposing_finger_frames=int((contacts[:, 0] & contacts[:, 1:].any(-1)).sum()),
                            max_palm_height_m=float(episode['proprio'][:, 46].max()))
                    trials.append(row)
            report['control'][task][kind] = trials
    followup = ROOT / 'runs/force-jepa-v3'
    prediction = followup / 'prediction-v3-h8.json'
    if prediction.exists():
        source = json.loads(prediction.read_text())
        reference = torch.load(ROOT / 'runs/force-jepa-v1/world.pt', map_location='cpu', weights_only=False)
        candidate = torch.load(followup / 'world.pt', map_location='cpu', weights_only=False)
        unchanged = reference['representation'].keys() == candidate['representation'].keys() and all(
            torch.equal(value, candidate['representation'][key]) for key, value in reference['representation'].items())
        assert unchanged, 'Follow-up representation changed'
        del reference, candidate
        report['gradient_separated_followup'] = {'prediction': {
            split: {mode: errors['multistep_l1'] for mode, errors in values['errors'].items()}
            for split, values in source['splits'].items() if 'errors' in values},
            'representation_exactly_unchanged': unchanged, 'additional_dynamics_steps': 1000,
            'grasp_trials': [
                {key: trial.get(key) for key in ('success', 'seed', 'final_evaluator_diagnostics')}
                for path in (followup / 'evaluation/grasp/hybrid').glob('evaluate-*.json')
                for trial in json.loads(path.read_text())['episodes']]}
    report['complete'] = not report['missing']
    (run / 'improvement-results.json').write_text(json.dumps(report, indent=2) + '\n')
    lines = ['# Force-JEPA failure diagnosis and corrective pilot', '',
        'The original online trials had no finger contact. Full-length reruns also failed all three tasks: '
        'grasp did not lift, door did not rotate the handle, and valve did not establish contact.', '',
        'In the full-length grasp baseline the controller spent 164 actions in its transport phase '
        'although the evaluator never detected an object lift. Its phase switch used palm height without '
        'confirming a grasp. The corrective guard requires sustained thumb-plus-finger contact and closure, '
        'and recovers when that opposition is lost.', '',
        'Changes: explicit workspace search, closing and opposing-finger confirmation, contact-loss recovery, '
        'task-specific geometric reference paths, train-only servo fitting plus robot forward kinematics, '
        'a persistence-initialized latent residual, finger-contact heads, and event/task-balanced replay. '
        'The trained force-JEPA/fusion representation remains frozen so this experiment isolates dynamics and control changes.', '',
        'Four additional physical simulation rollouts were recorded from an object-aware scripted pick teacher. '
        'They include successful and failed attempts; canonical episode-group splits keep the independent validation rollout out of training. '
        'Teacher success does not establish learned control success.', '',
        '## Matched eight-step latent prediction', '',
        '| Split | v1 L1 | v2 L1 | Persistence L1 |', '| --- | ---: | ---: | ---: |']
    for split, values in report['prediction'].get('v2', {}).items():
        old = report['prediction'].get('v1', {}).get(split, {})
        lines.append(f"| {split} | {old.get('normal', float('nan')):.4f} | {values['normal']:.4f} | {values['persistence']:.4f} |")
    lines += ['', '## Observable robot prediction', '',
        'Mean palm-position error over the same eight imagined steps. The revised result includes the explicit '
        'robot model; any improvement here cannot be attributed solely to JEPA.', '',
        '| Split | v1 error (m) | v2 error (m) | Persistence (m) |', '| --- | ---: | ---: | ---: |']
    for split, values in report['observable_prediction'].get('v2', {}).items():
        old = report['observable_prediction'].get('v1', {}).get(split, {}).get('normal', {})
        lines.append(f"| {split} | {old.get('palm_position_l2_m', float('nan')):.4f} | "
            f"{values['normal']['palm_position_l2_m']:.4f} | {values['persistence']['palm_position_l2_m']:.4f} |")
    lines += ['', '## Full-length control', '', '| Task | Original CEM | Revised CEM + prior | Prior only |',
        '| --- | --- | --- | --- |']
    def outcome(trials):
        return f"{sum(bool(t['success']) for t in trials)}/{len(trials)}" if trials else 'Pending or unavailable'
    for task, values in report['control'].items():
        lines.append(f"| {task} | {outcome(values.get('baseline', []))} | {outcome(values.get('hybrid', []))} | {outcome(values.get('prior', []))} |")
    lines += ['', 'Measured progress on the diagnostic reset (seed 10000):', '',
        '| Controller | Object lifted | Door latch released | Door opening | Valve clockwise |',
        '| --- | --- | --- | ---: | ---: |']
    for kind, label in (('baseline', 'Original'), ('hybrid', 'Revised CEM + prior'), ('prior', 'Prior only')):
        trials = [report['control'][task].get(kind, []) for task in ('grasp', 'door', 'valve')]
        if all(trials):
            grasp, door, valve = [trial[0]['final_evaluator_diagnostics'] for trial in trials]
            lines.append(f"| {label} | {grasp['ever_lifted']} | {door['latch_released']} | "
                f"{math.degrees(door['door_angle_rad']):.1f}° | {math.degrees(valve['clockwise_angle_rad']):.1f}° |")
    door_target = math.degrees(json.loads((ROOT / 'configs/door-xela.json').read_text())['door_threshold'])
    valve_target = math.degrees(json.loads((ROOT / 'configs/valve-xela.json').read_text())['success_angle'])
    lines += ['', f"Door opening must reach {door_target:.0f}° and valve rotation {valve_target:.0f}°; "
        'releasing the latch or making a partial turn is not full task success.', '']
    valve_hybrid = report['control']['valve'].get('hybrid', [])
    if valve_hybrid and set(valve_hybrid[0]['phase_counts']) == {'acquire'}:
        lines += ['The revised valve trial remained in acquisition for the whole episode. Its partial rotation '
            'was produced during search, not sustained tracking of the intended turning trajectory. '
            'Phase labels and actual task progress must be assessed separately.', '']
    if 'gradient_separated_followup' in report:
        values = report['gradient_separated_followup']
        lines += ['', '## Follow-up: separate auxiliary gradients', '',
            'The first revision improved robot-state prediction but worsened held-out latent prediction. '
            'A second model therefore starts again from the original checkpoint with a zero residual and trains '
            '1,000 updates with observable-head gradients stopped at the predicted latents. '
            'Latent dynamics receives teacher-forced and autoregressive latent losses only.', '',
            '| Split | Follow-up latent L1 | Persistence |', '| --- | ---: | ---: |']
        for split, metrics in values['prediction'].items():
            lines.append(f"| {split} | {metrics['normal']:.4f} | {metrics['persistence']:.4f} |")
        lines += ['', f"Follow-up full-length grasp: **{outcome(values['grasp_trials'])}**. "
            'Door and valve have not been rerun with this second checkpoint. '
            'Artifacts: `runs/force-jepa-v3/`.', '']
        val = values['prediction'].get('validation', {})
        if val.get('normal', float('inf')) < val.get('persistence', 0.):
            lines += ['The gradient-separated **v3 checkpoint is preferred for prediction**: it beats persistence '
                'on the validation comparison, unlike v2. The v2 control outcomes above remain a diagnostic '
                'of that earlier checkpoint. The encoder and fusion tensors are exactly unchanged in both revisions.', '']
    lines += ['', 'The prior-only comparison uses the same tactile/proprioceptive inputs and geometric reference paths '
        'without learned model selection. Door and valve paths encode nominal task geometry. '
        'No actor receives simulator object poses, actual hinge/valve angles, reward, or success flags. '
        'Evaluator-only diagnostics are stored after control. Physics, reset distributions and success thresholds are unchanged.', '',
        'These are single-seed diagnostic trials, not success-rate estimates or proof that JEPA is necessary. '
        'The original tactile JEPA had low pooled rank on its small diagnostic set; representation improvement '
        'and broader held-out-seed evaluation remain separate follow-up experiments.', '',
        f"Report complete: **{report['complete']}**. Full metrics: `runs/force-jepa-v2/improvement-results.json`.", '',
        'Reproduce: `sbatch scripts/train_force_improvements.sbatch`, then submit '
        '`scripts/evaluate_force_improvements.sbatch` with an `afterok` dependency on that training job. '
        'Regenerate this report with `.venv-jai/bin/python scripts/summarize_force_improvements.py`.', '']
    if 'gradient_separated_followup' in report:
        lines += ['The follow-up training/evaluation command is `sbatch scripts/train_force_separated.sbatch`. '
            'Its grasp evaluation uses the resulting `runs/force-jepa-v3/world.pt` with '
            '`scripts/pipeline.py evaluate --task grasp --episodes 1 --steps 200 --seed 10000` '
            'and the matching `runs/force-jepa-v3/config.json`.', '']
    (ROOT / 'docs/force-jepa-improvements.md').write_text('\n'.join(lines))
    (ROOT / 'docs/force-jepa-improvements.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'complete': report['complete'], 'missing': report['missing'],
        'demonstration_successes': sum(d['success'] for d in report['demonstrations'])}, indent=2))


if __name__ == '__main__':
    main()
