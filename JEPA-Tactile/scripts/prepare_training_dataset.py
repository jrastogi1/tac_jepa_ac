"""Create a reproducible collection plan or audit its actual replay files."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def split(group):
    return 'validation' if int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) / 2**32 < .2 else 'train'


def create_plan():
    objects = ['002_master_chef_can', '004_sugar_box', '005_tomato_soup_can',
               '006_mustard_bottle', '008_pudding_box', '010_potted_meat_can',
               '019_pitcher_base', '021_bleach_cleanser', '061_foam_brick',
               '007_tuna_fish_can', '025_mug', '036_wood_block']
    entries = []
    for task, object_id in [('grasp', x) for x in objects] + [('door', 'door'), ('valve', 'valve')]:
        held_out = task == 'grasp' and object_id in objects[-3:]
        desired = ['train', 'train', 'validation', 'train'] * (1 if task == 'grasp' else 2)
        seeds = []
        candidate = 100
        for target in desired:
            while split(f'collection-v1-{task}-{object_id}-{candidate}') != target:
                candidate += 1
            seeds.append(candidate)
            candidate += 1
        entries.append(dict(task=task, object_id=object_id, seeds=seeds,
                            partition='test_objects' if held_out else 'replay',
                            env_config=f'configs/grasp-{object_id}.json' if task == 'grasp' else f'configs/{task}-xela.json'))
    entries.append(dict(task='door', object_id='door', seeds=[0, 6, 22, 26],
                        partition='replay', env_config='configs/door-xela.json',
                        curriculum='reachability_stratified',
                        selection='Normal reset offsets: abs(horizontal)<0.20m; -0.18m<vertical<-0.04m; split fixed before collection'))
    return dict(version='proposal-collection-v1', steps=195, entries=entries,
                expected_episodes=sum(len(e['seeds']) for e in entries),
                domain='force', calibration_available=False,
                test_objects=objects[-3:],
                policies=['contact_teacher', 'contact_teacher_noise_0.01rad',
                          'contact_teacher_noise_0.03rad', 'random_walk'],
                note='Initial coverage pilot; audit before scaling. No claim of task mastery or magnetic-domain transfer.')


def audit(directory, plan_path):
    import numpy as np
    from jepa_tactile.learning.replay import load_episode
    plan = json.loads(plan_path.read_text())
    rows, identities, groups = [], set(), {}
    expected = {(e['partition'], e['task'], e['object_id'], s)
                for e in plan['entries'] for s in e['seeds']}
    curricula = {(e['partition'], e['task'], e['object_id'], s): e.get('curriculum', 'full_workspace')
                for e in plan['entries'] for s in e['seeds']}
    found = set()
    for partition in ('replay', 'test_objects'):
        for path in sorted((directory / partition).glob('*.npz')):
            e = load_episode(path)
            m = e['metadata']
            if m['episode_id'] in identities:
                raise ValueError(f'Duplicate episode: {path}')
            identities.add(m['episode_id'])
            group = m['split_group']
            subset = 'test' if partition == 'test_objects' else split(group)
            if group in groups and groups[group] != subset:
                raise ValueError(f'Reset group crosses splits: {group}')
            groups[group] = subset
            if partition == 'replay' and m['object_id'] in plan['test_objects']:
                raise ValueError(f'Held-out object leaked into replay: {path}')
            key = (partition, m['task'], m['object_id'], m['seed'])
            if key not in expected or key in found:
                raise ValueError(f'Unexpected or repeated planned reset: {key}')
            found.add(key)
            contact = e['contact'] > .5
            active = np.linalg.norm(e['history'], axis=-1) > .01
            contact_changes = int(np.count_nonzero(np.diff(contact.astype(int))))
            rows.append(dict(file=str(path.relative_to(directory)), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                episode_id=m['episode_id'], split_group=group, split=subset, task=m['task'], object_id=m['object_id'],
                seed=m['seed'], policy=m['collection_policy'], domain=m['domain'],
                curriculum=curricula[key],
                transitions=len(e['actions']), horizon4_windows=max(0, len(e['actions']) - 3),
                contact_frames=int(contact.sum()), frames=len(contact), contact_fraction=float(contact.mean()),
                active_taxels=int(active.any(axis=(0, 1)).sum()), contact_changes=contact_changes,
                nominal_force_component_peak=float(np.abs(e['history']).max()),
                joint_position_std_mean=float(e['proprio'][:, :22].std(axis=0).mean()),
                success=m['task_success'], end_reason=m['end_reason'],
                phases=dict(Counter(m['phases'])),
                teacher_uses_privileged_state=m['teacher_uses_privileged_state']))
    counts = dict(Counter(f'{r["split"]}/{r["task"]}' for r in rows))
    quality = []
    for subset in ('train', 'validation', 'test'):
        for task in ('grasp', 'door', 'valve'):
            selected = [r for r in rows if r['split'] == subset and r['task'] == task]
            if selected:
                quality.append(dict(split=subset, task=task, episodes=len(selected),
                    contact_episodes=sum(r['contact_frames'] > 0 for r in selected),
                    transitions=sum(r['transitions'] for r in selected),
                    contact_fraction=sum(r['contact_frames'] for r in selected) / sum(r['frames'] for r in selected),
                    successes=sum(r['success'] for r in selected)))
    warnings = [f'{r["split"]}/{r["task"]}: fewer than two contact-bearing episodes'
                for r in quality if r['contact_episodes'] < 2]
    object_coverage = []
    for object_id, subset in sorted({(r['object_id'], r['split']) for r in rows if r['task'] == 'grasp'}):
        selected = [r for r in rows if r['object_id'] == object_id and r['split'] == subset]
        contacts = sum(r['contact_frames'] > 0 for r in selected)
        object_coverage.append(dict(object_id=object_id, split=subset, episodes=len(selected),
            contact_episodes=contacts, contact_frames=sum(r['contact_frames'] for r in selected),
            transitions=sum(r['transitions'] for r in selected)))
        if not contacts:
            warnings.append(f'{subset}/{object_id}: no measured tactile contact')
    train_contact_groups = {r['split_group'] for r in rows if r['split'] == 'train' and r['contact_frames']}
    dynamics_ready = all(any(r['task'] == task and r['split'] == subset and
                             r['contact_frames'] and r['horizon4_windows'] > 0 for r in rows)
                         for task in ('grasp', 'door', 'valve') for subset in ('train', 'validation'))
    report = dict(complete=found == expected, expected_episodes=len(expected), actual_episodes=len(rows),
        missing=[list(x) for x in sorted(expected - found)], counts=counts, coverage=quality,
        total_transitions=sum(r['transitions'] for r in rows),
        contact_episodes=sum(r['contact_frames'] > 0 for r in rows), episodes=rows,
        stage_readiness=dict(force_native_fusion_minimum_four_contact_groups=len(train_contact_groups) >= 4,
                             force_native_dynamics_contact_in_each_task_split=dynamics_ready,
                             primary_pretrained_magnetic_encoder=False),
        quality_warnings=warnings, object_coverage=object_coverage,
        limitations=['Simulated force domain; primary frozen magnetic Xela path still needs calibration.',
                    'Scripted teachers use privileged state; actor replay excludes object poses/hinge angles.',
                    'Small initial coverage pilot; failures retained; no success-rate benchmark claim.'])
    output = directory / 'manifest.json'
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'episodes'}, indent=2))
    return report


def fusion_view(directory):
    """Keep one contiguous contact-rich segment per independent source episode.

    Dynamics retains full episodes. Slices preserve reset groups and T/T+1
    alignment; never concatenate disconnected contacts into a fake trajectory.
    """
    import numpy as np
    from jepa_tactile.learning.replay import load_episode, save_episode
    manifest = json.loads((directory / 'manifest.json').read_text())
    if not manifest['complete']:
        raise ValueError('Audit the complete collection before preparing fusion data')
    rows = []
    output = directory / 'fusion_replay'
    output.mkdir(exist_ok=True)
    expected = {Path(r['file']).name for r in manifest['episodes']
                if r['split'] != 'test' and r['contact_frames']}
    stale = {p.name for p in output.glob('*.npz')} - expected
    if stale:
        raise ValueError(f'Stale fusion archives require a clean output directory: {sorted(stale)}')
    for row in manifest['episodes']:
        if row['split'] == 'test':
            continue
        path = directory / row['file']
        e = load_episode(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError(f'Source differs from audited manifest: {path}')
        contact = e['contact'] > .5
        padded = np.r_[False, contact, False].astype(int)
        starts = np.flatnonzero(np.diff(padded) == 1)
        stops = np.flatnonzero(np.diff(padded) == -1)
        if not len(starts):
            continue
        longest = int(np.argmax(stops - starts))
        # One adjacent frame on each side keeps contact onset/release context.
        start = max(0, int(starts[longest]) - 1)
        end = min(len(contact) - 1, int(stops[longest]))
        segment = {k: v[start:end + 1].copy() for k, v in e.items()
                   if k in ('history', 'proprio', 'contact')}
        segment.update({k: e[k][start:end].copy() for k in ('actions', 'terminated', 'truncated')})
        segment['bounds'] = e['bounds'].copy()
        segment['metadata'] = {**e['metadata'], 'episode_id': e['metadata']['episode_id'] + '-fusion',
            'source_episode_id': e['metadata']['episode_id'], 'source_sha256': row['sha256'],
            'source_task_success': e['metadata']['task_success'], 'task_success': None,
            'curriculum': row['curriculum'],
            'source_observation_interval_inclusive': [start, end],
            'view': 'longest_contiguous_contact_with_adjacent_frames',
            'phases': e['metadata']['phases'][start:end]}
        if not segment['terminated'][-1]:
            segment['truncated'][-1] = True
        target = output / path.name
        save_episode(target, segment)
        rows.append(dict(file=target.name, split=row['split'], task=row['task'],
                         curriculum=row['curriculum'],
                         source_episode_id=e['metadata']['episode_id'],
                         split_group=e['metadata']['split_group'],
                         source_observation_interval_inclusive=[start, end],
                         frames=len(segment['contact']),
                         contact_frames=int((segment['contact'] > .5).sum())))
    report = dict(episodes=rows, counts=dict(Counter(r['split'] for r in rows)),
                  note='Contact-rich fusion view only; train dynamics on full replay. Same reset splits as source.')
    (output / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'episodes'}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['plan', 'audit', 'fusion-view'])
    p.add_argument('--plan', type=Path, default=ROOT / 'configs/data-collection-v1.json')
    p.add_argument('--directory', type=Path, default=ROOT / 'data/proposal-v1')
    args = p.parse_args()
    if args.command == 'plan':
        args.plan.write_text(json.dumps(create_plan(), indent=2) + '\n')
        print(args.plan)
    elif args.command == 'audit':
        report = audit(args.directory, args.plan)
        sys.exit(0 if report['complete'] else 2)
    else:
        fusion_view(args.directory)
