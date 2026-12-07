"""Train and select a tactile LeWM on grasp-disjoint native Isaac Gym trajectories."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from jepa_tactile.reorientation.lewm_jai import TactileLeWM, sigreg


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(data, path):
    temporary = path.with_suffix('.tmp')
    torch.save(data, temporary)
    temporary.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path('runs/gym-equivalent-v1'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--collection', type=Path, help='Fresh episode shards collected at full action scale')
    p.add_argument('--updates', type=int, default=24000)
    p.add_argument('--device', default='cuda')
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--seed', type=int, default=3072)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    model = TactileLeWM().to(a.device)
    protocol = json.loads((a.source / 'protocol.json').read_text())
    if a.collection:
        manifest_path = a.collection/'manifest.json'
        collection = json.loads(manifest_path.read_text())
        assert collection['backend'] == 'native-isaacgym'
        assert collection['protocol_sha256'] == digest(a.source/'protocol.json')
        assert collection['bank_sha256'] == protocol['hashes']['bootstrap/stable-grasps.pt']
        sets = {}
        for name in ('train','validation'):
            frames, actions = [], []
            for shard in collection['shards']:
                if shard['split'] != name:
                    continue
                path = a.collection/shard['file']
                assert digest(path) == shard['sha256']
                with np.load(path) as f:
                    assert set(f['grasp_id']).issubset(protocol['grasp_groups'][name])
                    frames.append(torch.from_numpy(f['frames']))
                    actions.append(torch.from_numpy(f['actions']))
            raw = torch.cat(frames).to(a.device)
            acts = torch.cat(actions).to(a.device)
            assert raw.shape[1:] == (51,16,3) and acts.shape == (len(raw),50,4)
            assert torch.isfinite(raw).all() and torch.isfinite(acts).all()
            if name == 'train':
                stats = model.transform(raw).flatten(0,1)
                model.center.copy_(stats.mean(0))
                model.scale.copy_(stats.std(0).clamp_min(.1))
                del stats
            sets[name] = (raw.unfold(1, model.context+1, 1).movedim(-1,2).flatten(0,1),
                          acts.unfold(1, model.context, 1).movedim(-1,2).flatten(0,1))
        data_hash = digest(manifest_path)
        index_hash = None
        scale = collection['action_scale']
    else:
        data = a.source / 'shared/transitions.npz'
        index = a.source / 'temporal/index.npz'
        audit = json.loads(index.with_name('audit.json').read_text())
        data_hash = digest(data)
        assert data_hash == protocol['hashes']['shared/transitions.npz'] == audit['dataset_sha256']
        assert protocol['backend'] == 'native-isaacgym'
        with np.load(index) as idx, np.load(data) as f:
            rows = idx['action_rows'][:, :model.context]
            split, grasp, episode = f['split'], f['grasp_id'], f['episode_id']
            frame = f['observations'][:, -1]
            following = f['next_observations'][:, -1]
            actions = f['actions']
            sets = {}
            for name in ('train', 'validation'):
                seq = rows[(rows[:, -1] >= 0) & (split == name)]
                assert (split[seq] == name).all() and (episode[seq] == episode[seq[:, :1]]).all()
                assert set(grasp[seq].ravel()).issubset(protocol['grasp_groups'][name])
                assert np.array_equal(following[seq[:, :-1]], frame[seq[:, 1:]])
                states = np.concatenate([frame[seq], following[seq[:, -1:]]], axis=1)
                sets[name] = tuple(torch.as_tensor(x, device=a.device) for x in (states, actions[seq]))
            stats = model.transform(torch.from_numpy(frame[split == 'train']))
            model.center.copy_(stats.mean(0))
            model.scale.copy_(stats.std(0).clamp_min(.1))
        index_hash = digest(index)
        scale = .15
    manifest = dict(seed=a.seed, updates=a.updates, batch=a.batch, dataset_sha256=data_hash,
                    collection=str(a.collection) if a.collection else None, index_sha256=index_hash, native_action_scale=scale, context=model.context,
                    training_windows=len(sets['train'][0]), validation_windows=len(sets['validation'][0]),
                    sigreg_weight=.09, projections=1024, knots=17, source='https://github.com/lucas-maes/le-wm',
                    torch=torch.__version__, device=torch.cuda.get_device_name() if a.device=='cuda' else a.device)
    (a.out/'config.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=.001)
    valid_rng = np.random.default_rng(732)
    vi = valid_rng.choice(len(sets['validation'][0]), size=min(1024,len(sets['validation'][0])), replace=False)
    best = float('inf')
    for step in range(1, a.updates+1):
        frames, act = sets['train']
        ix = torch.randint(len(frames), (a.batch,), device=a.device)
        z = model.encode(frames[ix])
        pred = F.mse_loss(model.predict(z[:, :-1], act[ix]), z[:, 1:])
        reg = sigreg(z)
        loss = pred + .09 * reg
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        warm = min(500, max(1, a.updates//20))
        progress = max(0., (step-warm)/max(1, a.updates-warm))
        opt.param_groups[0]['lr'] = 5e-5 * min(1., step/warm) * (.05+.95*(1+math.cos(math.pi*progress))/2)
        opt.step()
        if step == 1 or step % 500 == 0 or step == a.updates:
            # Identical examples and SIGReg projections for every validation checkpoint.
            values = []
            with torch.random.fork_rng(devices=[torch.cuda.current_device()] if a.device=='cuda' else []), torch.no_grad():
                torch.manual_seed(742)
                for batch in np.array_split(vi, 8):
                    frames, act = (v[batch] for v in sets['validation'])
                    z = model.encode(frames)
                    pred_z = model.predict(z[:, :-1], act)
                    values.append([F.mse_loss(pred_z, z[:, 1:]).item(), sigreg(z).item(),
                                   F.mse_loss(z[:, :-1], z[:, 1:]).item(),
                                   F.mse_loss(model.predict(z[:, :-1], act.roll(1,0)), z[:, 1:]).item(),
                                   z.std(0).mean().item()])
            mse, gaussian, persist, shuffle, std = np.mean(values, axis=0).tolist()
            score = mse + .09*gaussian
            record = dict(step=step, validation_loss=score, mse=mse, sigreg=gaussian,
                          persistence_mse=persist, shuffled_action_mse=shuffle, latent_std=std)
            checkpoint = dict(model=model.state_dict(), step=step, config=manifest, validation=record)
            if score < best:
                save(checkpoint, a.out/'best.pt')
                best = score
            save(dict(**checkpoint, optimizer=opt.state_dict()), a.out/'latest.pt')
            with (a.out/'metrics.jsonl').open('a') as file:
                file.write(json.dumps(record)+'\n')
            print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
