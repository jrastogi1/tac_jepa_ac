"""Matched placement candidates from archived idealized spatial contacts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def coverage(mask, weights, budget):
    remaining = weights.copy()
    available = np.ones(mask.shape[1], dtype=bool)
    chosen = []
    for _ in range(budget):
        gains = np.einsum('ij,i->j', mask, remaining, dtype=np.float64, optimize=False)
        index = int(np.argmax(np.where(available, gains, -1)))
        chosen.append(index)
        available[index] = False
        remaining[mask[:, index]] = 0.
    return chosen


def training_lane(reset_id):
    return int(hashlib.sha256(reset_id.encode()).hexdigest()[:8], 16) % 100 < 80


def main(data, output, shards):
    banks = ('fixed', 'successive', 'recovery', 'explore')
    sources = [p for b in banks for p in sorted((data / b).glob('shard-*/complete.json'))[:shards]]
    occupancy, frames, motions = [], [], []
    for path in sources:
        meta = json.loads(path.read_text())
        lane = np.array([training_lane(x) for x in meta['reset_ids']])
        with np.load(path.with_name('transitions.npz')) as archive:
            fields = archive['F7'].reshape(meta['ticks'], meta['lanes'], 304, 4)
            active = archive['active'] & lane[None]
            valid = active & ~archive['done'].astype(bool)
            occupied = fields[active][..., 3] > 0
            occupancy.append(occupied.sum(0))
            selected = valid.copy()
            selected[1::3] = False
            selected[2::3] = False
            frames.append(fields[selected][..., 3] > 0)
            q = archive['state'][selected, :4].astype(np.float64)
            after = archive['next_state'][selected, :4].astype(np.float64)
            dot = (q * after).sum(-1) / (np.linalg.norm(q, axis=-1) * np.linalg.norm(after, axis=-1)).clip(1e-9)
            motions.append(2 * np.arccos(np.abs(dot).clip(0, 1)))
    contacts, movement = np.concatenate(frames), np.concatenate(motions)
    counts = np.sum(occupancy, axis=0)
    if not counts.any() or not np.isfinite(movement).all():
        raise ValueError('Invalid contact occupancy or orientation labels')
    order = np.lexsort((np.arange(304), -counts))
    layouts = {}
    for budget in (10, 50):
        uniform = [l * 19 + i for i in range(19) for l in range(16)][:budget]
        least = np.lexsort((np.arange(304), counts))[:budget].tolist()
        controls = dict(uniform=uniform, top=order[:budget].tolist(), least=least,
                        cover=coverage(contacts, np.ones(len(contacts)), budget),
                        motion_cover=coverage(contacts, movement, budget))
        assert all(len(ids) == len(set(ids)) == budget for ids in controls.values())
        layouts[budget] = {
            key: dict(indices=ids, covered_frame_fraction=float(contacts[:, ids].any(1).mean()))
            for key, ids in controls.items()
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_suffix('.tmp')
    pending.write_text(json.dumps(dict(sources=list(map(str, sources)), layouts=layouts,
                                       occupancy=counts.tolist(), coverage_frames=len(contacts),
                                       sensor='idealized contact regions, 16 links × 19 ordered sites'), indent=2)+'\n')
    pending.replace(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--shards-per-bank', type=int, default=2)
    args = parser.parse_args()
    main(args.data, args.output, args.shards_per_bank)
