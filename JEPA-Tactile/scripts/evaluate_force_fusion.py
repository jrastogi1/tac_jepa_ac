"""Read-only, augmentation-paired force-versus-proprioception fusion diagnostic."""
import argparse
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import numpy as np
    import torch
    from jepa_tactile.learning.replay import Replay
    from jepa_tactile.learning.training import load_checkpoint
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=ROOT / 'runs/force-jepa-v1')
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    torch.set_num_threads(2)
    _, representation, _ = load_checkpoint(args.run / 'fusion.pt', args.device)
    representation.eval().requires_grad_(False)
    devices = [torch.device(args.device).index or 0] if args.device.startswith('cuda') else []
    report = dict(device=args.device, checkpoint='fusion.pt', batch_size=4, batches=8,
        scope='InfoNCE alignment ablation with identical augmentation randomness; no parameter updates or task-success inference', splits={})
    with torch.inference_mode():
        for split, folder, subset in [('validation', 'fusion_replay', 'validation'),
                                       ('unseen_objects', 'test_objects', 'all')]:
            replay = Replay(seed=1043).load(ROOT / 'data/proposal-v1' / folder, subset)
            losses = {'normal': [], 'zero_tactile': []}
            for i in range(8):
                h, proprio, domain = replay.contrastive(4, args.device)
                for mode in losses:
                    with torch.random.fork_rng(devices=devices):
                        torch.manual_seed(1044 + i)
                        inputs = h if mode == 'normal' else torch.zeros_like(h)
                        losses[mode].append(float(representation.info_nce(inputs, proprio, domain)))
            normal, zero = np.asarray(losses['normal']), np.asarray(losses['zero_tactile'])
            report['splits'][split] = dict(episodes=len(replay.episodes), normal_info_nce=float(normal.mean()),
                zero_tactile_info_nce=float(zero.mean()), paired_error_delta=float((zero - normal).mean()))
    (args.run / 'fusion-ablation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
