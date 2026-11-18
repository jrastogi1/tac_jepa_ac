"""Fit the existing full-hand adapter from measured, aligned calibration trials.

No simulator-only inputs, missing-taxel padding, or normalization-based mappings.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def fit_trials(force, magnetic, trial_ids, validation_trials):
    import numpy as np
    import torch
    from jepa_tactile.adapter import MagneticCalibration
    if force.ndim != 3 or force.shape != magnetic.shape or force.shape[1:] != (368, 3):
        raise ValueError('Need paired [samples,368,3] forces and magnetic residuals; partial hands cannot be padded')
    if len(trial_ids) != len(force) or np.asarray(trial_ids).ndim != 1:
        raise ValueError('Each paired sample needs one independent trial ID')
    if not np.isfinite(force).all() or not np.isfinite(magnetic).all():
        raise ValueError('Calibration measurements must be finite')
    ids = np.asarray(trial_ids).astype(str)
    selected = set(map(str, validation_trials))
    if not selected or not selected <= set(ids):
        raise ValueError('Validation trials must be present in the recording')
    validation = np.isin(ids, list(selected))
    if validation.all() or not validation.any():
        raise ValueError('Need disjoint training and validation trials')
    if (~validation).sum() < 4:
        raise ValueError('Not enough training samples to identify an affine map')
    force = torch.as_tensor(force, dtype=torch.float32)
    magnetic = torch.as_tensor(magnetic, dtype=torch.float32)
    train = torch.as_tensor(~validation)
    held_out = torch.as_tensor(validation)
    # Existing adapter rejects deficient excitation of ANY taxel/force axis.
    calibration = MagneticCalibration.fit(force[train], magnetic[train])
    error = calibration(force[held_out]) - magnetic[held_out]
    rmse = error.square().mean(dim=(0, 2)).sqrt()
    scale = magnetic[train].std(dim=0).square().mean(dim=-1).sqrt()
    if (scale <= 1e-9).any():
        raise ValueError('Some taxels have no observable magnetic response in training')
    normalized = rmse / scale
    report = dict(train_trials=sorted(set(ids[~validation])), validation_trials=sorted(selected),
                  train_samples=int(train.sum()), validation_samples=int(held_out.sum()),
                  taxels=368, held_out_rmse_per_taxel=rmse.tolist(),
                  held_out_normalized_rmse_per_taxel=normalized.tolist(),
                  max_normalized_rmse=float(normalized.max()),
                  median_normalized_rmse=float(normalized.median()))
    return calibration, report


def main():
    import numpy as np
    import torch
    torch.set_num_threads(2)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pairs', type=Path, required=True)
    p.add_argument('--validation-trials', nargs='+', required=True)
    p.add_argument('--max-normalized-rmse', type=float, required=True,
                   help='Acceptance limit chosen before fitting; relative to training magnetic variation')
    p.add_argument('--output', type=Path, default=ROOT / 'checkpoints/xela-calibration.npz')
    p.add_argument('--config-output', type=Path, default=ROOT / 'configs/pipeline-calibrated.json')
    args = p.parse_args()
    if not np.isfinite(args.max_normalized_rmse) or args.max_normalized_rmse <= 0:
        p.error('A positive finite validation threshold is required')
    if args.output.suffix != '.npz' or not args.output.resolve().is_relative_to(ROOT.resolve()):
        p.error('Calibration output must be an .npz inside this project for simulator-container access')
    if args.output.exists() or args.config_output.exists():
        p.error('Choose new output paths rather than overwriting an existing calibration/configuration')
    with np.load(args.pairs, allow_pickle=False) as z:
        meta = json.loads(str(z['metadata']))
        required = dict(source='measured', force_units='N', force_frame='taxel_local_tacsl',
                        magnetic_preprocessing='baseline_subtracted_native',
                        taxel_order='XELA_FLATTEN_ORDER')
        for key, value in required.items():
            if meta.get(key) != value:
                raise ValueError(f'Measurement provenance must declare {key}={value!r}')
        if not meta.get('recording_reference'):
            raise ValueError('A measurement/source reference is required')
        calibration, report = fit_trials(z['force'], z['magnetic_residual'], z['trial_id'], args.validation_trials)
    report.update(source_sha256=hashlib.sha256(args.pairs.read_bytes()).hexdigest(),
                  measurement_metadata=meta, validation_threshold=args.max_normalized_rmse,
                  accepted=report['max_normalized_rmse'] <= args.max_normalized_rmse,
                  note='Held-out affine fit test; this alone does not validate TacSL physical force accuracy or downstream transfer')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix('.report.json').write_text(json.dumps(report, indent=2) + '\n')
    if not report['accepted']:
        raise ValueError('Held-out calibration error exceeds the declared threshold; no calibration or training config written')
    # Keep the config usable on host and in the project-bound simulator container.
    relative = args.output.resolve().relative_to(ROOT.resolve())
    np.savez_compressed(args.output, matrix=calibration.matrix.numpy(), bias=calibration.bias.numpy(),
                        metadata=np.array(json.dumps(report)))
    cfg = json.loads((ROOT / 'configs/pipeline-proposal.json').read_text())
    cfg['model']['calibration_path'] = str(relative)
    args.config_output.parent.mkdir(parents=True, exist_ok=True)
    args.config_output.write_text(json.dumps(cfg, indent=2) + '\n')
    print(json.dumps(dict(calibration=str(args.output), config=str(args.config_output),
                          max_normalized_rmse=report['max_normalized_rmse']), indent=2))


if __name__ == '__main__':
    main()
