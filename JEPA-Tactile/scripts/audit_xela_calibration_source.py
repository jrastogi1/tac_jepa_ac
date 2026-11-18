"""Audit the pinned public pair without inventing missing fingertip forces."""
import ast
import hashlib
import importlib
import json
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/xela-calibration-source'


class ArraysOnly(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {
            'numpy': {'ndarray', 'dtype'},
            'numpy.core.multiarray': {'_reconstruct', 'scalar'},
            'numpy._core.multiarray': {'_reconstruct', 'scalar'},
            'numpy.core.numeric': {'_frombuffer'},
            'numpy._core.numeric': {'_frombuffer'},
        }
        if name not in allowed.get(module, set()):
            raise ValueError(f'Unsupported pickle global: {module}.{name}')
        return getattr(importlib.import_module(module), name)


def main():
    index = json.loads((SOURCE / 'release-index.json').read_text())
    expected = {r['path']: r['lfs']['oid'] for r in index['files']}
    arrays, hashes = {}, {}
    for name in ('data.pkl', 'forces.pkl'):
        relative = 'pretraining/ball/0/xela/' + name
        path = SOURCE / relative
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected[relative]:
            raise ValueError(f'Pinned official release checksum mismatch: {relative}')
        with path.open('rb') as stream:
            arrays[name] = np.asarray(ArraysOnly(stream).load())
        if arrays[name].dtype.kind not in 'fiu' or not np.isfinite(arrays[name]).all():
            raise ValueError('Expected finite numeric sensor data')
        hashes[relative] = digest
    magnetic, force = arrays['data.pkl'], arrays['forces.pkl']
    utils = ROOT / 'external/tactile-jepa/tactile_ssl/data/xela/utils.py'
    tree = ast.parse(utils.read_text())
    layout = next(ast.literal_eval(node.value) for node in tree.body
                  if isinstance(node, ast.Assign) and
                  any(isinstance(t, ast.Name) and t.id == 'XELA_FLATTEN_ORDER' for t in node.targets))
    fingertips = {k: v for k, v in layout.items() if 'aftc' in k}
    flat_count = sum(v for k, v in layout.items() if 'aftc' not in k)
    report = dict(repo_id=index['repo_id'], revision=index['revision'], recording='pretraining/ball/0',
        source='https://huggingface.co/datasets/facebook/sparsh-skin-dataset',
        file_sha256=hashes, magnetic_shape=list(magnetic.shape), force_shape=list(force.shape),
        frames=int(len(magnetic)), timestamps_aligned=bool(np.array_equal(magnetic[:, 0, 0], force[:, 0, 0])),
        required_taxels=sum(layout.values()), supplied_force_taxels=int(force.shape[1]),
        upstream_flat_patch_taxels=flat_count, curved_fingertip_taxels=fingertips,
        missing_force_taxels=sum(fingertips.values()), full_hand_calibration_available=False,
        evidence='Pinned upstream read_xelaforce_sample skips every aftc curved fingertip patch.',
        upstream_utils_sha256=hashlib.sha256(utils.read_bytes()).hexdigest(),
        vendor_force_units_and_frames_verified_against_tacsl=False,
        calibration_written=False, pretrained_training_started=False,
        next_requirement='Full 368-taxel aligned local-force/magnetic pairs, or documented fingertip calibration plus independent validation; native units, axis/sign conventions and unloaded magnetic baselines must match.')
    (SOURCE / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
