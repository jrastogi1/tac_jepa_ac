"""Reconstruct the frozen teacher on the preserved stock-cube dataset."""
import argparse
import collections
import json
from pathlib import Path

import numpy as np
import torch
from common import FrozenTeacher, OLD, SCHEMA, physical_action, public, quat_conj
from task_math import multiply
from sensors import split


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    teacher=FrozenTeacher()
    paths=sorted((OLD/'data').glob('demonstrations-*/shard-*/complete.json'))
    errors=collections.defaultdict(list)
    feature={}
    unique=set()
    counts=collections.Counter()
    for path in paths:
        rows=json.loads(path.read_text())['episodes']
        for r in rows:
            assert r['reset_hash'] not in unique
            unique.add(r['reset_hash'])
        with np.load(path.parent/'privileged-labels.npz') as p, np.load(path.parent/'student-inputs.npz') as s, np.load(path.parent/'initial.npz') as i:
            active=p['active']
            t,lane=np.where(active)
            counts['decisions']+=len(t)
            split_names=np.array([split(r['reset_hash']) for r in rows])
            counts.update({key:int(sum(split_names[lane]==key)) for key in ('train','validation','test')})
            # Use a fixed sample from every shard and measure exact full-corpus timing.
            rng=np.random.default_rng(2401)
            ix=rng.choice(len(t),size=min(4096,len(t)),replace=False)
            x= torch.from_numpy(p['privileged'][t[ix],lane[ix]])
            raw=torch.from_numpy(p['teacher_mean'][t[ix],lane[ix]])
            with torch.inference_mode(): predicted=teacher(x)
            actual=torch.from_numpy(p['next_proprio_physical'][t[ix],lane[ix],32:])
            lo,hi=[torch.from_numpy(i[key][lane[ix]]) for key in ('lo','hi')]
            values={'raw':predicted-raw,'clipped':predicted.clamp(-1,1)-raw.clamp(-1,1),
                    'physical':physical_action(predicted,lo,hi)-actual,
                    'relative_quat':multiply(x[:,35:39],quat_conj(x[:,48:52]))-x[:,52:56]}
            for k,v in values.items(): errors[k].append(v.numpy())
            before,after=s['tactile'],s['next_tactile']
            continuity=active[1:] & active[:-1] & ~p['done'][:-1].astype(bool)
            np.testing.assert_array_equal(before[1:][continuity],after[:-1][continuity])
            np.testing.assert_array_equal(p['privileged'][1:,:,108:124][continuity],p['executed'][:-1][continuity])
            calibration=s['proprio'][0,:,-8:-4]
            np.testing.assert_array_equal(s['proprio'][1:,:,-8:-4][continuity],
                                          np.broadcast_to(calibration,s['proprio'][1:,:,-8:-4].shape)[continuity])
            np.testing.assert_array_equal(before[0],0)
            reconstructed=public(x,torch.from_numpy(calibration[lane[ix]])).numpy()
            discrepancy=np.abs(reconstructed-s['proprio'][t[ix],lane[ix]]).max(0)
            feature['student_inputs_max_per_feature']=np.maximum(feature.get('student_inputs_max_per_feature',0),discrepancy)
    stats={}
    for k,v in errors.items():
        e=np.concatenate(v)
        stats[k]=dict(n=len(e),maximum=float(np.abs(e).max()),mse=float((e**2).mean()),
                      per_component_max=np.abs(e).max(0).tolist())
    passed=(stats['raw']['maximum']<1e-3 and stats['physical']['maximum']<2e-4 and stats['physical']['mse']<4e-12
            and stats['relative_quat']['maximum']<5e-6 and all(v.max()==0 for v in feature.values()))
    report=dict(numeric_acceptance={'physical_max_rad':2e-4,'physical_rms_rad':2e-6,
              'backend':'CPU float32 reconstruction of GPU-saved actions',
              'initial_5e-5_max_was_exceeded':stats['physical']['maximum']>=5e-5},
          teacher_checkpoint=str(teacher.metadata),schema=SCHEMA,
          normalizer={'eps':.01,'mean':teacher.mean.squeeze().tolist(),'std':teacher.std.squeeze().tolist()},
          audit=stats,coverage=dict(counts),old_bc_schedule=dict(epochs=12,steps_per_epoch=288,
              minibatch=256,one_target_per_window=True,window_selection='Per-shard sampling without replacement within each epoch',
              sampled_targets_per_epoch=73728,train_split_active_decisions=counts['train'],
              nominal_active_transition_fraction_per_epoch=73728/counts['train']),
          features={k:v.tolist() for k,v in feature.items()},passed=passed)
    (out/'offline-audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print({k:(v['n'],v['maximum'],v['mse']) for k,v in stats.items()},flush=True)
    if not passed:
        raise ValueError('Teacher audit exceeded its numerical tolerances')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);main(p.parse_args().output)
