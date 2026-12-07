"""Reconstruct prior performance, action scales, and the 16-degree probe protocol."""
import json
from pathlib import Path

import numpy as np
import torch
from shared import DIAG, OLD, O2, P0, PRIOR, RUN, TEACHER, atomic, physical_action
from clone import restore
from sensors import split


def read(path):
    return json.loads(path.read_text())


def summarize(series):
    x=np.concatenate(series,axis=0).reshape(-1)
    magnitudes=np.abs(x)
    return dict(n=len(x),mean=float(x.mean()),std=float(x.std()),median=float(np.median(x)),
                abs_quantiles=np.quantile(magnitudes,[.5,.9,.95,.99]).tolist(),
                outside={str(t):float((magnitudes>t).mean()) for t in (1,2,5,10)},
                physically_saturated=float((magnitudes>=1).mean()))


def distribution(traces):
    values=[]
    for path in traces:
        with np.load(path) as f:
            row=f['trace']
        values.append(row)
    if not values:
        return None
    rows=np.concatenate([a[a[:,:,6].astype(bool)] for a in values])
    angular=np.linalg.norm(rows[:,7:10],axis=-1)
    return dict(decisions=len(rows),mean_goal_error_deg=float(np.rad2deg(rows[:,0]).mean()),
                stationary_under_0_15_rad_per_s=float((angular<.15).mean()),
                within_5deg=float((rows[:,0]<=np.deg2rad(5)).mean()),
                saturation=float(rows[:,2].mean()),mean_angular_speed_rad_s=float(angular.mean()))


def main():
    torch.set_num_threads(2)
    raw_prior=read(PRIOR/'results.json')
    retained=['oracle-teacher','factor-16','O0-400','O1-400','O2-400','O3-400','O4-400','OD1-400','OD4-400','OD5-400',
              'LD1-M0-F1-800','relaxed-F6-20deg-200']
    recover=[f'{sensor}-first-200-recover-{t}' for sensor in ('OD1','OD5') for t in (25,120)]
    baseline=dict(checkpoints=dict(original_teacher=str(TEACHER),privileged_clone=str(P0),relative_student=str(O2),
                   latent_teacher=read(PRIOR/'qualified-factor.json')['checkpoint']),
                   prior_panels={k:raw_prior['evaluations'][k] for k in retained+recover if k in raw_prior['evaluations']},
                   prior_dataset=read(PRIOR/'dataset.json'),full_ppo_stop=read(PRIOR/'baseline.json')['r3'])
    atomic(RUN/'baseline.json',baseline)
    corpus=sorted((OLD/'data').glob('demonstrations-*/shard-*/complete.json'))
    if not corpus:
        raise RuntimeError('Archived teacher dataset missing')
    clone=restore(P0,'cpu')
    sample={}
    probe=[]
    probe_initial=[]
    rng=np.random.default_rng(42)
    action_rng=np.random.default_rng(6195)
    for key in corpus:
        meta=read(key)
        episodes=meta['episodes']
        ids=[i for i,row in enumerate(episodes) if split(row['reset_hash'])=='test']
        with np.load(key.parent/'privileged-labels.npz') as f, np.load(key.parent/'initial.npz') as init:
            obs,teacher,active=f['privileged'],f['teacher_mean'],f['active']
            t,j=np.where(active[:,ids])
            j=np.asarray(ids)[j] if ids else j
            keep=t+29<len(obs)
            t,j=t[keep],j[keep]
            select=rng.permutation(len(t))[:6000]
            x=obs[t[select],j[select]]
            if len(x):
                from shared import angle
                probe.extend(torch.rad2deg(angle(torch.from_numpy(x[:,35:39]),torch.from_numpy(x[:,48:52]))).tolist())
                probe_initial.extend(torch.rad2deg(angle(torch.from_numpy(x[:,35:39]),
                                                torch.from_numpy(obs[0,j[select],35:39]))).tolist())
            p,l=np.where(active)
            pick=action_rng.permutation(len(p))[:12000]
            ti,la=p[pick],l[pick]
            o=torch.from_numpy(obs[ti,la])
            y=torch.from_numpy(teacher[ti,la])
            lo,hi=[torch.from_numpy(init[k][la]) for k in ('lo','hi')]
            with torch.inference_mode():
                out=clone(o)
                predicted,physical=physical_action(out,lo,hi),physical_action(y,lo,hi)
                row=dict(teacher_raw=y.numpy(),teacher_clipped=y.clamp(-1,1).numpy(),teacher_target_rad=physical.numpy(),
                         clone_raw=out.numpy(),clone_target_rad=predicted.numpy(),
                         raw_sq=(out-y).square().numpy(),joint_sq=(predicted-physical).square().numpy(),
                         penalty=(-.0002*y.square().sum(-1)).numpy())
            for k,v in row.items():
                sample.setdefault(k,[]).append(v)
    cases=dict(raw_actions={k:summarize(v) for k,v in sample.items() if k not in ('raw_sq','joint_sq','penalty')},
                raw_rmse=float(np.sqrt(np.concatenate(sample['raw_sq']).mean())),
                physical_target_rmse_rad=float(np.sqrt(np.concatenate(sample['joint_sq']).mean())),
                original_teacher_raw_penalty_mean=float(np.concatenate(sample['penalty']).mean()),
                teacher_states=sum(map(len,sample['teacher_raw'])))
    old_probe=read(OLD/'representation-probes.json')
    probe_summary=dict(archived_task='relative quaternion from an eight-frame tactile window',
                       comparisons={k:v['test']['relative_orientation'] for k,v in old_probe['models'].items()},
                       sampled_constant_goal_deg=float(np.mean(probe)),sampled_constant_initial_deg=float(np.mean(probe_initial)),
                       test_samples=len(probe),same_archived_sampling_rule=True)
    prior=PRIOR/'online'/'O0'
    checkpoint=torch.load(prior/'iter-00400.pt',map_location='cpu',weights_only=True)
    optimizer=checkpoint['optimizer']
    row=json.loads((prior/'training.jsonl').read_text().splitlines()[-1])
    config=checkpoint['manifest']
    clips={str(m):sum((1 for _ in g['params'])) for m,g in enumerate(optimizer['param_groups'])}
    counts=dict(config=config,last=row,actual_checkpoint_totals=checkpoint['accounting'],
                optimizer_groups=[{k:v for k,v in g.items() if k!='params'} for g in optimizer['param_groups']],
                optimizer_tensors=clips,nominal_timesteps_per_minibatch=config['envs']*config['rollout']//config['minibatches'],
                padded_timesteps=0)
    measures={}
    for tag,arm in [('teacher','oracle-teacher'),('late_recurrent_full_state','O0-400'),
                    ('early_recurrent_full_state','O0-first-50'),('oracle_relative','O2-400')]:
        measures[tag]=distribution(sorted((PRIOR/'evaluations'/arm).glob('shard-*/trace.npz')))
    measures['privileged_clone']=distribution(sorted((DIAG/'rollouts/P1-raw-raw').glob('shard-*/trace.npz')))
    atomic(RUN/'retrospective.json',dict(actions=cases,probe=probe_summary,prior_optimization=counts,
                                        rollout_distributions=measures))
    tracked={}
    for root in (PRIOR/'estimates',DIAG/'estimators'):
        for p in root.glob('*/complete.json'):
            d=read(p)
            if 'test' in d:
                tracked[f'{root.parent.name}/{p.parent.name}']=dict(source=str(p),validation=d['validation'],test=d['test'])
    atomic(RUN/'archived-estimators.json',tracked)
    print('Audit',cases['teacher_states'],'teacher states',len(tracked),'estimator records',flush=True)


if __name__=='__main__':
    main()
