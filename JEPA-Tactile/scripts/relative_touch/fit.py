"""Distill a frozen R87 motor on the stock fixed-goal public tactile corpus."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.precision_stock_ppo.task_math import multiply
from scripts.relative_touch.policy import ARMS, R87, initialize, distill_loss, load_policy, rotation_columns
from scripts.spatial_tactile.models import load_student

DATA = Path('runs/spatial-tactile-online-distillation/data/fixed')
OUT = Path('runs/relative-touch-so3/fit')


@torch.no_grad()
def read_corpus(shards, teacher, device, information=None, wide=False):
    """Combine first-episode active prefixes, preserving the archived trajectory ID."""
    buffers = {name: [] for name in ('touch', 'actions', 'goal', 'teacher', 'active')}
    if information is not None:
        buffers['diagnostic'] = []
    ids = []
    for shard in shards:
        parents = json.loads(shard.with_name('complete.json').read_text())['reset_ids']
        with np.load(shard) as pack:
            common = torch.from_numpy(pack['common'])
            calibration = common[0, :, 66:70]
            goal = F.normalize(multiply(common[0, :, 70:74], calibration * calibration.new_tensor([1,-1,-1,-1])),dim=-1)
            axis_mag = goal[:, 1:].norm(dim=-1)
            degrees = torch.rad2deg(2*torch.atan2(axis_mag, goal[:, 0].abs()))
            # The axis of a zero rotation is undefined. Include it as an ID hold.
            kept = ((degrees < 1e-3) | (goal[:, 3].abs() <= .8*axis_mag+1e-7)) & (degrees <= 175.0001)
            if wide:
                kept.fill_(True)
            ids += [p for p,k in zip(parents, kept.tolist()) if k]
            common = common[:, kept].to(device)
            states = torch.from_numpy(pack['privileged'][:, kept.numpy(), 52:56]).to(device)
            if information is not None:
                buffers['diagnostic'].append(torch.cat((common[:,:,:32],rotation_columns(states)),dim=-1).half())
            force = torch.from_numpy(pack['F1'][:, kept.numpy()]).to(device).float()
            # R87's 76 public teacher fields + F1 + object times inverse goal.
            teacher_in = torch.cat((common,force,states),-1)
            features, _ = teacher.memory(teacher.embedding(teacher_in))
            if not buffers['teacher']:
                prefix = teacher_in[:32, :32].contiguous()
                hidden = teacher.initial(prefix.shape[1], device)
                batch = teacher.sequence(prefix, hidden)[0][0]
                outputs = []
                for frame in prefix.unbind(0):
                    output, hidden = teacher.sequence(frame[None], hidden)
                    outputs.append(output[0])
                streamed = torch.cat(outputs)
                error = (batch - streamed).abs()
                print("shadow recurrence parity", json.dumps(dict(
                    max_abs=float(error.max()), mean_abs=float(error.mean()),
                    p95_abs=float(error.quantile(.95)), fp32=True, tf32=False)), flush=True)
                torch.testing.assert_close(batch, streamed, rtol=2e-4, atol=2e-4)
            buffers['teacher'].append(features.half())
            buffers['actions'].append(common[:, :, 32:48].half())
            buffers['goal'].append(goal[kept].to(device))
            buffers['active'].append(torch.from_numpy(pack['active'][:, kept.numpy()]).bool().to(device))
            buffers['touch'].append(torch.from_numpy(pack['F6'][:, kept.numpy()]).to(device))
    corpus = {k: torch.cat(v,dim=0 if k=='goal' else 1) for k,v in buffers.items()}
    if len(set(ids)) != len(ids) or (~corpus['active'][:-1] & corpus['active'][1:]).any():
        raise ValueError('Physical reset ID or valid-prefix integrity failure')
    # Only active prefixes participate in losses. Watch for bad archived values.
    for key in ('touch','teacher','goal','actions'):
        if not corpus[key].isfinite().all():
            raise ValueError(f'Non-finite {key} in source corpus')
    return corpus, ids


def block(pack, lanes, t, length):
    sl = slice(t, t+length)
    touch = pack['touch'][sl,lanes].float()
    previous = pack['actions'][sl,lanes].float()
    target = pack['teacher'][sl,lanes].float()
    goal = pack['goal'][lanes].expand(len(touch),-1,-1)
    elapsed = (torch.arange(t,t+len(touch), device=touch.device, dtype=touch.dtype)/600)[:,None,None].expand(-1,len(lanes),-1)
    diagnostic = pack['diagnostic'][sl,lanes].float() if 'diagnostic' in pack else None
    return (touch,previous,goal,elapsed,diagnostic), target, pack['active'][sl,lanes]


@torch.no_grad()
def evaluate(net,pack,teacher):
    total = torch.zeros(3,device=pack['touch'].device)
    for lanes in torch.arange(len(pack['goal']),device=total.device).split(48):
        h = None
        for t in range(0,len(pack['touch']),24):
            (*x, extra), y, keep = block(pack,lanes,t,24)
            z,h = net.latent(*x,h,extra=extra)
            z,y = z[keep],y[keep]
            a,b = net.readout(z),teacher.motor(y).tanh()
            total += torch.stack(((a-b).square().mean(-1).sum(), (z-y).square().mean(-1).sum(), keep.sum()))
    a,h,n = total.tolist()
    return dict(action_rmse=(a/n)**.5,hidden_rmse=(h/n)**.5,active=int(n))


def run(a):
    device = torch.device(a.device)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    teacher,_ = load_student(R87,device)
    teacher.requires_grad_(False)
    paths = sorted(DATA.glob('shard-*/transitions.npz'))
    if len(paths) < a.shards+3:
        raise ValueError('Need separated training/development/test shards')
    train,train_ids = read_corpus(paths[:a.shards],teacher,device,a.information,a.wide)
    if a.label_fraction < 1:
        generator = torch.Generator().manual_seed(9000+a.seed)
        subset = torch.randperm(len(train_ids), generator=generator)[:max(1, math.ceil(len(train_ids)*a.label_fraction))]
        train = {k:v[subset] if k=='goal' else v[:,subset] for k,v in train.items()}
        train_ids = [train_ids[i] for i in subset.tolist()]
    dev,dev_ids = read_corpus(paths[-3:-2],teacher,device,a.information,a.wide)
    test,test_ids = read_corpus(paths[-2:],teacher,device,a.information,a.wide)
    assert not (set(train_ids)&set(dev_ids) or set(train_ids)&set(test_ids) or set(dev_ids)&set(test_ids))
    print('corpus', [len(x) for x in (train_ids,dev_ids,test_ids)],flush=True)
    out = a.output/f'seed-{a.seed}'
    out.mkdir(parents=True,exist_ok=True)
    manifest = dict(seed=a.seed, training_episodes=train_ids, development_episodes=dev_ids,test_episodes=test_ids,
                    optimizer_steps=a.steps,batch=a.batch,block=24,teacher=str(R87),
                    training_shards=[str(p) for p in paths[:a.shards]],max_abs_axis_z=.8,max_angle_deg=175,
                    predictor_input=['F6', 'last_bounded_command', 'requested_world_relative_rotation', 'elapsed/600'])
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    results = {}
    for arm in a.arms:
        net = initialize(arm,51000+a.seed,teacher,device,interface=a.interface,information=a.information)
        optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=a.lr, weight_decay=a.weight_decay)
        rng = torch.Generator(device=device).manual_seed(38000+a.seed)
        it = group = seen = 0
        while it < a.steps:
            lanes = torch.randint(len(train_ids),(a.batch,),generator=rng,device=device)
            hidden = None
            # Oversample initial acquisition while still training on entire histories.
            ticks = (120, 240, 600)[group%3]
            for t in range(0,ticks,24):
                (*inputs, extra),y,valid = block(train,lanes,t,24)
                pred, hidden = net.latent(*inputs,hidden,extra=extra)
                hidden = hidden.detach()
                if not valid.any():
                    break
                if a.objective == 'historical':
                    loss = distill_loss(net,pred[valid],y[valid])
                else:
                    loss = F.mse_loss(net.readout(pred[valid]),teacher.motor(y[valid]).tanh())
                    if a.objective == 'action-hidden':
                        loss = loss + F.mse_loss(pred[valid],y[valid])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
                it += 1
                seen += valid.sum().item()
                if it == a.steps:
                    break
            group += 1
        if a.interface == "frozen":
            torch.testing.assert_close(net.motor[0].weight,teacher.motor[0].weight,rtol=0,atol=0)
        path = out/f'{arm}.pt'
        temp = path.with_suffix('.tmp')
        torch.save(dict(model=net.state_dict(),arm=arm,seed=a.seed,training_steps=it,model_config=net.config()),temp)
        loaded = load_policy(temp,device)
        temp.replace(path)
        results[arm] = dict(dev=evaluate(loaded,dev,teacher),test=evaluate(loaded,test,teacher),supervised_frames=seen,
                            checkpoint=str(path))
        print(arm,results[arm],flush=True)
    report = out / ('offline.json' if len(a.arms) > 1 else f'offline-{a.arms[0]}.json')
    pending = report.with_suffix('.pending')
    pending.write_text(json.dumps(results,indent=2)+'\n')
    pending.replace(report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--steps',type=int,default=960)
    p.add_argument('--batch',type=int,default=48)
    p.add_argument('--shards',type=int,default=16)
    p.add_argument('--arms',choices=ARMS,nargs='+',default=ARMS)
    p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--device',default='cuda')
    p.add_argument('--interface',default='frozen')
    p.add_argument('--information',choices=('jr','r','j','strict'))
    p.add_argument('--wide',action='store_true')
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--weight-decay',type=float,default=.01)
    p.add_argument('--objective',choices=('historical','action','action-hidden'),default='historical')
    p.add_argument('--label-fraction', type=float, default=1.)
    run(p.parse_args())
