"""Fit causal local SE(3) motion, on a split by complete physical reset."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from common_motion import angle, atomic, multiply, quat_conj
from geometric import exp, log

HORIZONS = (1, 5, 10, 30, 60)
FEATURES = {'gait': [], 'proprio': [], 'force': ['F1'], 'centroid': ['F1', 'F2'],
            'zero-centroid': ['F1','F2'], 'spatial': ['F6']}


def split(reset):
    value = int.from_bytes(hashlib.sha256(('motion-6105:' + reset).encode()).digest()[:8], 'little') % 100
    return 'train' if value < 70 else ('dev' if value < 85 else 'test')


def features(data, mode, kind):
    fields = ['common', *FEATURES[kind]]
    if mode == 'predictive':
        fields.append('action')
    joined=np.concatenate([data[f] for f in fields], axis=-1)
    if kind=='gait':
        joined[...,:32]=0
    elif kind=='zero-centroid':
        joined[...,116:116+data['F2'].shape[-1]]=0
    return joined


class Network(nn.Module):
    def __init__(self, width, recurrent=True, horizons=HORIZONS, encoder=False, velocity=False,history=False):
        super().__init__()
        self.register_buffer('mean', torch.zeros(width))
        self.register_buffer('std', torch.ones(width))
        self.sensor_encoder = (SpatialHistory() if history else spatial_encoder()) if encoder else None
        self.history=history
        model_width = width - 576 + 32 if encoder else width
        self.embed = nn.Sequential(nn.Linear(model_width, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU())
        self.recur = nn.GRU(256, 256) if recurrent else None
        self.channels=9 if velocity else 6
        self.head = nn.Sequential(nn.Linear(256, 128), nn.ELU(), nn.Linear(128, self.channels*len(horizons)))
        self.horizons = tuple(horizons)

    def forward(self, x, hidden=None):
        z = (x-self.mean)/self.std
        sensor_hidden=None
        if self.history and hidden is not None:
            hidden,sensor_hidden=hidden
        if self.sensor_encoder is not None:
            tactile=z[...,68:644]
            if self.history:
                encoded,sensor_hidden=self.sensor_encoder(tactile,sensor_hidden)
            else:
                encoded=self.sensor_encoder(tactile)
            z = torch.cat((z[...,:68],encoded,z[...,644:]), -1)
        y = self.embed(z)
        if self.recur is not None:
            y, hidden = self.recur(y, hidden)
        y = self.head(y).reshape(*x.shape[:-1], len(self.horizons), self.channels)
        return y,(hidden,sensor_hidden) if self.history else hidden


def spatial_encoder():
    return nn.Sequential(nn.Linear(576, 128), nn.ELU(), nn.Linear(128, 32), nn.LayerNorm(32))


class SpatialHistory(nn.Module):
    def __init__(self):
        super().__init__()
        self.frame=spatial_encoder()
        self.memory=nn.GRU(32,32)
        self.normalize=nn.LayerNorm(32)

    def forward(self, sequence, hidden=None):
        output,hidden=self.memory(self.frame(sequence),hidden)
        return self.normalize(output),hidden


def load(root, mode, kind):
    data = {k: [] for k in ('train', 'dev', 'test')}
    for meta in sorted(root.glob('*/*/complete.json')):
        record = json.loads(meta.read_text())
        with np.load(meta.parent/'observations.npz') as obs, np.load(meta.parent/'supervision.npz') as truth:
            x = features(obs, mode, kind)
            q, c, valid, omega = truth['q'], truth['position'], truth['active'], truth['angular']
            for key in data:
                idx = [i for i, reset in enumerate(record['reset_ids']) if split(reset)==key]
                if idx:
                    data[key].append((x[:, idx], q[:, idx], c[:, idx], valid[:, idx], omega[:,idx]))
    if not all(data.values()):
        raise RuntimeError('Training, development and test require separate physical resets')
    return {k: tuple(np.concatenate([a[j] for a in arrays], axis=1) for j in range(5)) for k, arrays in data.items()}


def sample(data, ids, center, count, mode, horizons, device, velocity=False):
    x, q, c, valid, omega = data
    span = np.arange(center, center+count)
    take = lambda a, k: torch.as_tensor(a[k[:, None], ids], device=device)
    q0, c0, v0 = take(q, span), take(c, span), take(valid, span)
    targets, masks = [], []
    for h in horizons:
        other = np.clip(span + (h if mode == 'predictive' else -h), 0, len(x)-1)
        q1, c1 = take(q, other), take(c, other)
        if mode == 'predictive':
            dq, dc = multiply(q1, quat_conj(q0)), c1-c0
        else:
            dq, dc = multiply(q0, quat_conj(q1)), c0-c1
        inside = (span+h < len(x)) if mode == 'predictive' else (span >= h)
        masks.append(v0 & take(valid, other) & torch.as_tensor(inside, device=device)[:, None])
        parts=(dc,log(dq))
        if velocity:
            parts+=((take(omega,other) if mode=='predictive' else take(omega,span)),)
        targets.append(torch.cat(parts,-1))
    return (take(x, span).float(), torch.stack(targets, -2), torch.stack(masks, -1))


def scales(horizons, device, velocity=False):
    h = torch.tensor(horizons, device=device)
    dc = (.002*torch.sqrt(h)).view(-1, 1).expand(-1, 3)
    dr = (.12*torch.sqrt(h)).view(-1, 1).expand(-1, 3)
    return torch.cat((dc,dr,torch.full_like(dr,6.)) if velocity else (dc,dr), -1)


def scores(prediction, y, mask, axis, scale):
    delta = log(multiply(exp(prediction[..., 3:6]), quat_conj(exp(y[..., 3:6]))))
    angle_error = delta.norm(dim=-1)
    translation_error = (prediction[..., :3]-y[..., :3]).norm(dim=-1)
    signed = (axis[:, :, None, :]*delta).sum(-1)
    off = (delta-signed[..., None]*axis[:, :, None, :]).norm(dim=-1)
    # Balance moving and near-stationary examples and average every horizon equally.
    emphasis = torch.where(y[..., 3:6].norm(dim=-1)>.025, 2., 1.)
    loss = (angle_error/scale[:, 3]).square() + .5*(translation_error/scale[:, 0]).square()
    if prediction.shape[-1]>6:
        loss=loss+.5*((prediction[...,6:]-y[...,6:])/scale[:,6:]).square().mean(-1)
    loss = ((loss*mask*emphasis).sum((0,1))/(mask*emphasis).sum((0,1)).clamp_min(1)).mean()
    return loss, torch.stack((angle_error.rad2deg(), translation_error*1000, signed.rad2deg(), off.rad2deg()), -1)


def history_average(data):
    x,q,c,active,_ = data
    changed = torch.from_numpy(active[1:] & active[:-1])
    q0, q1 = torch.from_numpy(q[:-1]), torch.from_numpy(q[1:])
    inc = log(multiply(q1, quat_conj(q0)))
    axis = torch.from_numpy(x[:-1,:,65:68].astype('float32'))
    return float(((inc*axis).sum(-1)*changed).sum()/changed.sum().clamp_min(1))


@torch.inference_mode()
def evaluate(model, data, mode, scale, speed, device, max_episodes=None, kind='proprio'):
    horizons = model.horizons
    n = min(data[0].shape[1], max_episodes or data[0].shape[1])
    stats = {}
    drift=[]
    velocity_sq=0.
    velocity_count=0
    durations = torch.as_tensor(horizons, device=device)[None,None,:,None]
    for start in range(0, n, 16):
        ids = np.arange(start, min(n, start+16))
        hidden = None
        trajectory = torch.zeros(len(ids),device=device)
        true_progress = torch.zeros_like(trajectory)
        prior_rotation = torch.zeros((len(ids),4),device=device)
        prior_rotation[:,0]=1
        for t in range(0, len(data[0]), 64):
            x, y, mask = sample(data,ids,t,min(64,len(data[0])-t),mode,horizons,device,model.channels>6)
            pred, hidden = model(x, hidden)
            pred = pred*scale
            if model.channels>6:
                velocity_sq+=float(((pred[...,6:]-y[...,6:]).square().sum(-1)*mask).sum())
                velocity_count+=int(mask.sum())
                pred,y=pred[...,:6],y[...,:6]
            axis = x[:,:,65:68]
            average = torch.cat((torch.zeros_like(y[..., :3]), axis[:,:,None,:]*durations*speed), -1)
            j=horizons.index(1) if 1 in horizons else None
            if j is not None:
                trajectory+=(pred[:,:,j,3:]*axis).sum(-1).mul(mask[:,:,j]).sum(0)
                true_progress+=(y[:,:,j,3:]*axis).sum(-1).mul(mask[:,:,j]).sum(0)
                for i in range(len(x)):
                    inc=pred[i,:,j,3:]*mask[i,:,j,None]
                    prior_rotation=multiply(exp(inc),prior_rotation)
            conditions = dict(all=mask, stationary=mask & (y[...,3:].norm(dim=-1)<.01745),
                              moving=mask & (y[...,3:].norm(dim=-1)>=.01745),
                              fast=mask & (y[...,3:].norm(dim=-1)>=.08727))
            if kind not in ('proprio','gait'):
                if kind=='spatial':
                    force=x[:,:,68:644].reshape(*x.shape[:2],144,4)[...,3]>.5
                else:
                    force=x[:,:,68:116].reshape(*x.shape[:2],16,3).norm(dim=-1)>.0025
                change=torch.zeros_like(mask[:,:,0])
                change[1:] = (force[1:]!=force[:-1]).any(-1)
                conditions['force_transition']=mask & change[:,:,None]
            for label, guess in (('learned', pred), ('zero', torch.zeros_like(y)), ('command_average', average)):
                _, value = scores(guess, y, mask, axis, scale)
                for case, active in conditions.items():
                    item = (label, case)
                    reduced = torch.cat(((value*active[...,None]).sum((0,1)), active.sum((0,1))[:,None]), -1).cpu().numpy()
                    stats[item] = stats.get(item, 0) + reduced
        if 1 in horizons:
            q=torch.as_tensor(data[1][:,ids],device=device)
            n_active=torch.as_tensor(data[3][:,ids],device=device).sum(0).clamp_min(1)-1
            target=multiply(q[n_active,torch.arange(len(ids),device=device)],quat_conj(q[0]))
            drift.extend(torch.stack(((trajectory-true_progress).rad2deg(),angle(prior_rotation,target).rad2deg()),-1).cpu().tolist())
    result = {model: {case: {str(h): dict(zip(('rotation_deg', 'translation_mm', 'axis_bias_deg', 'off_axis_deg', 'samples'),
           [*map(float, row[:4]/max(1, row[4])), int(row[4])])) for h, row in zip(horizons, value)}
           for (label, case), value in stats.items() if label == model} for model in ('learned','zero','command_average')}
    if drift:
        error=np.asarray(drift)
        result['learned']['integrated']=dict(episodes=len(error),signed_progress_bias_deg=float(error[:,0].mean()),
            mean_abs_progress_drift_deg=float(np.abs(error[:,0]).mean()),mean_full_terminal_error_deg=float(error[:,1].mean()))
    if velocity_count:
        result['learned']['velocity_rmse_deg_s']=float(np.rad2deg(np.sqrt(velocity_sq/velocity_count)))
    return result


def train(spec, device):
    torch.set_num_threads(3)
    rng = np.random.default_rng(spec['seed'])
    torch.manual_seed(spec['seed'])
    out = Path(spec['out'])
    out.mkdir(parents=True, exist_ok=True)
    if (out/'complete.json').exists():
        return
    data = load(Path(spec['data']), spec['mode'], spec['features'])
    fraction=spec.get('train_fraction',1.)
    if fraction < 1.:
        lanes=data['train'][0].shape[1]
        rank=np.random.default_rng(84073).permutation(lanes)
        indices=np.sort(rank[:max(1,round(lanes*fraction))])
        data['train']=tuple(a[:,indices] for a in data['train'])
    horizons = tuple(spec.get('horizons', HORIZONS))
    projection=bool(spec.get('projection'))
    velocity=spec.get('velocity',False)
    model = Network(data['train'][0].shape[-1],spec.get('recurrent',True),horizons,projection,velocity,
                    spec.get('history_encoder',False)).to(device)
    scal = scales(horizons,device,velocity)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    x = data['train'][0][::6].astype('float32')
    sampled = x[data['train'][3][::6]]
    model.mean.copy_(torch.from_numpy(sampled.mean(0)))
    model.std.copy_(torch.from_numpy(sampled.std(0)).clamp_min(.04))
    if projection:
        if spec['features']!='spatial':
            raise ValueError('Matched representation heads require F6 spatial input')
        if spec.get('encoder_checkpoint'):
            pretrained=torch.load(spec['encoder_checkpoint'],map_location=device,weights_only=True)
            model.sensor_encoder.load_state_dict(pretrained['encoder'])
            model.mean[68:644].copy_(pretrained['mean'])
            model.std[68:644].copy_(pretrained['std'])
        model.sensor_encoder.requires_grad_(spec.get('tune_encoder',False))
    speed = history_average(data['train'])
    count = int(spec.get('context', 64))
    batch = int(spec.get('batch', 16))
    total = int(spec['iterations'])
    seen = 0
    best = float('inf')
    latest=out/'latest.pt'
    first=1
    if latest.is_file():
        checkpoint=torch.load(latest,weights_only=True,map_location=device)
        if checkpoint['spec']!=spec:
            raise ValueError(f'Checkpoint config changed during training in {out}')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        rng.bit_generator.state=json.loads(checkpoint['rng'])
        first=checkpoint['update']+1
        seen=checkpoint['seen']
        best=checkpoint['best_metric']
    begin = time.monotonic()
    for step in range(first, total+1):
        n = data['train'][0].shape[1]
        seeds = rng.integers(n, size=batch)
        start = int(rng.integers(0, len(data['train'][0])-count+1))
        xb, y, mask = sample(data['train'],seeds,start,count,spec['mode'],horizons,device,velocity)
        z, _ = model(xb)
        loss, _ = scores(z*scal, y, mask, xb[:,:,65:68], scal)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        seen += int(mask[:,:,0].sum())
        if step in (1, min(500,total), 5000, 10000, 25000, 50000, total):
            val = evaluate(model, data['dev'], spec['mode'], scal, speed, device,kind=spec['features'])
            error = np.mean([val['learned']['all'][str(h)]['rotation_deg']/np.sqrt(h) for h in horizons])
            report = dict(step=step, loss=float(loss.detach()), dev=val, seen=seen, seconds=time.monotonic()-begin)
            atomic(out/f'update-{step:06d}.json', report)
            print(dict(step=step, loss=report['loss'], dev=float(error), decisions=seen),flush=True)
            if error < best:
                best = error
                fp = out/'best.tmp'
                torch.save(dict(model=model.state_dict(),spec=spec,width=len(model.mean),update=step), fp)
                torch.load(fp,weights_only=True,map_location='cpu')
                fp.replace(out/'best.pt')
        if step in (1,total) or step%500==0:
            tmp=latest.with_suffix('.tmp')
            torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),spec=spec,
                           rng=json.dumps(rng.bit_generator.state),seen=seen,update=step,best_metric=best),tmp)
            tmp.replace(latest)
    ckpt = torch.load(out/'best.pt', weights_only=True, map_location=device)
    model.load_state_dict(ckpt['model'])
    test = evaluate(model, data['test'], spec['mode'], scal, speed, device,kind=spec['features'])
    atomic(out/'complete.json', dict(spec=spec, updates=total, best_update=ckpt['update'], test=test,
           total_parameters=sum(p.numel() for p in model.parameters()),
           encoder_parameters=sum(p.numel() for p in model.sensor_encoder.parameters()) if projection else 0,
           split_counts={k:v[0].shape[1] for k,v in data.items()}, mean_train_command_step_rad=speed,
           seen=seen, checkpoint=str(out/'best.pt'), seconds=time.monotonic()-begin))


class OnlineMotion:
    exp = staticmethod(exp)

    def __init__(self, path, device):
        ckpt = torch.load(path, map_location=device, weights_only=True)
        spec = ckpt['spec']
        self.kind=spec['features']
        self.fields = FEATURES[self.kind]
        if spec['mode'] != 'retrospective':
            raise ValueError('Online measurement needs a retrospective model')
        h = tuple(spec.get('horizons', HORIZONS))
        self.model = Network(ckpt['width'],spec.get('recurrent',True),h,bool(spec.get('projection')),
                             spec.get('velocity',False),spec.get('history_encoder',False)).to(device).eval()
        self.model.load_state_dict(ckpt['model'])
        self.scale = scales(h, device)[0]
        self.hidden = None

    def observe(self, common, force, done):
        if self.hidden is not None:
            states=self.hidden if isinstance(self.hidden,tuple) else (self.hidden,)
            for hidden in states:
                if hidden is not None:
                    hidden[:,done]=0
        x = torch.cat((common, *(force[f] for f in self.fields)), -1)
        if self.kind=='zero-centroid':
            x[...,116:]=0
        pred, self.hidden = self.model(x[None], self.hidden)
        return pred[0,:,0,:6]*self.scale*(~done[:,None])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--matrix', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    train(json.loads(a.matrix.read_text())[int(os.getenv('SLURM_ARRAY_TASK_ID','0'))],a.device)
