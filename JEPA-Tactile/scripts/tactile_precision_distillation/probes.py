"""Matched causal-history probes with privileged targets kept offline."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from student import Encoder, load_shards, fit_normalizers

TASKS = {
    'relative_orientation': slice(0,4),
    'angular_velocity': slice(4,7),
    'contact_mask': slice(7,23),
    'contact_switch': slice(23,39),
    'future_contact': slice(39,55),
    'imminent_retention_loss': slice(55,56),
    'stable_5deg_next_30': slice(56,57),
    'five_step_progress_deg': slice(57,58),
}
BINARY = {'contact_mask','contact_switch','future_contact','imminent_retention_loss','stable_5deg_next_30'}


def rows(shards,stage,seed):
    rng = np.random.default_rng(seed)
    inputs,targets = [],[]
    for shard in shards:
        t,lane = shard.lane_indices[stage]
        valid = t+29 < len(shard.active)
        t,lane = t[valid],lane[valid]
        ix = rng.permutation(len(t))[:6000]
        t,lane = t[ix],lane[ix]
        path = shard.path.parent
        with np.load(path/'privileged-labels.npz') as data:
            pri = data['privileged'][t,lane]
        with np.load(path/'trajectory.npz') as data:
            trajectory = data['trace']
        past = np.maximum(t[:,None]+np.arange(-7,1)[None],0)
        tactile = shard.force[past,lane[:,None]]
        last = (np.linalg.norm(tactile[:,-1],axis=-1)>.05)
        before = (np.linalg.norm(tactile[:,-2],axis=-1)>.05)
        next_contact = (np.linalg.norm(shard.next_force[t+4,lane],axis=-1)>.05) & shard.active[t+4,lane,None]
        relative = pri[:,52:56].copy()
        relative *= np.where(relative[:,:1]<0,-1,1)
        future = trajectory[t[:,None]+np.arange(30),lane[:,None]]
        angular_velocity = trajectory[t,lane,7:10]
        loss = (future[:,:,5].astype(bool)&future[:,:,6].astype(bool)).any(axis=1)
        stable = (future[:,:,0]<=np.deg2rad(5)).all(axis=1)&future[:,:,6].astype(bool).all(axis=1)
        progress = np.rad2deg(trajectory[t,lane,0]-trajectory[t+4,lane,0])
        short_invalid = ~shard.active[t+4,lane]
        progress[short_invalid] = 0
        x = np.concatenate((relative,angular_velocity,last,last!=before,next_contact,
                            loss[:,None],stable[:,None],progress[:,None]),1)
        inputs.append(tactile)
        targets.append(x)
    return np.concatenate(inputs),np.concatenate(targets).astype(np.float32)


def embed(encoder,features,device):
    output = []
    with torch.inference_mode():
        for chunk in np.array_split(features,max(1,(len(features)+2047)//2048)):
            output.append(encoder(torch.as_tensor(chunk,device=device)).flatten(1).cpu().numpy())
    return np.concatenate(output)


def scores(x,y,z,truth):
    pred = z @ np.linalg.solve(x.T@x+np.eye(x.shape[1])*10,x.T@y)
    out = {}
    for label,col in TASKS.items():
        a,b = pred[:,col],truth[:,col]
        if label in BINARY:
            # Report positive frequency alongside average precision.
            positive = b.sum(0)>0
            values = []
            for scores_j, labels_j in zip(a[:,positive].T,b[:,positive].T):
                order = np.argsort(-scores_j,kind='stable')
                threshold = np.r_[np.flatnonzero(np.diff(scores_j[order])),len(order)-1]
                tp = np.cumsum(labels_j[order])[threshold]
                values.append(np.sum(np.diff(np.r_[0,tp])*tp/(threshold+1))/tp[-1])
            value = np.mean(values) if values else None
            out[label] = dict(average_precision=float(value) if value is not None else None,
                              positive_fraction=float(b.mean()))
        elif label=='relative_orientation':
            a = a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-8)
            rad = 2*np.arccos(np.abs(np.clip(np.sum(a*b,axis=1),-1,1)))
            out[label] = dict(mean_error_deg=float(np.rad2deg(rad).mean()))
        else:
            out[label] = dict(rmse=float(np.sqrt(np.mean((a-b)**2))))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--models',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda:0')
    a=p.parse_args()
    torch.manual_seed(3801)
    torch.set_num_threads(2)
    shards = load_shards([a.data])
    train,truth_train = rows(shards,'train',40)
    val,truth_val = rows(shards,'validation',41)
    test,truth_test = rows(shards,'test',42)
    # The raw control uses a fixed orthonormal projection to match latent dimension.
    qr,_ = torch.linalg.qr(torch.randn(48,32,device=a.device))
    reference = Encoder().to(a.device)
    fit_normalizers(shards,force=reference.normalize)
    encoders = {'random':reference,'raw-linear':lambda f:reference.normalize(f).flatten(-2)@qr}
    for f in sorted(a.models.glob('encoder-*.pt')):
        if f.is_file():
            e=Encoder().to(a.device)
            e.load_state_dict(torch.load(f,map_location=a.device,weights_only=True)['encoder'])
            encoders[f.stem]=e
    # Fit each target with the same ridge coefficient and standardized features.
    report={}
    for name,enc in encoders.items():
        x = embed(enc,train,a.device).astype(np.float64)
        loc,scale = x.mean(0),np.maximum(x.std(0),1e-4)
        x = np.c_[(x-loc)/scale,np.ones(len(x))]
        report[name]={}
        for label,other,tgt in [('validation',val,truth_val),('test',test,truth_test)]:
            z = (embed(enc,other,a.device)-loc)/scale
            z = np.c_[z,np.ones(len(z))]
            report[name][label] = scores(x,truth_train,z,tgt)
    a.output.write_text(json.dumps(dict(models=report,split_counts=dict(train=len(train),validation=len(val),test=len(test)),
        notes=['Retained episode-wise split','Eight past tactile frames only','Slip and shear are unobserved']),indent=2)+'\n')


if __name__=='__main__':
    main()
