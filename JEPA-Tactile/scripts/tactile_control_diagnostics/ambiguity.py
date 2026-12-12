"""Cross-reset teacher command ambiguity at matched world-Y goal magnitudes."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from common import OLD
from sensors import split
from task_math import angle

ANCHORS=(-150,-90,-30,30,90,150,180)


def sample(seed=4701):
    rng=np.random.default_rng(seed)
    points=[]
    for p in sorted((OLD/'data'/'demonstrations-fixed').glob('shard-*/complete.json')):
        d=json.loads(p.read_text())
        with np.load(p.parent/'student-inputs.npz') as x, np.load(p.parent/'privileged-labels.npz') as y:
            proprio,force=x['proprio'],x['tactile']
            privileged,action,active=y['privileged'],y['teacher_mean'],y['active']
            frame=np.concatenate((proprio,force.reshape(*force.shape[:2],48)),axis=-1)
            for r in d['episodes']:
                goal=r['requested_angle']
                if r['category']!='world-y-mix' or goal not in ANCHORS:
                    continue
                lane=r['lane']
                for t in rng.choice(np.flatnonzero(active[:,lane]),size=12,replace=False):
                    indices=np.maximum(t+np.arange(-31,1),0)
                    points.append((frame[indices,lane],privileged[t,lane],action[t,lane],
                                   r['reset_hash'],int(goal),split(r['reset_hash'])))
    return points


def main(out):
    torch.set_num_threads(2)
    all=sample()
    training=[r for r in all if r[-1]=='train']
    queries=[r for r in all if r[-1]=='test']
    basex=torch.tensor(np.stack([p[0] for p in training]))
    basev=torch.tensor(np.stack([p[1] for p in training]))
    center=basex.reshape(-1,122).mean(0)
    scale=basex.reshape(-1,122).std(0).clamp_min(.01)
    privilege_center=basev.mean(0)
    privilege_scale=basev.std(0).clamp_min(.01)
    output={}
    for variant in ('single','history8','history32','orientation','velocity','full'):
        groups=[]
        for anchor in ANCHORS:
            qb=[p for p in queries if p[-2]==anchor]
            train=[p for p in training if p[-2]==anchor]
            if not qb or len(train)<8:
                continue
            def tensors(records):
                x=torch.tensor(np.stack([p[0] for p in records]))
                v=torch.tensor(np.stack([p[1] for p in records]))
                p=(v-privilege_center)/privilege_scale
                s=(x-center)/scale
                if variant in ('single','history8','history32'):
                    size={'single':1,'history8':8,'history32':32}[variant]
                    value=s[:,-size:].reshape(len(s),-1)
                elif variant in ('orientation','velocity'):
                    fields=p[:,35:39] if variant=='orientation' else p[:,35:45]
                    value=torch.cat((s[:,-1],fields),-1)
                else:
                    value=p
                actions=torch.tensor(np.stack([a[2] for a in records])).clamp(-1,1)
                return value,actions,v
            x,a,o=tensors(qb)
            y,b,r=tensors(train)
            dist=torch.cdist(x,y)
            # The fixture and requested magnitude match by construction.
            # Match absolute goal orientation as well before comparing commands.
            g=angle(o[:,None,48:52].expand(-1,len(y),-1),r[None,:,48:52].expand(len(x),-1,-1))
            pairs=g<=np.deg2rad(30)
            usable=pairs.sum(-1)>=8
            if not usable.any():
                continue
            ids=dist.masked_fill(~pairs,float('inf'))[usable].topk(8,largest=False).indices
            v=r[ids]
            q=o[usable,None,35:39].expand(-1,8,-1)
            goal=o[usable,None,48:52].expand(-1,8,-1)
            groups.append(torch.stack(((b[ids]-a[usable,None]).square().mean((-1,-2)),
                              b[ids].var(1,unbiased=False).mean(-1),
                              torch.rad2deg(angle(q,v[...,35:39])).mean(1),
                              torch.rad2deg(angle(goal,v[...,48:52])).mean(1)),-1))
        observations=torch.cat(groups)
        stats=observations.mean(0).tolist()
        output[variant]=dict(query_windows=len(observations),matched_command_mse=stats[0],
                            neighbor_action_variance=stats[1],neighbor_orientation_difference_deg=stats[2],
                            neighbor_goal_difference_deg=stats[3])
    out.write_text(json.dumps(dict(results=output,
        protocol='Eight train neighbors per test window. Match requested world-Y magnitude and absolute goal within 30°.'),indent=2)+'\n')
    print(json.dumps(output,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);main(p.parse_args().output)
