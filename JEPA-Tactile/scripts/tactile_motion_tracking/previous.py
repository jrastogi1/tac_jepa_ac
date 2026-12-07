"""A paired reanalysis of the archived oracle-previous geometric predictions."""
import json
from pathlib import Path

import numpy as np
import torch
from common_motion import RUN,SOURCE,angle,atomic,multiply,quat_conj


def aggregate(x):
    return dict(frames=len(x),mean_deg=float(x.mean()),median_deg=float(np.median(x)),
                p95_deg=float(np.quantile(x,.95)))


def main():
    torch.set_num_threads(2)
    stacks={}
    for path in sorted((SOURCE/'geometry-corpus/stock').glob('*/*/oracle/predictions.npz')):
        info=json.loads((path.parent/'complete.json').read_text())
        corpus=Path(info['source'])
        with np.load(corpus/'contacts.npz') as f, np.load(path) as estimate:
            q=torch.as_tensor(f['q'])
            pos=f['position']
            active=f['active'][2:]&f['active'][1:-1]&f['active'][:-2]
            p_0=torch.rad2deg(angle(q[1:-1],q[2:])).numpy()
            velocity=multiply(q[1:-1],quat_conj(q[:-2]))
            p_1=torch.rad2deg(angle(multiply(velocity,q[1:-1]),q[2:])).numpy()
            if q.shape!=estimate['q'].shape:
                raise RuntimeError('Archive labels/predictions differ in shape')
            p_2=estimate['full_deg'][2:]
            old=1000*np.linalg.norm(pos[1:-1]-pos[2:],axis=-1)
            new=1000*np.linalg.norm(estimate['position'][2:]-pos[2:],axis=-1)
            speed=np.rad2deg(np.linalg.norm(f['angular_velocity'][2:],axis=-1))
        pack=np.stack((p_0,p_1,p_2,old,new,speed),axis=-1)[active]
        stacks.setdefault(corpus.parent.name,[]).append(pack)
    if not stacks:
        raise RuntimeError('No archived pose pairs')
    motions={k:np.concatenate(v) for k,v in stacks.items()}
    all_rows=np.concatenate(list(motions.values()))
    result={}
    def subset(name,data):
        if not len(data):
            return
        gain=data[:,0]-data[:,2]
        result[name]=dict(previous=aggregate(data[:,0]),oracle_velocity=aggregate(data[:,1]),geometry=aggregate(data[:,2]),
                    mean_gain_deg=float(gain.mean()),median_gain_deg=float(np.median(gain)),
                    improved=float(np.mean(gain>1e-4)),worsened=float(np.mean(gain< -1e-4)),
                    previous_translation_mm=float(data[:,3].mean()),geometry_translation_mm=float(data[:,4].mean()))
    subset('all',all_rows)
    for k,v in motions.items():
        subset(k,v)
    for lo,hi in ((0,5),(5,30),(30,120),(120,1e9)):
        subset(f'speed-{lo:g}-{hi:g}-deg-per-s',all_rows[(all_rows[:,5]>=lo)&(all_rows[:,5]<hi)])
    atomic(RUN/'previous-pose-paired.json',dict(method='same trajectory and valid t>=2 for every condition',results=result))
    print(result['all'],flush=True)


if __name__=='__main__':
    main()
