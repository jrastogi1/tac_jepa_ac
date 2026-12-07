"""Held-out full-episode learned tracking, with symmetry, phase and drift metrics."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from shared import PRIOR,atomic,angle,multiply,quat_conj
from estimate import SpatialEstimate,run_model
from geometric import symmetries
from sensors import split


def main(a):
    torch.set_num_threads(2)
    sensor=a.sensor
    if sensor=='matrix':
        sensor=('F0','F1','F6')[int(os.getenv('SLURM_ARRAY_TASK_ID','0'))]
    checkpoint=PRIOR/'estimates'/f'{sensor}-persistent'/'best.pt'
    bundle=torch.load(checkpoint,map_location=a.device,weights_only=True)
    model=SpatialEstimate(sensor,bundle['arch']).to(a.device)
    model.load_state_dict(bundle['model'])
    model.eval()
    d=torch.tensor([.06,.06,.06],device=a.device)
    group=symmetries(d,a.device)
    rows=[]
    counts={}
    total=0
    out=a.output/sensor
    out.mkdir(parents=True,exist_ok=True)
    for source in sorted((PRIOR/'data').glob('*/*/complete.json')):
        info=json.loads(source.read_text())
        lanes=[i for i,key in enumerate(info['reset_ids']) if split(key)=='test']
        if not lanes:
            continue
        with np.load(source.parent/'transitions.npz') as f:
            def tt(k):
                return torch.as_tensor(f[k][:,lanes],device=a.device)
            common,truth,active,full,touch=[tt(k) for k in ('common','state','active','privileged','F1')]
            features=(tt(sensor).float() if sensor not in ('F0','F1') else touch.float() if sensor=='F1' else common[...,:0])
            x=torch.cat((common[...,:64],common[...,66:70],features),-1)
        with torch.no_grad():
            q=run_model(model,x,first=True)[0][...,:4]
        target=truth[...,:4]
        p=torch.rad2deg(angle(q,target))
        sym=torch.rad2deg(angle(q[...,None,:],multiply(target[...,None,:],group[None,None])).min(-1).values)
        err_goal=torch.rad2deg(angle(target,full[...,48:52]))
        reset=torch.rad2deg(angle(target,common[...,66:70]))
        active_contact=(touch.float().reshape(*touch.shape[:2],16,3).norm(dim=-1)>.0025)
        switch=torch.cat((torch.zeros_like(active[:1]),(active_contact[1:]!=active_contact[:-1]).any(-1)),0)
        speed=truth[...,10:13].norm(dim=-1)
        time=torch.arange(len(q),device=a.device)[:,None].expand_as(active)/30
        labels={'initial':time<.5,'active_rotation':speed>.5,'stable_hold':(speed<.15)&(err_goal<=5),
                'near_goal':err_goal<=20,'switch':switch,'low_contact':active_contact.sum(-1)<=1,
                'oracle_symmetry_gap_gt_45':(p-sym)>45}
        def add(name,value,mask):
            if mask.any():
                counts.setdefault(name,[0,0.])
                counts[name][0]+=int(mask.sum())
                counts[name][1]+=float(value[mask].sum())
        for name,mask in labels.items():
            add(name,p,mask&active)
        for lo,hi in ((0,.5),(.5,1),(1,2),(2,5),(5,10),(10,21)):
            add(f'time-{lo}-{hi}',p,active&(time>=lo)&(time<hi))
        for lag in (1,5,10,30):
            estimate=multiply(q[lag:],quat_conj(q[:-lag]))
            measured=multiply(target[lag:],quat_conj(target[:-lag]))
            add(f'local-{lag}',torch.rad2deg(angle(estimate,measured)),active[lag:]&active[:-lag])
        add('full',p,active)
        add('modulo',sym,active)
        add('constant-reset',reset,active)
        add('constant-goal',err_goal,active)
        row=dict(source=str(source),reset_ids=[info['reset_ids'][i] for i in lanes],episodes=len(lanes),frames=int(active.sum()))
        rows.append(row)
        total+=int(active.sum())
        np.savez_compressed(out/f'{source.parts[-3]}-{source.parts[-2]}.npz',q=q.cpu().numpy().astype(np.float16),
                            full=p.cpu().numpy().astype(np.float16),modulo=sym.cpu().numpy().astype(np.float16),
                            active=active.cpu().numpy())
    result=dict(sensor=sensor,frames=total,metrics={k:dict(n=n,mean_deg=z/n) for k,(n,z) in counts.items()},shards=rows)
    atomic(out/'complete.json',result)
    print(sensor,total,{k:v for k,v in result['metrics'].items() if k in ('full','modulo','constant-reset','local-5')},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sensor',choices=('matrix','F0','F1','F6'),default='matrix')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    main(parser.parse_args())
