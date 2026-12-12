"""Collect matched contact channels and teacher labels on one physical trajectory."""
import argparse
import math
import os
from pathlib import Path
import time

from base import atomic, FrozenTeacher, launch, physical_action, policy_input, sim, state_labels
import numpy as np
import torch
from sensor import Contact, RECORD_WIDTHS as WIDTHS
from panels import scenario


def main(a):
    torch.set_num_threads(2)
    started=time.monotonic()
    index=a.index if a.index is not None else int(os.getenv('SLURM_ARRAY_TASK_ID','0'))
    panel=a.panel
    n=a.envs
    if panel=='mixed':
        panel,n,index=('fixed',3000,index) if index<30 else (
            ('successive',1000,index-30) if index<40 else
            ('explore',1000,index-40) if index<50 else ('recovery',1000,index-50))
        n=100
    first_seed=211001 if a.panel=='mixed' else 141001
    seed=first_seed+index+{'fixed':0,'successive':1000,'explore':2000,'recovery':3000}[panel]
    out=a.output/panel/f'shard-{index:03d}'
    if (out/'complete.json').exists():
        return
    out.mkdir(parents=True,exist_ok=True)
    env,vec=sim(n,seed,True,a.ticks)
    _,_,_,axes,degrees,cats=scenario('distill',index,'teacher',n)
    # Give part of the arbitrary-axis group Haar-distributed magnitudes.
    rng=np.random.default_rng(seed)
    if n>=16:
        q=rng.normal(size=(n//4,4))
        q/=np.linalg.norm(q,axis=-1,keepdims=True)
        degrees[-len(q):]=np.rad2deg(2*np.arccos(abs(q[:,0])))
        cats[-len(q):]=['haar']*len(q)
    if panel=='successive':
        env.bank_mode='precision-successive'
    else:
        env.evaluation=(torch.as_tensor(axes,device=env.device,dtype=torch.float32),
                        torch.as_tensor(np.deg2rad(degrees),device=env.device,dtype=torch.float32))
    teacher=FrozenTeacher().eval().to(env.device)
    sensor=Contact(env,WIDTHS)
    atomic(out/'layout.json',{k:v.cpu().tolist() for k,v in sensor.site_layouts.items()})
    vec.reset()
    obs=vec.get_observations()['policy']
    alive=torch.ones(n,device=env.device,dtype=torch.bool)
    origin=env.calibrated.clone()
    generator=torch.Generator(device=env.device).manual_seed(seed+1)
    rng_action=torch.zeros((n,16),device=env.device)
    data={}
    residual=[]
    peak_counts=0
    lo,hi=env.hand_dof_lower_limits,env.hand_dof_upper_limits
    traces=[]
    def capture(error,award,saturation,tracking):
        traces.append(torch.stack((error,award,env.reset_terminated,alive),dim=-1).cpu().numpy())
    env.capture=capture
    with torch.inference_mode():
        for t in range(a.ticks):
            channels=sensor.sample()
            diag=sensor.diagnostics
            peak_counts=max(peak_counts,int(diag['counts'].max()))
            residual.append([float(diag[k]) for k in ('detail_same_sign_residual','detail_opposite_sign_residual','spatial_residual')])
            current={k:channels[k] for k in WIDTHS if k!='F0'}
            if not t:
                for v in current.values():
                    v.zero_()
            raw=teacher(obs)
            executed=raw
            if panel=='explore':
                rng_action=.92*rng_action+.025*torch.randn(raw.shape,device=env.device,generator=generator)
                executed=raw.clamp(-1,1)+rng_action.clamp(-.3,.3)
            if panel=='recovery' and 12<=t<30:
                executed=raw.clamp(-1,1)+.22*torch.randn(raw.shape,device=env.device,generator=generator)
            next_obs,reward,done,_=vec.step(executed)
            row=dict(**current,common=policy_input(obs,origin),privileged=obs,
                     state=state_labels(obs),raw=raw,clipped=raw.clamp(-1,1),
                     target=physical_action(raw,lo,hi),executed=executed.clamp(-1,1),
                     active=alive.clone(),done=done,reward=reward,
                     # For done lanes the physics termination state is represented by the trace.
                     next_state=state_labels(next_obs['policy']))
            for k,v in row.items():
                data.setdefault(k,[]).append(v.detach().cpu().numpy().copy())
            alive &= ~done.bool()
            obs=next_obs['policy']
    with torch.inference_mode():
        final_contact=sensor.sample()
    arrays={k:np.stack(v) for k,v in data.items()}
    for key in WIDTHS.keys()-{"F0"}:
        arrays[key]=arrays[key].astype(np.float16)
        arrays['after_final_'+key]=final_contact[key].cpu().numpy().astype(np.float16)
    trace=np.stack(traces)
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise RuntimeError('Non-finite transition in matched corpus')
    np.savez_compressed(out/'transitions.npz',**arrays,trace=trace,lo=lo.cpu().numpy(),hi=hi.cpu().numpy())
    active=arrays['active']
    err=trace[...,0]
    retained=active[-1]&~trace[-1,:,2].astype(bool)
    info=dict(seed=seed,panel=panel,lanes=n,ticks=a.ticks,steps=int(active.sum()),
              next_touch_alignment='Use the following row, or after_final for the last row, only when done is false.',
              reset_ids=[f'{panel}-{seed}-{i}' for i in range(n)],categories=cats,
              terminal=int((retained&(err[-1]<=math.radians(5))).sum()),max_contact_count=peak_counts,
              detail_same_sign_max=float(np.max(residual,axis=0)[0]),
              detail_opposite_sign_max=float(np.max(residual,axis=0)[1]),
              spatial_force_error_N=float(np.max(residual,axis=0)[2]),
              seconds=time.monotonic()-started)
    if info['spatial_force_error_N']>1e-3 or not peak_counts:
        raise RuntimeError(f'Contact validation failed: {info}')
    atomic(out/'complete.json',info)
    print(info,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--panel',choices=('fixed','successive','explore','recovery','mixed'),default='fixed')
    p.add_argument('--envs',type=int,default=32)
    p.add_argument('--ticks',type=int,default=600)
    p.add_argument('--index',type=int)
    launch(main,p.parse_args())
