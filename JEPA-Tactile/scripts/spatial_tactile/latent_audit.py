"""Held-out linear probes and rank for the factorized privileged bottleneck."""
import argparse
from pathlib import Path

import torch
from base import OLD, atomic, state_labels
from clone import load
from models import load_factor
from task_math import angle


def main(a):
    torch.set_num_threads(2)
    net=load_factor(a.checkpoint,'cpu')
    corpus,_,_=load('P1',0,5501,OLD/'data',[])
    with torch.no_grad():
        def prepare(split):
            x=corpus[split][0][::16]
            z=torch.cat([net.encode(v)[1] for v in x.split(2048)])
            y=state_labels(x)
            q=y[:,:4]
            y[:,:4]=torch.where(q[:,:1]<0,-q,q)
            return z,torch.cat((y,x[:,142:144],angle(x[:,35:39],x[:,48:52])[:,None]),-1)
        z,truth=prepare('train')
        v,target=prepare('validation')
        center=z.mean(0)
        scale=z.std(0).clamp_min(.01)
        zz=(z-center)/scale
        vv=(v-center)/scale
        base=truth.mean(0)
        ridge=zz.T@zz+.01*torch.eye(zz.shape[1])
        weights=torch.linalg.solve(ridge,zz.T@(truth-base))
        prediction=vv@weights+base
        q=torch.nn.functional.normalize(prediction[:,:4],dim=-1)
        rank=torch.linalg.eigvalsh(torch.cov(z.T)).clamp_min(0)
        spectrum=rank/rank.sum().clamp_min(1e-8)
        result=dict(latent=net.latent,fit_samples=len(z),validation_samples=len(v),
                    orientation_mean_deg=float(torch.rad2deg(angle(q,target[:,:4])).mean()),
                    centered_rmse=(prediction-target).square().mean(0).sqrt().tolist(),
                    mean=z.mean(0).tolist(),std=z.std(0).tolist(),effective_rank=float(
                        torch.exp(-(spectrum*spectrum.clamp_min(1e-8).log()).sum())),
                    eigenvalues=rank.tolist(),checkpoint=str(a.checkpoint),
                    target_order=['quaternion_wxyz','position_xyz','linear_velocity_xyz','angular_velocity_xyz',
                                  'dwell','verification','goal_error_radians'])
    atomic(a.output,result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
