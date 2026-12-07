"""Adapt the validated precision actor with an asymmetric critic and causal pose estimates."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from common_motion import R87,launch,multiply,quat_conj
from corrected import CentroidObservation
from geometric import log
from motion_fit import OnlineMotion,scores
from sensor import Contact
from symmetry import OnlinePose


def run(a):
    from adapt import main
    import deployment

    if a.motion:
        deployed=[]

        class MeasuredPose:
            def __init__(self,method,env,geometry,palm):
                self.env=env
                self.prior=OnlineMotion(a.motion,env.device)
                fields=set(self.prior.fields)
                self.sensor=Contact(env,{'F1'}|(fields-{'F2'}))
                self.centroid=CentroidObservation(env) if 'F2' in fields else None
                self.tracker=OnlinePose(env,a.tracker,a.normal_sign)
                self.model=None
                self.records=[]
                self.optimizer=torch.optim.AdamW(self.prior.model.parameters(),lr=3e-5) if a.online_motion else None
                deployed.append(self)

            def step(self,reset,obs):
                channels=self.sensor.sample()
                for c in channels.values():
                    c[reset]=0
                if self.centroid:
                    channels['F2']=self.centroid.sample(reset)
                goal=obs[:,48:52]
                axis=F.normalize(log(multiply(goal,quat_conj(self.env.calibrated))),dim=-1)
                x=torch.cat((obs[:,:32],obs[:,108:124].clamp(-1,1),obs[:,124:140],obs[:,141:142],axis),-1)
                if self.optimizer:
                    features=torch.cat((x,*(channels[k] for k in self.prior.fields)),-1)
                    self.records.append((features.detach().half(),reset.clone(),obs[:16,32:39].clone()))
                inc=self.prior.observe(x,channels,reset)
                q,conf=self.tracker.step(inc,reset)
                return q,1.-conf

            def update(self):
                if len(self.records)<2:
                    return None
                x,reset,target=(torch.stack(v).clone() for v in zip(*self.records))
                self.records.clear()
                x=x.float()
                model=self.prior.model
                prior,_=self.run_window(x[:,:16],reset[:,:16])
                prediction=prior[1:,:,0,:6]*self.prior.scale
                translation=target[1:,:,:3]-target[:-1,:,:3]
                rotation=log(multiply(target[1:,:,3:],quat_conj(target[:-1,:,3:])))
                true_motion=torch.cat((translation,rotation),-1)
                valid=(~reset[1:,:16])&(~reset[:-1,:16])
                loss,_=scores(prediction[:,:,None],true_motion[:,:,None],valid[:,:,None],x[1:,:16,65:68],self.prior.scale[None])
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                self.optimizer.step()
                # Refresh observer recurrence after the PPO update. Physical belief stays live.
                with torch.inference_mode():
                    self.prior.hidden=self.run_window(x,reset)[1]
                return float(loss.detach())

            def run_window(self,x,reset):
                memory=None
                predicted=[]
                for frame,done in zip(x,reset,strict=True):
                    mask=lambda value: None if value is None else value.masked_fill(done[None,:,None],0.)
                    memory=tuple(mask(v) for v in memory) if isinstance(memory,tuple) else mask(memory)
                    value,memory=self.prior.model(frame[None],memory)
                    predicted.append(value[0])
                return torch.stack(predicted),memory

        deployment.PoseTracker=MeasuredPose
        a.method='motion-geometry'
        if a.online_motion:
            a.custom_motion_update=lambda:deployed[0].update()
            a.custom_motion_state=lambda:dict(model=deployed[0].prior.model.state_dict(),
                          optimizer=deployed[0].optimizer.state_dict(),source=str(a.motion))
    else:
        a.method=None
    a.update_estimator=False
    main(a)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,default=R87)
    p.add_argument('--motion',type=Path)
    p.add_argument('--tracker',default='learned-geometry')
    p.add_argument('--normal-sign',type=int,default=1)
    p.add_argument('--uncertainty',action='store_true')
    p.add_argument('--online-motion',action='store_true')
    p.add_argument('--noise',choices=('clean','bias','drift','independent','latency'),default='clean')
    p.add_argument('--amount',type=float,default=0.)
    p.add_argument('--seed',type=int,default=8337)
    p.add_argument('--lr',type=float,default=5e-5)
    p.add_argument('--iterations',type=int,default=77)
    p.add_argument('--calibrate',type=int,default=4)
    p.add_argument('--envs',type=int,default=2048)
    a=p.parse_args()
    if not 0<=a.calibrate<a.iterations or ((a.uncertainty or a.online_motion) and not a.motion):
        p.error('Calibration must precede adaptation and confidence requires a motion checkpoint')
    launch(run,a)
