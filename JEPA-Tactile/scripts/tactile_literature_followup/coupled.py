"""Couple a recursive physical observer to the archived precision actor."""
import argparse
import json
import math
from pathlib import Path
import sys

import torch

SCRIPTS=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SCRIPTS/'tactile_motion_tracking'))
from common_motion import TEACHER, angle, atomic, launch, multiply, quat_conj, sim
from sensor import Contact
sys.path.insert(0,str(SCRIPTS/'ecrl'))
from core import Belief,components,initialize


class Observer:
    def __init__(self,env,steps,hold,decay,lanes=256,passes=1,batch=256):
        self.env=env
        self.steps=steps
        self.hold=hold
        self.decay=decay
        self.lanes=min(lanes,env.num_envs)
        self.passes=passes
        self.batch=batch
        self.contact=Contact(env,{'F1'})
        self.model=Belief(128).to(env.device)
        self.opt=torch.optim.AdamW(self.model.parameters(),lr=3e-4)
        self.belief=None
        self.frame=-1
        self.samples=[]
        self.mask=None
        self.evaluation_mode=None
        self.rho=1.
        self.counter=dict(estimator_updates=0,valid_predictions=0,unique_valid_predictions=0)
        self.dwell=torch.zeros_like(env.episode_length_buf)
        self.verified=torch.zeros_like(self.dwell,dtype=torch.bool)
        self.goal=env.goal_rot.clone()

    @torch.no_grad()
    def step(self,obs,reset):
        n=self.lanes
        stamp=int(self.env.common_step_counter)
        if stamp==self.frame:
            return self.current
        self.frame=stamp
        index=stamp//self.steps
        if self.mask is None or stamp%self.steps==0:
            self.rho=max(0.,1.-max(0,index-self.hold)/self.decay)
            if self.evaluation_mode is not None:
                self.rho=float(self.evaluation_mode=='oracle')
            self.mask=torch.rand(len(obs),device=obs.device)<self.rho
        lo,hi=self.env.hand_dof_lower_limits,self.env.hand_dof_upper_limits
        joint_error=2*(self.env.hand_dof_pos-self.env.cur_targets)/(hi-lo)
        force=self.contact.sample()['F1'].masked_fill(reset[:,None],0.)
        x=torch.cat((obs[:,:32],obs[:,124:140],joint_error,obs[:,108:124].clamp(-1,1),force),-1)
        physical=torch.cat((obs[:,32:42],obs[:,42:45]/.2),-1)
        init=initialize(obs[:,45:48],self.env.calibrated)
        past=init if self.belief is None else self.belief
        if stamp and self.evaluation_mode is None:
            if not self.samples:
                self.indices=torch.randperm(len(obs),device=obs.device)[:n]
                self.boundary=past[self.indices].clone()
            sel=self.indices
            self.samples.append((x[sel].clone(),physical[sel].clone(),reset[sel].clone(),init[sel].clone()))
        prior=torch.where(reset[:,None],init,past)
        self.belief=torch.where(reset[:,None],init,self.model(x,prior))
        goal=obs[:,48:52]
        changed=(goal!=self.goal).any(-1)|reset
        self.goal.copy_(goal)
        error=angle(self.belief[:,3:7],goal)
        inside=(error<=self.env.tolerance)&~changed
        self.dwell=torch.where(inside,self.dwell+1,0)
        self.verified=(self.verified&~changed)|(self.dwell>=self.env.required)
        estimated=obs.clone()
        estimated[:,32:45]=self.belief[:,:13]
        estimated[:,42:45]*=.2
        estimated[:,52:56]=multiply(self.belief[:,3:7],quat_conj(goal))
        estimated[:,142]=(self.dwell/self.env.required).clamp_max(1.)
        estimated[:,143]=self.verified
        self.current=torch.where(self.mask[:,None],obs,estimated)
        return self.current

    def update(self):
        if not self.samples:
            return None
        frames=self.samples
        self.samples=[]
        x,target,reset,init=(torch.stack(items) for items in zip(*frames,strict=True))
        self.counter['unique_valid_predictions']+=int((~reset).sum())
        scores=[]
        for _ in range(self.passes):
            for idx in torch.randperm(self.lanes,device=x.device).split(self.batch):
                state=self.boundary[idx].clone()
                total=0.
                active=~reset[:,idx]
                valid=active.sum()
                if not valid:
                    continue
                for inputs,truth,keep,start in zip(x[:,idx],target[:,idx],active,init[:,idx],strict=True):
                    out=self.model(inputs,torch.where(keep[:,None],state,start))
                    state=torch.where(keep[:,None],out,start)
                    total=total+(components(state,truth)*keep[:,None]).sum(0)
                loss=(total*total.new_tensor([.25,1.,.1,.25])).sum()/valid
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.,error_if_nonfinite=True)
                self.opt.step()
                self.counter['estimator_updates']+=1
                self.counter['valid_predictions']+=int(valid)
                scores.append(float(loss.detach()))
        return sum(scores)/len(scores) if scores else None

    def state(self):
        return dict(model=self.model.state_dict(),optimizer=self.opt.state_dict(),
                    counters=self.counter.copy(),oracle_probability=self.rho)


def stock(args):
    from runtime import configs
    from rsl_rl.runners import OnPolicyRunner
    from common_motion import FrozenTeacher
    env,vec=sim(args.envs,args.seed,True,600)
    _,agent=configs(args.envs,args.seed)
    agent.obs_groups={'policy':['policy'],'critic':['critic']}
    vec.reset()
    observer=Observer(env,agent.num_steps_per_env,args.hold,args.decay,args.lanes)
    original=env._get_observations

    def observations():
        truth=original()['policy']
        estimate=observer.step(truth,env.episode_length_buf==0)
        return {'policy':estimate,'critic':truth}

    env._get_observations=observations
    args.output.mkdir(parents=True,exist_ok=False)

    class Runner(OnPolicyRunner):
        def save(self,path,infos=None):
            pass

        def log(self,locs,width=80,pad=35):
            super().log(locs,width,pad)
            update=locs['it']+1
            loss=observer.update()
            row=dict(updates=update,decisions=update*args.envs*agent.num_steps_per_env,
                     estimator_loss=loss,rho=observer.rho,**observer.counter)
            with (args.output/'training.jsonl').open('a') as fp:
                fp.write(json.dumps(row,allow_nan=False)+'\n')
            if update in (10,250,1000,2000,4000,8000,args.updates):
                path=args.output/f'update-{update:05d}.pt'
                tmp=path.with_suffix('.tmp')
                super().save(str(tmp),row)
                state=torch.load(tmp,map_location='cpu',weights_only=False)
                state['observer']=observer.state()
                torch.save(state,tmp)
                tmp.replace(path)

    runner=Runner(vec,agent.to_dict(),log_dir=str(args.output/'tensorboard'),device=env.device)
    runner.load(str(TEACHER),load_optimizer=False)
    runner.current_learning_iteration=0
    runner.alg.policy.actor_obs_normalization=False
    with torch.no_grad():
        probe=vec.get_observations()
        oracle=FrozenTeacher().to(env.device)
        measured=runner.alg.policy.act_inference(probe)
        check=oracle(probe['critic'])
        torch.testing.assert_close(measured,check,atol=2e-4,rtol=2e-5)
    atomic(args.output/'manifest.json',dict(vars(args),output=str(args.output),
           source=str(TEACHER),mean_action_max_abs_error=float((measured-check).abs().max())))
    runner.learn(args.updates)
    atomic(args.output/'complete.json',dict(updates=args.updates,
         decisions=args.updates*args.envs*agent.num_steps_per_env,
         checkpoint=str(args.output/f'update-{args.updates:05d}.pt'),**observer.counter))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--envs',type=int,default=128)
    p.add_argument('--updates',type=int,default=10)
    p.add_argument('--seed',type=int,default=8337)
    p.add_argument('--hold',type=int,default=1)
    p.add_argument('--decay',type=int,default=4)
    p.add_argument('--lanes',type=int,default=256)
    launch(stock,p.parse_args())
