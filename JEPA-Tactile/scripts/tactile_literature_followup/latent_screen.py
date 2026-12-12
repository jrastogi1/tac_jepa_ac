"""Matched asymmetric PPO and detached online latent-alignment screening."""
import argparse
import json
import os
from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tactile_motion_tracking'))
from common_motion import atomic,launch,sim
from models import factor_common,mlp
from sensor import Contact


class SensorActor(nn.Module):
    def __init__(self,common,tactile):
        super().__init__()
        self.common=common
        self.encode=mlp([common+tactile,256,256,128,16])
        self.motor=mlp([common+16,1024,512,256,128,16])

    def forward(self,x):
        return self.motor(torch.cat((x[...,:self.common],self.encode(x)),-1)).tanh()


class PhysicalCritic(nn.Module):
    def __init__(self,common):
        super().__init__()
        self.common=common
        self.encode=mlp([13,256,256,128,16])
        self.value=mlp([common+16,1024,512,256,128,1])

    def forward(self,x):
        return self.value(torch.cat((x[...,:self.common],self.encode(x[...,self.common:])),-1))


def run(args):
    import rsl_rl.runners.on_policy_runner as runtime
    from rsl_rl.modules import ActorCritic
    from runtime import configs

    cfg=json.loads(args.matrix.read_text())[int(os.getenv('SLURM_ARRAY_TASK_ID','0'))]
    n=cfg['envs']
    seed=cfg['seed']
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    _,agent=configs(n,seed)
    env,vec=sim(n,seed,True,600)
    contact=Contact(env,{'F1'})
    get_obs=env._get_observations
    clock=-1
    archived=None
    cached=None
    rows=[]

    def observations():
        nonlocal clock,cached,archived
        stamp=int(env.common_step_counter)
        if cached is not None and stamp==clock:
            return cached
        clock=stamp
        o=get_obs()['policy']
        common=torch.cat((factor_common(o),env.calibrated),-1)
        force=contact.sample()['F1'].masked_fill((env.episode_length_buf==0)[:,None],0.)
        public=torch.cat((common,force),-1)
        physical=o[:,32:45]
        cached={'policy':public,'critic':torch.cat((common,physical),-1)}
        if clock and cfg['alignment']:
            rows.append((public[:128].clone(),physical[:128].clone()))
        archived=(common.shape[-1],force.shape[-1])
        return cached

    vec.reset()
    env._get_observations=observations
    vec.get_observations()

    class AlignmentActorCritic(ActorCritic):
        def __init__(self,obs,obs_groups,num_actions,**kw):
            super().__init__(obs,obs_groups,num_actions,**kw)
            self.actor=SensorActor(*archived)
            self.critic=PhysicalCritic(archived[0])

    runtime.AlignmentActorCritic=AlignmentActorCritic
    agent.obs_groups={'policy':['policy'],'critic':['critic']}
    agent.policy.class_name='AlignmentActorCritic'
    agent.policy.actor_obs_normalization=False
    agent.policy.critic_obs_normalization=False
    agent.policy.noise_std_type='log'
    agent.policy.init_noise_std=.18
    agent.algorithm.learning_rate=3e-4
    out=Path(cfg['output'])
    out.mkdir(parents=True,exist_ok=False)
    atomic(out/'manifest.json',dict(cfg,objective='Separate detached encoder update immediately after each PPO update',encoder='frame MLP'))

    class Runner(runtime.OnPolicyRunner):
        def save(self,path,infos=None):
            pass

        def log(self,locs,width=80,pad=35):
            super().log(locs,width,pad)
            loss_value=spread=None
            if rows:
                x,y=(torch.cat(v) for v in zip(*rows,strict=True))
                rows.clear()
                policy=self.alg.policy
                with torch.no_grad():
                    target=policy.critic.encode(y)
                z=policy.actor.encode(x)
                loss=(z-target).norm(dim=-1).mean()
                self.alg.optimizer.zero_grad(set_to_none=True)
                (loss*cfg['alignment']).backward()
                torch.nn.utils.clip_grad_norm_(policy.actor.encode.parameters(),1.,error_if_nonfinite=True)
                self.alg.optimizer.step()
                loss_value=float(loss.detach())
                spread=float(z.detach().std(0).mean())
            result=dict(update=locs['it']+1,alignment_loss=loss_value,latent_std=spread,**locs['loss_dict'])
            with (out/'training.jsonl').open('a') as f:
                f.write(json.dumps(result,allow_nan=False)+'\n')

    runner=Runner(vec,agent.to_dict(),log_dir=str(out/'tensorboard'),device=env.device)
    runner.learn(cfg['updates'])
    path=out/'latest.pt'
    runtime.OnPolicyRunner.save(runner,str(path),dict(spec=cfg))
    torch.load(path,map_location='cpu',weights_only=False)
    atomic(out/'complete.json',dict(updates=cfg['updates'],decisions=cfg['updates']*n*agent.num_steps_per_env,
                                   checkpoint=str(path)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--matrix',type=Path,required=True)
    launch(run,p.parse_args())
