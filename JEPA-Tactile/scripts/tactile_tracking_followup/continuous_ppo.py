"""Privileged continuous-rotation refinement with the stock Allegro action interface."""
import argparse
import json
import math
from pathlib import Path

import torch
from shared import TEACHER,atomic,launch,relative_goal,sim


def main(a):
    from rsl_rl.runners import OnPolicyRunner
    from runtime import configs

    torch.set_num_threads(2)
    _,agent=configs(a.envs,a.seed)
    env,vec=sim(a.envs,a.seed,False)
    axis=torch.zeros((a.envs,3),device=env.device)
    axis[::2,1]=1
    axis[1::2,1]=-1
    fixed_angle=torch.full((a.envs,),math.radians(55),device=env.device)
    get_obs=env._get_observations
    vec.reset()

    def observations():
        env.fixed.fill_(True)
        env.goal_rot.copy_(relative_goal(env.object_rot,axis,fixed_angle))
        return get_obs()

    def reward():
        speed=(env.object_angvel*axis).sum(-1)
        off=env.object_angvel-speed[:,None]*axis
        position=(env.object_pos-env.in_hand_pos).norm(dim=-1)
        action=env.actions.clamp(-1,1)
        r=speed.clamp(-4,4)/2.-.025*off.square().sum(-1)-10*position-.002*action.square().sum(-1)
        env.extras['log']={'signed_speed':speed.mean(),'off_axis':off.norm(dim=-1).mean(),
                           'drops':env.reset_terminated.float().mean()}
        return r

    env._get_observations=observations
    env._get_rewards=reward
    agent.algorithm.learning_rate=5e-5 if not a.from_scratch else 3e-4
    agent.algorithm.desired_kl=.008
    a.output.mkdir(parents=True,exist_ok=False)
    atomic(a.output/'manifest.json',dict(seed=a.seed,envs=a.envs,updated_from=None if a.from_scratch else str(TEACHER),
                     reward='clip(axis_speed,-4,4)/2 - .025*off_axis_norm**2 - 10*position_distance - .002*clipped_action_squared_sum',
                     updates=a.iterations,rolling_goal_deg=55,axis='balanced plus/minus Y'))

    class Runner(OnPolicyRunner):
        def log(self,locs,width=80,pad=35):
            super().log(locs,width,pad)
            completed=locs['it']+1
            row=dict(updates=completed,decisions=completed*a.envs*agent.num_steps_per_env,**locs['loss_dict'])
            with (a.output/'training.jsonl').open('a') as f:
                f.write(json.dumps(row,allow_nan=False)+'\n')
            if completed in (77,191,382,763,a.iterations):
                path=a.output/f'update-{completed:05d}.pt'
                tmp=path.with_suffix('.tmp')
                super().save(str(tmp),{'completed':completed,'task':'continuous-y'})
                bundle=torch.load(tmp,map_location='cpu',weights_only=False)
                if bundle['infos']['completed']!=completed:
                    raise RuntimeError('Incomplete continuous teacher checkpoint')
                tmp.replace(path)

    runner=Runner(vec,agent.to_dict(),log_dir=str(a.output/'tensorboard'),device=env.device)
    if not a.from_scratch:
        runner.load(str(TEACHER),load_optimizer=False)
        runner.current_learning_iteration=0
    runner.learn(a.iterations)
    runner.writer.flush()
    atomic(a.output/'complete.json',dict(updates=a.iterations,decisions=a.iterations*a.envs*agent.num_steps_per_env,
                                          checkpoint=str(a.output/f'update-{a.iterations:05d}.pt')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--envs',type=int,default=8192)
    p.add_argument('--seed',type=int,default=5501)
    p.add_argument('--iterations',type=int,default=763)
    p.add_argument('--from-scratch',action='store_true')
    launch(main,p.parse_args())
