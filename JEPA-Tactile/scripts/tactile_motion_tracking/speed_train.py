"""Warm privileged PPO for angular-velocity tracking and active zero-speed hold."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
from common_motion import FrozenTeacher, TEACHER, angle, atomic, launch, relative_goal, sim

SCALE = math.radians(120.)


def velocity_input(policy, command):
    inputs=torch.cat((policy,command/SCALE),-1)
    inputs[...,42:45]=0.
    return inputs


class SpeedExpert(nn.Module):
    def __init__(self, path, device):
        super().__init__()
        data = torch.load(path, map_location=device, weights_only=True)['model_state_dict']
        layers = []
        for i in (0, 2, 4, 6, 8):
            w = data[f'actor.{i}.weight']
            layer = nn.Linear(w.shape[1], w.shape[0], device=device)
            layer.weight.data.copy_(w)
            layer.bias.data.copy_(data[f'actor.{i}.bias'])
            layers.append(layer)
            if i != 8:
                layers.append(nn.ELU())
        self.actor = nn.Sequential(*layers).eval()
        self.register_buffer('mean',data['actor_obs_normalizer._mean'])
        self.register_buffer('std',data['actor_obs_normalizer._std'])
        self.requires_grad_(False)

    def act(self, policy, command):
        return self.actor((velocity_input(policy, command)-self.mean)/(self.std+.01))


def warm_initialize(model, source):
    template = model.state_dict()
    for key, dest in template.items():
        previous = source[key]
        if dest.shape == previous.shape:
            dest.copy_(previous)
        elif key in ('actor.0.weight','critic.0.weight'):
            dest[:, :146].copy_(previous)
            dest[:, 146:].zero_()
        elif '_obs_normalizer.' in key and dest.shape[-1] == 149:
            dest[..., :146].copy_(previous)
        else:
            raise ValueError(f'Unexpected warm-start shape for {key}: {dest.shape} vs {previous.shape}')
    model.load_state_dict(template)


def run(a):
    from rsl_rl.runners import OnPolicyRunner
    from runtime import configs
    torch.set_num_threads(2)
    _, agent = configs(a.envs,a.seed)
    env, vec = sim(a.envs,a.seed,False,600)
    vec.reset()
    raw_obs=env._get_observations
    y_axis=torch.zeros((a.envs,3),device=env.device)
    y_axis[:,1]=1.
    anchored=env.object_rot.clone()
    speed=torch.zeros(a.envs,device=env.device)
    last=torch.full((a.envs,),-1,device=env.device,dtype=torch.long)
    until=torch.zeros_like(last)
    axis=y_axis.clone()
    signed_options=torch.tensor([0,0,15,30,60,90,120,-15,-30,-60,-90,-120],device=env.device)*math.pi/180
    rng=torch.Generator(device=env.device).manual_seed(a.seed+7)

    def observations():
        tick=env.episode_length_buf
        change=(tick>=until)|(tick<last)
        ids=change.nonzero().flatten()
        count=len(ids)
        speed[ids]=signed_options[torch.randint(len(signed_options),(count,),device=env.device,generator=rng)]
        until[ids]=tick[ids]+torch.randint(15,121,(count,),device=env.device,generator=rng)
        anchored[ids]=env.object_rot[ids]
        if a.arbitrary_axis and count:
            new_axis=torch.nn.functional.normalize(torch.randn((count,3),device=env.device,generator=rng),dim=-1)
            blend=torch.rand((count,1),device=env.device,generator=rng)<.5
            axis[ids]=torch.where(blend,y_axis[ids],new_axis)
        last.copy_(tick)
        env.fixed.fill_(True)
        offset=(speed/SCALE)*math.radians(55.)
        env.goal_rot.copy_(torch.where((speed==0)[:,None],anchored,relative_goal(env.object_rot,axis,offset)))
        obs=raw_obs()
        obs['policy']=velocity_input(obs['policy'],axis*speed[:,None])
        return obs

    def reward():
        w=env.object_angvel
        signed=(w*axis).sum(-1)
        off=(w-signed[:,None]*axis).norm(dim=-1)
        position=(env.object_pos-env.in_hand_pos).norm(dim=-1)
        error=(signed-speed).abs()
        anchor_error=angle(env.object_rot,anchored)
        r_speed=torch.exp(-(error/.70).square())
        r_off=-.15*(off/2.).square().clamp_max(9.)
        r_position=-.22*(position/.08).square().clamp_max(9.)
        r_action=-.025*env.actions.clamp(-1,1).square().mean(-1)
        r_hold=.45*torch.exp(-(w.norm(dim=-1)/.40).square()-(anchor_error/.25).square())*(speed==0)
        r_retention=.13-2.*env.reset_terminated.float()
        env.extras['log']={'speed_error_rad_s':error.mean(),'off_axis_rad_s':off.mean(),
            'drop':env.reset_terminated.float().mean(),'zero_fraction':(speed==0).float().mean(),
            **{f'reward/{k}':v.mean() for k,v in zip(('speed','offaxis','position','action','hold','retention'),
                            (r_speed,r_off,r_position,r_action,r_hold,r_retention))}}
        return r_speed+r_off+r_position+r_action+r_hold+r_retention

    env._get_observations=observations
    env._get_rewards=reward
    agent.algorithm.learning_rate=5e-5
    agent.algorithm.desired_kl=.008
    agent.policy.init_noise_std=.18
    agent.save_interval=200
    a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'complete.json').exists():
        return
    atomic(a.output/'manifest.json',dict(seed=a.seed,envs=a.envs,updates=a.iterations,initial=str(a.resume or TEACHER),
        speeds_deg_s=[0,15,30,60,90,120],durations_ticks=[15,120],arbitrary_axis=a.arbitrary_axis,
        actor_true_angular_velocity=False,initial_action_noise_std=.18,
        reward=dict(speed_sigma_rad_s=.70,offaxis_weight=.15,position_weight=.22,action_weight=.025,
                   hold_weight=.45,hold_velocity_sigma=.40,hold_angle_sigma=.25,retention=.13,drop_penalty=2.)))

    class Runner(OnPolicyRunner):
        def log(self,locs,width=80,pad=35):
            super().log(locs,width,pad)
            updates=locs['it']+1
            with (a.output/'training.jsonl').open('a') as f:
                f.write(json.dumps(dict(updates=updates,decisions=updates*a.envs*agent.num_steps_per_env,
                                       **locs['loss_dict']),allow_nan=False)+'\n')

    runner=Runner(vec,agent.to_dict(),log_dir=str(a.output/'tensorboard'),device=env.device)
    if a.resume:
        runner.load(str(a.resume), load_optimizer=False)
        runner.current_learning_iteration=0
    else:
        src=torch.load(TEACHER,map_location=env.device,weights_only=False)
        warm_initialize(runner.alg.policy,src['model_state_dict'])
        with torch.no_grad():
            obs=vec.get_observations()['policy']
            original=FrozenTeacher().to(env.device).eval()
            net=runner.alg.policy
            # Appended commands have zero initial influence, including after normalization.
            after=net.actor(net.actor_obs_normalizer(obs))
            before=original(obs[:,:146])
            max_difference=float((after-before).abs().max())
            if max_difference>2e-4:
                raise RuntimeError(f'Warm start changed actor actions by {max_difference}')
            if getattr(net,'std',None) is not None:
                net.std.fill_(.18)
            else:
                net.log_std.fill_(math.log(.18))
            value_head=next(layer for layer in reversed(net.critic) if isinstance(layer,nn.Linear))
            value_head.weight.zero_()
            value_head.bias.zero_()
        atomic(a.output/'warm-start.json',dict(maximum_action_difference=max_difference,
                    initial_action_noise_std=.18,reset_task_value_head=True))
    runner.learn(a.iterations)
    out=a.output/'teacher.pt'
    temporary=a.output/'teacher.tmp'
    decisions=a.iterations*a.envs*agent.num_steps_per_env
    runner.save(str(temporary), {'completed':a.iterations,'decisions':decisions, 'task':'velocity'})
    probe=SpeedExpert(temporary,env.device)
    with torch.inference_mode():
        obs=vec.get_observations()['policy']
        torch.testing.assert_close(probe.act(obs[:,:146],obs[:,146:]*SCALE),
                                   runner.alg.policy.actor(runner.alg.policy.actor_obs_normalizer(obs)),rtol=2e-5,atol=3e-5)
    temporary.replace(out)
    atomic(a.output/'complete.json',dict(updates=a.iterations,decisions=decisions,checkpoint=str(out)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume',type=Path)
    p.add_argument('--arbitrary-axis',action='store_true')
    p.add_argument('--envs',type=int,default=4096)
    p.add_argument('--seed',type=int,default=7801)
    p.add_argument('--iterations',type=int,default=382)
    launch(run,p.parse_args())
