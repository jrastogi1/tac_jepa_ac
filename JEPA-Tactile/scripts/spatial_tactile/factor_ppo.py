"""Optional privileged PPO refinement after factorized imitation qualification fails."""
import argparse
import json
from pathlib import Path

from base import TEACHER, atomic, configs, launch
from models import load_factor
import torch


def main(a):
    import math
    import rsl_rl.runners.on_policy_runner as runtime
    from environment import PrecisionEnv
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.modules import ActorCritic

    torch.set_num_threads(2)
    cfg,agent=configs(a.envs,a.seed)
    env=PrecisionEnv(cfg)
    env.tolerance=math.radians(5)
    env.required=30
    vec=RslRlVecEnvWrapper(env,clip_actions=agent.clip_actions)
    factor=load_factor(a.checkpoint,env.device)

    class FactorizedPolicy(ActorCritic):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.actor=factor
            old=torch.load(TEACHER,map_location=env.device,weights_only=True)['model_state_dict']
            compatible={k:v for k,v in old.items() if k.startswith(('critic.','critic_obs_normalizer.'))
                        and k in self.state_dict() and self.state_dict()[k].shape==v.shape}
            self.load_state_dict(compatible,strict=False)

    runtime.FactorizedPolicy=FactorizedPolicy
    agent.policy.class_name='FactorizedPolicy'
    agent.policy.actor_obs_normalization=False
    agent.policy.init_noise_std=.25
    agent.algorithm.learning_rate=5e-5
    agent.algorithm.desired_kl=.008
    agent.algorithm.clip_param=.1
    a.output.mkdir(parents=True,exist_ok=False)
    atomic(a.output/'manifest.json',dict(seed=a.seed,envs=a.envs,rollout=agent.num_steps_per_env,
        updates=a.iterations,tolerance_deg=5,dwell=30,checkpoint=str(a.checkpoint),teacher=str(TEACHER)))

    class Runner(runtime.OnPolicyRunner):
        def save(self,path,infos=None):
            return

        def log(self,locs,width=80,pad=35):
            super().log(locs,width,pad)
            step=locs['it']+1
            row=dict(updates=step,decisions=step*a.envs*agent.num_steps_per_env,
                     total_seconds=locs['collection_time']+locs['learn_time'],**locs['loss_dict'])
            with (a.output/'training.jsonl').open('a') as f:
                f.write(json.dumps(row,allow_nan=False)+'\n')
            if step%250==0 or step==a.iterations:
                path=a.output/f'update-{step:05d}.pt'
                pending=path.with_suffix('.tmp')
                torch.save(dict(latent=factor.latent,model=factor.state_dict(),policy=self.alg.policy.state_dict(),
                                optimizer=self.alg.optimizer.state_dict(),completed=step),pending)
                load_factor(pending,'cpu')
                pending.replace(path)

    runner=Runner(vec,agent.to_dict(),log_dir=str(a.output/'tensorboard'),device=env.device)
    runner.learn(a.iterations)
    runner.writer.flush()
    atomic(a.output/'complete.json',dict(updates=a.iterations,decisions=a.iterations*a.envs*agent.num_steps_per_env,
                checkpoint=str(a.output/f'update-{a.iterations:05d}.pt')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--seed',type=int,default=5501)
    p.add_argument('--envs',type=int,default=8192)
    p.add_argument('--iterations',type=int,default=763)
    launch(main,p.parse_args())
