"""Asymmetric PPO over residual samples around a frozen oracle R87 controller."""
import argparse
import json
from pathlib import Path

import torch

from r87 import R87, NoiseMix, atomic, launch, sim, Contact, load_student, observed, residual_network, physical
from ppo_hook import ReplayAudit,install


def run(a):
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner
    from runtime import configs
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    env,_=sim(a.envs,a.seed,True,600)
    env.excursion_limit=.1
    contact=Contact(env,{"F1"})
    base,base_payload=load_student(a.base,env.device)
    base.requires_grad_(False)
    corruption=NoiseMix(env.calibrated,a.seed+80501,"mixture" if a.mixture else "clean")
    original,apply=env._get_observations,env._pre_physics_step
    tick=-1
    hidden=base.initial(a.envs,env.device)
    command=cache=None

    @torch.no_grad()
    def observe():
        nonlocal tick,hidden,command,cache
        stamp=int(env.common_step_counter)
        full=original()["policy"]
        if tick!=stamp or cache is None:
            reset=env.episode_length_buf==0
            hidden=hidden.masked_fill(reset[None,:,None],0.)
            cache=observed(env,full,contact.sample(),reset,corruption)
            out,hidden=base.sequence(cache[None],hidden)
            command=out[0][0].clamp(-1,1)
            tick=stamp
        return {"policy":cache,"critic":full}

    def transformed(raw):
        if command is None:
            raise RuntimeError("Missing cached R87 base action")
        return apply(physical(command,raw,a.bound))
    env._get_observations=observe
    env._pre_physics_step=transformed
    _,agent=configs(a.envs,a.seed)
    agent.clip_actions=None
    agent.policy.actor_hidden_dims=[256,128]
    agent.policy.actor_obs_normalization=False
    agent.policy.critic_obs_normalization=True
    agent.policy.noise_std_type="log"
    agent.policy.init_noise_std=.05
    agent.algorithm.learning_rate=3e-5
    agent.algorithm.schedule="fixed"
    agent.algorithm.entropy_coef=0.
    agent.obs_groups={"policy":["policy"],"critic":["critic"]}
    vec=RslRlVecEnvWrapper(env,clip_actions=None)
    a.output.mkdir(parents=True,exist_ok=True)
    diagnostic=None
    milestones=set(a.milestones)|{32,77,153,229,306,a.updates}
    path=a.output/"checkpoint.pt"

    class Runner(OnPolicyRunner):
        def save(self,path,infos=None):
            return

        def log(self,locs,width=80,pad=35):
            super().log(locs,width,pad)
            u=locs["it"]+1
            row=dict(updates=u,decisions=u*a.envs*agent.num_steps_per_env,bound=a.bound,
                     base=str(a.base),mixture=a.mixture,replay=diagnostic.take(),**locs["loss_dict"])
            with (a.output/"training.jsonl").open("a") as log:
                log.write(json.dumps(row,allow_nan=False)+"\n")
            if u%50==0 or u in milestones:
                record=dict(policy=self.alg.policy.state_dict(),motor=self.alg.policy.actor.state_dict(),
                            optimizer=self.alg.optimizer.state_dict(),seed=a.seed,**row)
                targets=[path]
                if u in milestones:
                    targets.append(a.output/f"update-{u:05d}.pt")
                for target in targets:
                    temporary=target.with_suffix(".pending")
                    torch.save(record,temporary)
                    temporary.replace(target)
    runner=Runner(vec,agent.to_dict(),log_dir=str(a.output/"tensorboard"),device=env.device)
    policy=runner.alg.policy
    actor_parameters=[*policy.actor.parameters(),policy.log_std]
    runner.alg.optimizer=torch.optim.Adam([{"params":actor_parameters,"lr":3e-5},
                                          {"params":list(policy.critic.parameters()),"lr":3e-4}])
    torch.nn.init.zeros_(policy.actor[-1].weight)
    torch.nn.init.zeros_(policy.actor[-1].bias)
    diagnostic=ReplayAudit(policy)
    install(runner.alg,diagnostic)
    with torch.no_grad():
        probe=vec.get_observations()
        zero=policy.act_inference(probe)
        torch.testing.assert_close(physical(command,zero,a.bound),command,atol=0,rtol=0)
        raw=policy.act(probe)
        old=policy.get_actions_log_prob(raw)
        torch.testing.assert_close(old,policy.distribution.log_prob(raw).sum(-1),atol=1e-6,rtol=0)
        atomic(a.output/"initial-parity.json",dict(verified=True,environment_bound=a.bound,
               exact_zero_mean_mapping=True,likelihood_object="unclipped Gaussian residual",
               max_sample_effect=float((physical(command,raw,a.bound)-command).abs().max())))
    initial=a.output/"initial.pt"
    if not initial.exists():
        temp=initial.with_suffix(".pending")
        torch.save(dict(base=str(a.base),bound=a.bound,policy=policy.state_dict(),
                        motor=policy.actor.state_dict(),optimizer=runner.alg.optimizer.state_dict()),temp)
        temp.replace(initial)
    start=0
    if path.is_file():
        source=torch.load(path,map_location=env.device,weights_only=True)
        if (str(a.base),a.bound,a.mixture,a.seed)!=(source["base"],source["bound"],source["mixture"],source["seed"]):
            raise ValueError("Existing residual training configuration differs")
        policy.load_state_dict(source["policy"])
        runner.alg.optimizer.load_state_dict(source["optimizer"])
        start=source["updates"]
    elif a.initialize:
        source=torch.load(a.initialize,map_location=env.device,weights_only=True)
        if (source["bound"],source["base"])!=(a.bound,str(a.base)):
            raise ValueError("Residual adaptation requires matching frozen base and action limit")
        policy.load_state_dict(source["policy"])
        runner.alg.optimizer.load_state_dict(source["optimizer"])
    frozen={k:v.detach().clone() for k,v in base.state_dict().items()}
    runner.current_learning_iteration=start
    runner.tot_timesteps=start*a.envs*agent.num_steps_per_env
    if a.updates>start:
        runner.learn(a.updates-start)
    for key,value in base.state_dict().items():
        torch.testing.assert_close(frozen[key],value,rtol=0,atol=0)
    runner.writer.flush()
    atomic(a.output/"complete.json",dict(updates=a.updates,decisions=a.updates*a.envs*agent.num_steps_per_env,
           checkpoint=str(path),frozen_base_verified=True,bound=a.bound,mixture=a.mixture))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=R87)
    p.add_argument("--initialize",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--bound",type=float,required=True)
    p.add_argument("--updates",type=int,required=True)
    p.add_argument("--envs",type=int,default=2048)
    p.add_argument("--seed",type=int,default=956010)
    p.add_argument("--milestones",type=int,nargs="*",default=[])
    p.add_argument("--mixture",action="store_true")
    launch(run,p.parse_args())
