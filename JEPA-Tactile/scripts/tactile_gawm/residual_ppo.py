"""Train a bounded correction while PPO retains the unsquashed sample likelihood."""
import argparse
import json
from pathlib import Path

import torch

from sim import TICKS, Contact, atomic, launch, sim, multiply
from jepa_tactile.tactile_gawm.model import Proposal,columns,quaternion_matrix
from scripts.tactile_gawm.train import load_world,save


def actor_features(z,decoded,goal,prev,elapsed,base):
    return torch.cat((z,decoded[...,:12],columns(goal),prev,elapsed,base),-1)


def run(a):
    from rsl_rl.runners import OnPolicyRunner
    from runtime import configs
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    world=load_world(a.world,"cuda").requires_grad_(False)
    if world.information!="strict":
        raise ValueError("Residual deployment cannot receive physical labels")
    proposal=Proposal().cuda().eval().requires_grad_(False)
    pretrained=torch.load(a.proposal,map_location="cuda",weights_only=True)
    if Path(pretrained["source_world"]).resolve()!=a.world.resolve():
        raise ValueError("Proposal was fitted to a different world")
    proposal.load_state_dict(pretrained["model"])
    env,_=sim(a.envs,a.seed,True,TICKS)
    env.excursion_limit=.1
    contact=Contact(env,{"F6"},corrected_centroid=True)
    n,device=env.num_envs,env.device
    generator=torch.Generator(device=device).manual_seed(a.seed+732)
    q=torch.zeros(n,4,device=device)
    q[:,0]=1
    command=torch.zeros(n,16,device=device)
    before=env._reset_idx
    original=env._get_observations
    apply=env._pre_physics_step
    h=z_prev=base=cache=None
    tick=-1

    def reset(ids):
        nonlocal tick
        tick=-1
        before(ids)
        lanes=env.hand._ALL_INDICES if ids is None else ids
        sample=torch.nn.functional.normalize(torch.randn((len(lanes),4),device=device,generator=generator),dim=-1)
        half=torch.rand(len(lanes),device=device,generator=generator)<.15
        sample[half,0]=0
        sample[half]=torch.nn.functional.normalize(sample[half],dim=-1)
        q[lanes]=sample
        env.goal_rot[lanes]=multiply(q[lanes],env.calibrated[lanes])
        env.fixed[lanes]=True
        command[lanes]=0

    @torch.no_grad()
    def observe():
        nonlocal h,z_prev,base,cache,tick
        stamp=int(env.common_step_counter)
        critic=original()["policy"]
        if tick==stamp and cache is not None:
            return {"policy":cache,"critic":critic}
        reset_mask=env.episode_length_buf==0
        touch=contact.sample()["F6"]
        touch[reset_mask]=0
        if h is not None:
            h=h.masked_fill(reset_mask[None,:,None],0.)
        z,h=world.observe(touch[:,None],command[:,None],h)
        current=z[:,0]
        prior=current if z_prev is None else torch.where(reset_mask[:,None],current,z_prev)
        dec=world.physical(prior,current)
        age=env.episode_length_buf[:,None].float()/TICKS
        goal=quaternion_matrix(q)
        base=proposal(current,dec,goal,command,age)
        cache=actor_features(current,dec,goal,command,age,base)
        z_prev=current
        tick=stamp
        return {"policy":cache,"critic":critic}

    def act(raw):
        if base is None:
            raise RuntimeError("Residual sampled before belief update")
        command.copy_((base+a.bound*raw.tanh()).clamp(-1.,1.))
        return apply(command)

    env._reset_idx=reset
    env._get_observations=observe
    env._pre_physics_step=act
    _,agent=configs(n,a.seed)
    agent.clip_actions=None
    agent.policy.actor_hidden_dims=[128,128]
    agent.policy.actor_obs_normalization=False
    agent.policy.critic_obs_normalization=True
    agent.policy.init_noise_std=.05
    agent.policy.noise_std_type="scalar"
    agent.algorithm.learning_rate=3e-5
    agent.algorithm.schedule="fixed"
    agent.algorithm.entropy_coef=0
    agent.obs_groups={"policy":["policy"],"critic":["critic"]}
    vec=RslRlVecEnvWrapper(env,clip_actions=None)
    a.output.mkdir(parents=True,exist_ok=True)
    point=a.output/"checkpoint.pt"

    class Runner(OnPolicyRunner):
        def save(self,path,infos=None):
            return
        def log(self,locs,width=80,pad=35):
            super().log(locs,width,pad)
            update=locs["it"]+1
            record=dict(updates=update,decisions=update*n*agent.num_steps_per_env,
                        residual_limit=a.bound,**locs["loss_dict"])
            with (a.output/"training.jsonl").open("a") as f:
                f.write(json.dumps(record,allow_nan=False)+"\n")
            if update%32==0 or update in (77,153,229,a.updates):
                payload=dict(model=self.alg.policy.state_dict(),motor=self.alg.policy.actor.state_dict(),
                             optimizer=self.alg.optimizer.state_dict(),world=str(a.world),
                             proposal=str(a.proposal),seed=a.seed,bound=a.bound,**record)
                save(point,payload)
                if update in (77,153,229,a.updates):
                    save(a.output/f"update-{update}.pt",payload)
    runner=Runner(vec,agent.to_dict(),log_dir=str(a.output/"tensorboard"),device=device)
    runner.alg.optimizer=torch.optim.Adam([
        {"params":list(runner.alg.policy.actor.parameters())+[runner.alg.policy.std],"lr":3e-5},
        {"params":list(runner.alg.policy.critic.parameters()),"lr":3e-4}])
    last=runner.alg.policy.actor[-1]
    torch.nn.init.zeros_(last.weight)
    torch.nn.init.zeros_(last.bias)
    start=0
    if point.exists():
        checkpoint=torch.load(point,map_location=device,weights_only=True)
        if (checkpoint["seed"],checkpoint["bound"],checkpoint["proposal"])!=(a.seed,a.bound,str(a.proposal)):
            raise ValueError("Existing residual checkpoint belongs to a different arm")
        runner.alg.policy.load_state_dict(checkpoint["model"])
        runner.alg.optimizer.load_state_dict(checkpoint["optimizer"])
        start=checkpoint["updates"]
    runner.current_learning_iteration=start
    runner.tot_timesteps=start*n*agent.num_steps_per_env
    if start<a.updates:
        runner.learn(a.updates-start)
    atomic(a.output/"complete.json",dict(updates=a.updates,decisions=a.updates*n*agent.num_steps_per_env,
           checkpoint=str(point),world=str(a.world),proposal=str(a.proposal),bound=a.bound,
           reward="native precision",actor="raw Gaussian residual, mapped only at simulator boundary"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--world",type=Path,required=True)
    p.add_argument("--proposal",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--updates",type=int,required=True)
    p.add_argument("--bound",type=float,required=True)
    p.add_argument("--envs",type=int,default=2048)
    p.add_argument("--seed",type=int,default=363195)
    launch(run,p.parse_args())
