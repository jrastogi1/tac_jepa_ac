"""Gated precision PPO adaptation using the saved relative-orientation controller."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from shared import O2,TEACHER,ROOT,atomic,launch,sim,multiply,quat_conj
from dagger import actor_input
from models import load_student
from sensor import Contact
from panel import Corruption


def main(a):
    import rsl_rl.runners.on_policy_runner as runtime
    from rsl_rl.networks import MLP
    from scripts.direct_tactile_ppo.train import classes
    from runtime import configs

    torch.set_num_threads(2)
    resume_wrapper = getattr(a, 'resume_wrapper', False)
    actor,ckpt=load_student(a.checkpoint,'cuda:0')
    cfg,agent=configs(a.envs,a.seed)
    env,vec=sim(a.envs,a.seed,True,getattr(a,'ticks',None))
    contact=Contact(env,{'F1'})
    estimated=None
    if a.method:
        from deployment import PoseTracker
        estimated=PoseTracker(a.method,env,'stock',True)
    if a.update_estimator and (estimated is None or estimated.model is None):
        raise ValueError('Online supervision requires a trainable learned pose tracker')
    goals=getattr(a,'goal_factory',None)
    if goals:
        goals(env)
    factory=getattr(a,'coupled_factory',None)
    observer=factory(env,agent.num_steps_per_env) if factory else None
    if observer:
        a.custom_motion_update=observer.update
        a.custom_motion_state=observer.state
    teacher=torch.load(TEACHER,map_location=env.device,weights_only=False)['model_state_dict']
    vec.reset()
    initial=vec.get_observations()['policy']
    rng=torch.Generator(device=env.device).manual_seed(a.seed+73)
    noise=Corruption(a.noise,a.amount,initial[:,52:56],rng)
    noise_factory=getattr(a,'noise_factory',None)
    custom_noise=noise_factory(env,rng) if noise_factory else None
    original=env._get_observations
    tick=-1
    cached=None
    ticks=0
    samples=[]
    if a.update_estimator:
        from estimate import Corpus
        replay=Corpus(Path('runs/spatial-tactile-online-distillation/data'),estimated.sensor)
        replay_groups=iter(replay.groups('train',8,a.seed))
        estimate_optimizer=torch.optim.AdamW(estimated.model.parameters(),lr=3e-5)

    def observations():
        nonlocal tick,cached,ticks
        o=original()['policy']
        stamp=int(env.common_step_counter)
        if stamp==tick and cached is not None:
            return cached
        tick=stamp
        ticks+=1
        reset=env.episode_length_buf==0
        f=contact.sample()
        f['F1'][reset]=0
        selected=observer.step(o,reset) if observer else o
        x=actor_input(selected,env.calibrated,f,'F1','O2')
        uncertainty=torch.zeros_like(x[:,0])
        if estimated:
            q,uncertainty=estimated.step(reset,o)
            x[:,-4:]=multiply(q,quat_conj(o[:,48:52]))
            if a.update_estimator:
                from shared import state_labels
                samples.append((estimated.latest_input[:16].clone(),state_labels(o[:16]),reset[:16].clone()))
        elif custom_noise is not None:
            x[:,-4:]=multiply(custom_noise(o[:,35:39],env.calibrated,reset),quat_conj(o[:,48:52]))
        elif a.noise!='clean':
            corrupted=noise(o[:,52:56])
            probability=min(1.,ticks/2000)
            draw=torch.rand((len(x),1),device=x.device,generator=rng)<probability
            x[:,-4:]=torch.where(draw,corrupted,x[:,-4:])
        if a.uncertainty:
            x=torch.cat((x,uncertainty[:,None]),-1)
        cached={'policy':x,'critic':o}
        return cached
    env._get_observations=observations

    def update_estimator():
        nonlocal replay_groups
        custom_update=getattr(a,'custom_motion_update',None)
        if custom_update is not None:
            return custom_update()
        if not samples or not a.update_estimator:
            return None
        from estimator import losses
        model=estimated.model
        model.train()
        x,y,reset=(torch.stack(v).clone() for v in zip(*samples))
        samples.clear()
        try:
            px,py,valid=next(replay_groups)
        except StopIteration:
            replay_groups=iter(replay.groups('train',8,a.seed+ticks))
            px,py,valid=next(replay_groups)
        rx,ry,keep=[torch.as_tensor(t[:len(x)],device=env.device) for t in (px,py,valid)]
        online=[]
        hidden=None
        for i in range(len(x)):
            if hidden is not None:
                hidden=hidden.masked_fill(reset[i][None,:,None],0.)
            frame,hidden,_=model(x[i:i+1],hidden)
            online.append(frame)
        pred=torch.cat(online)
        demo=model(rx)[0]
        loss=.5*losses(pred,y,torch.ones_like(y[...,0],dtype=torch.bool),model.state_scale)[0]
        if keep.any():
            loss+=.5*losses(demo,ry,keep,model.state_scale)[0]
        estimate_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        estimate_optimizer.step()
        model.eval()
        return float(loss.detach())

    RNN=classes()[1]

    class WarmPolicy(RNN):
        def __init__(self,obs,obs_groups,num_actions,**kwargs):
            super().__init__(obs,obs_groups,num_actions,**kwargs)
            first=actor.embedding[0]
            if a.uncertainty:
                expanded=nn.Linear(first.in_features+1,first.out_features,device=env.device)
                with torch.no_grad():
                    expanded.weight.zero_()
                    expanded.weight[:,:-1].copy_(first.weight)
                    expanded.bias.copy_(first.bias)
                actor.embedding[0]=expanded
            self.memory_a.embedding=actor.embedding
            self.memory_a.rnn=actor.memory
            self.actor=nn.Sequential(actor.motor,nn.Identity() if actor.loss=='A0' else nn.Tanh())
            self.memory_a.train(self.training)
            self.critic=MLP(146,1,[1024,512,256,128],'elu')
            normalizer={k:v for k,v in teacher.items() if k.startswith('critic_obs_normalizer.') and k in self.state_dict()}
            weights={k:v for k,v in teacher.items() if k.startswith('critic.') and k in self.state_dict()
                     and v.shape==self.state_dict()[k].shape}
            if not getattr(a,'fresh_critic',False):
                self.load_state_dict(dict(**normalizer,**weights),strict=False)

    runtime.WarmPolicy=WarmPolicy
    agent.obs_groups={'policy':['policy'],'critic':['critic']}
    agent.policy.class_name='WarmPolicy'
    agent.policy.actor_obs_normalization=False
    agent.policy.critic_obs_normalization=True
    agent.policy.actor_hidden_dims=[256,128]
    agent.policy.init_noise_std=getattr(a,'initial_std',.18)
    agent.policy.noise_std_type='log'
    agent.algorithm.learning_rate=a.lr
    agent.algorithm.clip_param=.1
    agent.algorithm.desired_kl=.008
    if getattr(a,'fixed_learning_rates',False):
        agent.algorithm.schedule='fixed'
        agent.algorithm.entropy_coef=0.
    conf=agent.to_dict()
    conf['policy'].update(rnn_type='gru',rnn_hidden_dim=256)
    a.output.mkdir(parents=True,exist_ok=False)
    atomic(a.output/'manifest.json',dict(seed=a.seed,envs=a.envs,updates=a.iterations,critic_calibration=a.calibrate,
                                         permitted_estimator=a.method,oracle_noise=a.noise,amount=a.amount,
                                         uncertainty=a.uncertainty,source=str(a.checkpoint),
                                         training_ticks=env.max_episode_length,
                                         initial_std=agent.policy.init_noise_std,
                                         noise_mixture=getattr(a,'noise_mixture',None),update_estimator=a.update_estimator or bool(
                                             getattr(a,'custom_motion_update',None))))

    audit=None

    class Runner(runtime.OnPolicyRunner):
        def save(self,path,infos=None):
            return

        def log(self,locs,width=80,pad=35):
            super().log(locs,width,pad)
            iteration=locs['it']+1
            record=dict(updates=iteration,decisions=iteration*a.envs*agent.num_steps_per_env,**locs['loss_dict'])
            # PPO has completed every replay epoch before estimator optimization begins.
            record['estimator_loss']=update_estimator()
            if audit is not None:
                record['ppo_replay']=audit()
            if goals:
                record['external_goals']=int(env.goal_events)
            if observer:
                record['oracle_probability']=observer.rho
                record.update(observer.counter)
            with (a.output/'training.jsonl').open('a') as f:
                f.write(json.dumps(record,allow_nan=False)+'\n')
            interval = getattr(a, 'checkpoint_interval', 0)
            if iteration in (*getattr(a, "extra_save_updates", ()),77,191,306,382,763,a.iterations) or (interval and iteration % interval == 0):
                path=a.output/f'update-{iteration:05d}.pt'
                tmp=path.with_suffix('.tmp')
                model_config=dict(ckpt['model_config'])
                if a.uncertainty:
                    model_config['width']+=1
                payload=dict(model=actor.state_dict(),model_config=model_config,
                             manifest=dict(ckpt['manifest'],uncertainty=a.uncertainty,adapter=a.method),
                             ppo_state=self.alg.policy.state_dict(),optimizer=self.alg.optimizer.state_dict(),**record)
                if a.update_estimator:
                    payload['estimator_state']=estimated.model.state_dict()
                if getattr(a,'custom_motion_state',None) is not None:
                    payload['motion_state']=a.custom_motion_state()
                torch.save(payload,tmp)
                load_student(tmp,'cpu')
                tmp.replace(path)

    runner=Runner(vec,conf,log_dir=str(a.output/'tensorboard'),device=env.device)
    policy=runner.alg.policy
    if getattr(a,'verify_warm_start',False):
        policy.eval()
        with torch.no_grad():
            probe=vec.get_observations()
            expected=actor.sequence(probe['policy'][None],actor.initial(a.envs,env.device))[0][0].squeeze(0)
            applied=policy.act_inference(probe)
            torch.testing.assert_close(applied,expected,rtol=1e-5,atol=1e-6)
            policy.reset()
            sample=policy.act(probe)
            first=policy.get_actions_log_prob(sample)
            policy.reset()
            policy.act(probe)
            ratio=(policy.get_actions_log_prob(sample)-first).exp()
            torch.testing.assert_close(ratio,torch.ones_like(ratio),rtol=0,atol=1e-6)
            policy.reset()
        atomic(a.output/'warm-start-check.json',dict(
            mean_max_abs_error=float((applied-expected).abs().max()),
            likelihood_ratio_max_abs_error=float((ratio-1).abs().max()),
            executed_normalized_std=float((sample.clamp(-1,1)-applied.clamp(-1,1)).std())))
    if getattr(a,'fixed_learning_rates',False):
        actor_parameters=list(policy.memory_a.parameters())+list(policy.actor.parameters())+[policy.log_std]
        critic_parameters=list(policy.critic.parameters())
        runner.alg.optimizer=torch.optim.Adam([
            {'params':actor_parameters,'lr':a.lr},
            {'params':critic_parameters,'lr':3e-4},
        ])
    setup=getattr(a,"ppo_diagnostic_setup",None)
    if setup:
        audit=setup(runner.alg)
    if resume_wrapper:
        policy.load_state_dict(ckpt['ppo_state'])
        runner.alg.optimizer.load_state_dict(ckpt['optimizer'])
        freeze = getattr(a,'freeze','none')
        # Legacy names describe frozen groups. The additional names select the
        # exact trainable groups and preserve the archived exploration state.
        groups = {"embedding":policy.memory_a.embedding, "memory":policy.memory_a.rnn,
                  "head":policy.actor}
        matrix = {
            "embedding": {"embedding"}, "embedding-memory": {"embedding","memory"},
            "embedding-head": {"embedding","head"}, "memory-head": {"memory","head"},
            "actor-all": set(groups),
        }
        if freeze in matrix:
            for key,module in groups.items():
                module.requires_grad_(key in matrix[freeze])
            policy.log_std.requires_grad_(False)
        else:
            if freeze in ('std', 'all'):
                policy.log_std.requires_grad_(False)
            if freeze in ('encoder', 'all'):
                policy.memory_a.requires_grad_(False)
            if freeze=='memory':
                policy.memory_a.embedding.requires_grad_(False)
            if freeze in ('head', 'all', 'memory'):
                policy.actor.requires_grad_(False)
        if getattr(a, "verify_frozen", False):
            policy.log_std.requires_grad_(False)
        frozen = {k: p.detach().clone() for k,p in policy.named_parameters() if not p.requires_grad}
        start = int(ckpt['updates'])
        if not start < a.iterations:
            raise ValueError('End iteration must exceed the loaded iteration')
        policy.reset()
        runner.current_learning_iteration = start
        runner.tot_timesteps = start * a.envs * agent.num_steps_per_env
        runner.learn(a.iterations-start)
        frozen_parity = {}
        for name, parameter in policy.named_parameters():
            if name in frozen:
                torch.testing.assert_close(parameter,frozen[name],rtol=0,atol=0)
                frozen_parity[name] = True
        atomic(a.output/'frozen-parity.json', frozen_parity)
        runner.writer.flush()
        atomic(a.output/'complete.json', dict(updates=a.iterations, resumed_from=start,
               additional_decisions=(a.iterations-start)*a.envs*agent.num_steps_per_env,
               checkpoint=str(a.output/f'update-{a.iterations:05d}.pt')))
        return
    for p in actor.parameters():
        p.requires_grad_(False)
    deviation=getattr(policy,'log_std',None)
    if deviation is not None:
        deviation.requires_grad_(False)
    if a.calibrate:
        runner.learn(a.calibrate)
    for p in actor.parameters():
        p.requires_grad_(True)
    if deviation is not None:
        deviation.requires_grad_(True)
    runner.current_learning_iteration=a.calibrate
    runner.learn(a.iterations-a.calibrate)
    runner.writer.flush()
    atomic(a.output/'complete.json',dict(updates=a.iterations,decisions=a.iterations*a.envs*agent.num_steps_per_env,
                                          checkpoint=str(a.output/f'update-{a.iterations:05d}.pt')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,default=O2)
    p.add_argument('--envs',type=int,default=2048)
    p.add_argument('--iterations',type=int,default=763)
    p.add_argument('--calibrate',type=int,default=10)
    p.add_argument('--method',choices=('proprio','aggregate','spatial','local','multi','quantized','no-palm'))
    p.add_argument('--uncertainty',action='store_true')
    p.add_argument('--update-estimator',action='store_true')
    p.add_argument('--noise',choices=('clean','bias','drift','independent','latency'),default='clean')
    p.add_argument('--amount',type=float,default=0)
    p.add_argument('--seed',type=int,default=5501)
    p.add_argument('--lr',type=float,default=5e-5)
    x=p.parse_args()
    if not 0<=x.calibrate<x.iterations:
        p.error('critic calibration must be shorter than the training run')
    launch(main,x)
