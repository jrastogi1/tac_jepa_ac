"""Adapt the stock precision actor to persistent tactile state estimates."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

SCRIPTS=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SCRIPTS/'tactile_state_estimation'))
sys.path.insert(0,str(SCRIPTS/'tactile_control_diagnostics'))
from common import OLD, TEACHER, estimator_input, public, state_labels
from runtime import configs, launch


def main(args):
    import numpy as np
    import torch
    from environment import PrecisionEnv
    from estimator import Corpus, Tracker, losses, restore
    from evaluate import adapter
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner
    from sensors import attach, enable, enable_contact_processing, read
    from task_math import angle

    torch.set_num_threads(2)
    cfg,agent=configs(args.envs,args.seed)
    enable(cfg)
    agent.obs_groups={'policy':['policy'],'critic':['critic']}
    agent.algorithm.learning_rate=5e-5
    agent.algorithm.clip_param=.1
    agent.algorithm.desired_kl=.008
    milestones=(10_000_000,25_000_000,50_000_000,100_000_000,250_000_000,500_000_000)
    checkpoints={math.ceil(x/(args.envs*16)) for x in milestones}

    def detached(x,ids):
        if x is None:
            return None
        if isinstance(x,tuple):
            return tuple(detached(y,ids) for y in x)
        return x[:,ids].clone()

    class Env(PrecisionEnv):
        def _setup_scene(self):
            super()._setup_scene()
            enable_contact_processing()

        def __init__(self,cfg):
            super().__init__(cfg)
            self.sensor=attach(self)
            self.estimator=restore(args.estimator,self.device)
            self.tolerance=math.radians(5)
            self.required=30
            self.excursion_limit=.1
            self.calibration=self.goal_rot.clone()
            self.tracker=Tracker(self.estimator,self.calibration)
            self.estimate_episode=torch.ones(self.num_envs,dtype=torch.bool,device=self.device)
            self.estimated_probability=.25 if args.transition=='gradual' else 1.
            self.known_goal=torch.zeros_like(self.goal_rot)
            self.known_dwell=torch.zeros_like(self.dwell)
            self.known_verified=torch.zeros_like(self.verified)
            self.tick=-1
            self.public_state=None
            self.lanes=torch.arange(min(32,self.num_envs),device=self.device)
            self.observed_error=None
            self.recorded=[]
            self.count_estimated=torch.zeros((),device=self.device,dtype=torch.long)

        def _reset_idx(self,ids):
            super()._reset_idx(ids)
            lane=self.hand._ALL_INDICES if ids is None else ids
            self.calibration[lane]=self.object_rot[lane]
            flags=torch.zeros_like(self.verified); flags[lane]=True
            self.tracker.reset_lanes(flags,self.calibration)
            self.known_dwell[lane]=0
            self.known_verified[lane]=False
            self.estimate_episode[lane]=torch.rand(len(lane),device=self.device)<self.estimated_probability
            self.tick=-1

        def _get_observations(self):
            x=super()._get_observations()['policy']
            if self.tick!=self.common_step_counter:
                self.tick=self.common_step_counter
                force=read(self.sensor).clone()
                reset=self.episode_length_buf==0
                force[reset]=0
                data=estimator_input(public(x,self.calibration),force)
                if args.online:
                    if not self.recorded:
                        self.h0=detached(self.tracker.h,self.lanes)
                        self.q0=self.tracker.q[self.lanes].clone()
                    self.recorded.append((data[self.lanes].clone(),state_labels(x[self.lanes]),reset[self.lanes]))
                with torch.no_grad():
                    self.public_state=self.tracker.step(data)
                changed=(x[:,48:52]!=self.known_goal).any(-1)
                self.known_goal.copy_(x[:,48:52])
                self.known_dwell[changed]=0
                self.known_verified[changed]=False
                self.observed_error=angle(self.public_state[:,:4],x[:,35:39]).mean()
                close=(angle(self.public_state[:,:4],x[:,48:52])<=self.tolerance)&~reset&~changed
                self.known_dwell=torch.where(close,self.known_dwell+1,0)
                self.known_verified |= self.known_dwell>=30
                if self.common_step_counter:
                    self.count_estimated+=self.estimate_episode.sum()
            estimate=adapter(x,self.public_state,'H6',(self.known_dwell/30).clamp_max(1),
                             self.known_verified.float())
            return {'policy':torch.where(self.estimate_episode[:,None],estimate,x),'critic':x}

    args.output.mkdir(parents=True,exist_ok=False)
    env=Env(cfg)
    vec=RslRlVecEnvWrapper(env,clip_actions=agent.clip_actions)
    if args.online:
        replay=Corpus(OLD/'data')
        optimizer=torch.optim.AdamW([p for p in env.estimator.parameters() if p.requires_grad],lr=1e-4)
        replay_rng=np.random.default_rng(args.seed+1)

    def update_estimator():
        frames=env.recorded
        if not frames:
            return None
        env.recorded=[]
        # cuDNN records the recurrent backward reserve only in training mode.
        env.estimator.train()
        x,y,reset=[torch.stack(z) for z in zip(*frames)]
        q=env.q0.clone()
        h=env.h0
        if h is not None:
            h=tuple(v.clone() for v in h) if isinstance(h,tuple) else h.clone()
        outputs=[]
        for t in range(len(x)):
            flags=reset[t]
            if h is not None:
                shape=flags[None,:,None]
                h=tuple(torch.where(shape,0,v) for v in h) if isinstance(h,tuple) else torch.where(shape,0,h)
            q=torch.where(flags[:,None],x[t,:,64:68],q)
            state,h,_=env.estimator(x[t,None],h,q,flags)
            q=state[0,:,:4]
            outputs.append(state[0])
        on=losses(torch.stack(outputs),y,torch.ones_like(reset),env.estimator.state_scale)[0]
        rx,ry,rv,_=next(replay.groups('train',replay_rng,16))
        r=[torch.from_numpy(a[:64]).to(env.device) for a in (rx,ry,rv)]
        offline=env.estimator(r[0],at_reset=torch.ones(r[0].shape[1],device=env.device,dtype=torch.bool))[0]
        teacher_loss=losses(offline,r[1],r[2],env.estimator.state_scale)[0]
        objective=.5*(on+teacher_loss)
        optimizer.zero_grad()
        objective.backward()
        torch.nn.utils.clip_grad_norm_(env.estimator.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        env.estimator.eval()
        return float(objective.detach())

    class Runner(OnPolicyRunner):
        def save(self,path,infos=None):
            return

        def publish(self,completed):
            target=args.output/f'update-{completed:05d}.pt'
            temp=target.with_suffix('.tmp')
            info=dict(completed=completed,decisions=completed*args.envs*16,envs=args.envs,
                      seed=args.seed,online=args.online,transition=args.transition,
                      estimated_probability=env.estimated_probability,lr=self.alg.learning_rate)
            super().save(str(temp),info)
            state=torch.load(temp,map_location='cpu',weights_only=False)
            model_config=dict(arch=env.estimator.arch,hidden=env.estimator.hidden,
                              representation=env.estimator.representation)
            estimator_state=dict(model_config=model_config,model_state_dict=env.estimator.state_dict(),
                                 optimizer=optimizer.state_dict() if args.online else None)
            state['estimator']=estimator_state
            torch.save(state,temp)
            assert torch.load(temp,map_location='cpu',weights_only=False)['infos']==info
            temp.replace(target)
            estimator=args.output/f'estimator-{completed:05d}.pt'
            temp=estimator.with_suffix('.tmp')
            torch.save(estimator_state,temp)
            restore(temp,'cpu')
            temp.replace(estimator)
            return target,estimator

        def log(self,locs,width=80,pad=35):
            super().log(locs,width,pad)
            complete=locs['it']+1
            # Here upstream PPO has already finished all epochs on this rollout.
            state_loss=update_estimator() if args.online else None
            decisions=complete*args.envs*16
            row=dict(updates=complete,decisions=decisions,physics_steps=decisions*4,
                     probability=env.estimated_probability,estimated_decisions=int(env.count_estimated),
                     mean_orientation_error_deg=math.degrees(float(env.observed_error)),state_loss=state_loss,
                     update_seconds=locs['collection_time']+locs['learn_time'],**locs['loss_dict'])
            env.count_estimated.zero_()
            with (args.output/'training.jsonl').open('a') as f:
                f.write(json.dumps(row,allow_nan=False)+'\n')
            if complete%250==0 or complete in checkpoints or complete==args.updates:
                self.final=self.publish(complete)

    runner=Runner(vec,agent.to_dict(),log_dir=str(args.output/'tensorboard'),device=env.device)
    runner.load(str(TEACHER),load_optimizer=False)
    # The saved actor normalizer is retained and applied as a fixed transform.
    runner.alg.policy.actor_obs_normalization=False
    runner.alg.learning_rate=5e-5
    for group in runner.alg.optimizer.param_groups:
        group['lr']=runner.alg.learning_rate
    start=0
    if args.resume:
        saved=torch.load(args.resume,map_location=env.device,weights_only=False)
        info=runner.load(str(args.resume))
        expected=(args.envs,args.seed,args.online,args.transition)
        if (info['envs'],info['seed'],info['online'],info['transition'])!=expected:
            raise ValueError('Estimator-coupled resume configuration mismatch')
        env.estimator.load_state_dict(saved['estimator']['model_state_dict'])
        if args.online:
            optimizer.load_state_dict(saved['estimator']['optimizer'])
        start=info['completed']
        runner.alg.learning_rate=info['lr']
    started=time.monotonic()
    freeze=[p for name,p in runner.alg.policy.named_parameters() if name.startswith('actor.') or name=='std']
    calibration=min(args.calibrate,args.updates-1) if not start else 0
    if calibration:
        for p in freeze:p.requires_grad_(False)
        runner.current_learning_iteration=0
        runner.learn(calibration)
        for p in freeze:p.requires_grad_(True)
        start=calibration
    schedule=[] if args.transition=='immediate' else [
        (math.ceil(n/(args.envs*16)),p) for n,p in [(10_000_000,.50),(25_000_000,.75),(50_000_000,1.)]]
    for stop in [i for i,_ in schedule if start<i<args.updates]+[args.updates]:
        env.estimated_probability=max([.25]+[p for i,p in schedule if start>=i]) if schedule else 1.
        runner.current_learning_iteration=start
        runner.tot_timesteps=start*args.envs*16
        runner.learn(stop-start)
        start=stop
    runner.writer.flush()
    target,model=runner.final
    row=dict(completed=start,checkpoint=str(target),estimator=str(model),decisions=start*args.envs*16,
             critic_calibration_updates=calibration,elapsed_seconds=time.monotonic()-started)
    temp=args.output/'complete.tmp'
    temp.write_text(json.dumps(row,indent=2)+'\n')
    temp.replace(args.output/'complete.json')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--estimator',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--envs',type=int,default=2048)
    p.add_argument('--updates',type=int,default=320)
    p.add_argument('--transition',choices=['immediate','gradual'],default='immediate')
    p.add_argument('--seed',type=int,default=5501)
    p.add_argument('--calibrate',type=int,default=10)
    p.add_argument('--online',action='store_true')
    p.add_argument('--resume',type=Path)
    launch(main,p.parse_args())
