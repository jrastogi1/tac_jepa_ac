"""Concurrent SO(3) estimation and PPO on the stock Allegro."""
import argparse
import json
import math
import os
import shutil
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tactile_motion_tracking'))
from common_motion import FrozenTeacher, atomic, launch
from core import Belief, actor_input, angular, exp, filter_alpha, initialize, log_jacobian, product, rho

ROOT=Path('runs/ecrl-so3')
WEIGHTS=(.25,1.,.1,.25)


def make_runtime(spec):
    import rsl_rl.runners.on_policy_runner as runners
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.modules import ActorCritic
    from runtime import configs
    from environment import PrecisionEnv
    from sensor import Contact
    from sensors import enable, enable_contact_processing
    from task_math import dwell_update

    class BoundedActor(ActorCritic):
        # RSL stores the Gaussian draw. The environment receives tanh(draw).
        # KL is invariant to this shared bijection. Entropy uses the base Gaussian.
        def get_actions_log_prob(self, raw):
            return super().get_actions_log_prob(raw)-log_jacobian(raw).sum(-1)

    runners.BoundedActor=BoundedActor
    n,steps=spec['envs'],spec.get('steps',32)
    sensor=spec.get('sensor','F0')
    sensor_width={'F0':0,'F2':112,'F6':576}[sensor]
    cfg,agent=configs(n,spec['seed'])
    cfg.episode_length_s=spec.get('seconds',20.)
    if sensor!='F0':
        enable(cfg)
    alpha=filter_alpha(cfg.sim.dt*cfg.decimation,spec.get('tau',0.))
    training=spec.get('phase','train')=='train'
    coupled=not spec.get('privileged',False)

    class Env(PrecisionEnv):
        def _setup_scene(self):
            super()._setup_scene()
            if sensor!='F0':
                enable_contact_processing()

        def __init__(self):
            super().__init__(cfg)
            self.channels=Contact(self,{sensor},corrected_centroid=True) if sensor!='F0' else None
            self.estimator=Belief(80+sensor_width).to(self.device)
            self.lanes=torch.arange(min(spec.get('supervised_lanes',128),n),device=self.device)
            self.tolerance=math.radians(spec.get('tolerance',20))
            self.required=spec.get('dwell',3)
            self.belief=None
            self.calibration=self.goal_rot.clone()
            self.cal_position=self.in_hand_pos.clone()
            self.frame=-1
            self.oracle=torch.ones(n,dtype=torch.bool,device=self.device)
            self.probability=1.
            self.mode=spec.get('evaluation_mode','estimated')
            self.capture_data=None
            self.frames=[]
            self.previous_training_target=None
            self.anchor_probability=spec.get('anchor_probability',0.)
            self.supervision_counters={'optimizer_steps':0,'valid_predictions':0,'anchor_predictions':0}
            self.initial_belief=None
            self.estimated_decisions=0
            self.tracking_count=0
            self.travel=torch.zeros((),device=self.device)
            self.previous_truth=None
            self.training_offset=0
            self.last_error=torch.zeros(n,device=self.device)
            self.last_goal=torch.zeros_like(self.goal_rot)
            self.nominal=self.hand.data.default_joint_pos.clone()

        def _sample(self, ids):
            # The previous public target is the reference on goal changes.
            reference=self.calibration[ids] if hasattr(self,'calibration') else self.object_rot[ids]
            category=torch.bucketize(torch.rand(len(ids),device=self.device),
                                    torch.tensor([.4,.6,.75,.9],device=self.device))
            axis=F.normalize(torch.randn(len(ids),3,device=self.device),dim=-1)
            axis[category==2]=axis.new_tensor([0.,1.,0.])
            amount=torch.rand(len(ids),device=self.device)*math.pi
            amount=torch.where(category==3,math.pi,amount)
            amount=torch.where(category==4,amount*.15,amount)
            amount=torch.where((category==4)&(torch.rand_like(amount)<.2),0.,amount)
            amount=torch.where((category==2)&(torch.rand_like(amount)<.5),-amount,amount)
            delta=exp(axis*amount[:,None])
            delta[category==3,0]=0.
            haar=F.normalize(torch.randn(len(ids),4,device=self.device),dim=-1)
            self.goal_rot[ids]=product(torch.where((category==0)[:,None],haar,delta),reference)

        def _reset_idx(self, ids):
            super()._reset_idx(ids)
            lane=self.hand._ALL_INDICES if ids is None else ids
            if hasattr(self,'calibration'):
                self.calibration[lane]=self.object_rot[lane]
                self.cal_position[lane]=(self.object_pos if spec.get('calibration')=='I0' else self.in_hand_pos)[lane]
                if self.evaluation is None:
                    self.fixed[lane]=spec.get('panel')!='successive'
                    self._sample(lane)
                self.last_goal[lane]=0.
                self.last_error[lane]=0.
                self.frame=-1

        def _pre_physics_step(self, raw):
            if training:
                self.estimated_decisions+=(~self.oracle).sum()
            bounded=raw.tanh()
            if alpha!=1.:
                lo,hi=self.hand_dof_lower_limits,self.hand_dof_upper_limits
                current=2*(self.cur_targets-lo)/(hi-lo)-1
                bounded=current.lerp(bounded,alpha)
            super()._pre_physics_step(bounded)

        def _get_dones(self):
            drop,timeout=super()._get_dones()
            self.physical_drop=drop.clone()
            self.tracking_end=torch.zeros_like(drop)
            if training and coupled and spec.get('tracking_end',True):
                update=self.common_step_counter//steps+self.training_offset
                limit=180 if update<100 else (90 if update<250 else (60 if update<500 else 45))
                if limit<180:
                    self.tracking_end=(self.last_error>math.radians(limit))&~self.oracle&~drop&~timeout
                    self.tracking_count+=self.tracking_end.sum()
            return drop|self.tracking_end,timeout

        def _get_rewards(self):
            e=angular(self.object_rot,self.goal_rot)
            old=e if not hasattr(self,'prior_goal') else self.prior_goal
            same=(self.goal_rot==self.last_goal).all(-1)
            progress=torch.where(same,old-e,0.)
            drop=self.physical_drop
            if spec.get('reward')=='historical':
                reward=super()._get_rewards()
                award=self.dwell==self.required
            else:
                dwell,award=dwell_update(e,~self.reset_buf,self.dwell,self.verified,self.tolerance,self.required)
                self.dwell.copy_(dwell)
                self.verified|=award
                lo,hi=self.hand_dof_lower_limits,self.hand_dof_upper_limits
                applied=self.cur_targets
                prior=getattr(self,'prior_target',applied)
                cap=math.radians(spec.get('progress_cap',2.))
                near=(1-e/math.radians(30.)).clamp(0,1)
                terms={'progress':progress.clamp(-math.pi,cap)/cap,
                       'position':-.1*((self.object_pos-self.in_hand_pos).norm(dim=-1)/.05).square().clamp_max(25.),
                       'joint':-.02*((self.hand_dof_pos-self.nominal)/(hi-lo)).pow(4).mean(-1),
                       'smooth':-.02*(2*(applied-prior)/(hi-lo)).square().mean(-1),
                       'hold':.25*(e<=self.tolerance).float(),
                       'near_omega':-.05*near*self.object_angvel.square().sum(-1).clamp_max(50.),
                       'verified':5.*award.float(),'drop':-10.*drop.float(),
                       'tracking_timeout':-2.*self.tracking_end.float()}
                reward=sum(terms.values())
                self.extras['log']={f'reward/{name}':v.mean() for name,v in terms.items()}
            if self.capture_data is not None:
                self.capture_data(e,award,drop)
            self.prior_goal=e.clone()
            self.last_goal.copy_(self.goal_rot)
            self.prior_target=self.cur_targets.clone()
            if spec.get('reward')!='historical':
                switch=(award&~self.fixed).nonzero().flatten()
                if spec.get('panel')=='successive':
                    switch=((self.episode_length_buf%150==0)&~self.reset_buf).nonzero().flatten()
                if len(switch):
                    self._sample(switch)
                    self.dwell[switch]=0
                    self.verified[switch]=False
            return reward

        def _get_observations(self):
            obs=super()._get_observations()['policy']
            if self.frame==self.common_step_counter:
                return self.cached
            self.frame=self.common_step_counter
            reset=self.episode_length_buf==0
            if self.frame%steps==0 or self.belief is None:
                self.probability=(rho(self.frame//steps+self.training_offset,spec.get('decay',1000))
                                  if coupled else 1.) if training else float(self.mode=='oracle')
                self.oracle=torch.rand(n,device=self.device)<self.probability
            lo,hi=self.hand_dof_lower_limits,self.hand_dof_upper_limits
            error=2*(self.hand_dof_pos-self.cur_targets)/(hi-lo)
            previous=self.actions.masked_fill(reset[:,None],0.)
            public=torch.cat((obs[:,:32],obs[:,124:140],error,previous),-1)
            if self.channels:
                signal=self.channels.sample()[sensor]
                public=torch.cat((public,signal.masked_fill(reset[:,None],0.)),-1)
            target=torch.cat((obs[:,32:39],obs[:,39:42],obs[:,42:45]/.2),-1)
            truth=target[:,3:7]
            if self.previous_truth is not None:
                self.travel+=(angular(truth,self.previous_truth)*(~reset)).sum()
            self.previous_truth=truth.clone()
            init=initialize(self.cal_position,self.calibration)
            state=init if self.belief is None else self.belief
            if (training and coupled or spec.get('phase') in ('warm','observer')) and self.frame>0:
                if not self.frames:
                    self.initial_belief=state[self.lanes].clone()
                self.frames.append((public[self.lanes].clone(),target[self.lanes].clone(),
                                    reset[self.lanes].clone(),init[self.lanes].clone(),
                                    self.previous_training_target))
                self.previous_training_target=target[self.lanes].clone()
            state=torch.where(reset[:,None],init,state)
            with torch.no_grad():
                proposed=self.estimator(public,state)
                self.belief=torch.where(reset[:,None],init,proposed)
            self.last_error=angular(self.belief[:,3:7],target[:,3:7])
            pose=torch.where(self.oracle[:,None],target[:,:7],self.belief[:,:7])
            task=obs[:,[140,141,144,145]]
            self.cached={'policy':actor_input(public,pose,obs[:,48:52],task),'critic':obs}
            return self.cached

    env=Env()
    vec=RslRlVecEnvWrapper(env,clip_actions=None)
    agent.obs_groups={'policy':['policy'],'critic':['critic']}
    agent.num_steps_per_env=steps
    agent.policy.class_name='BoundedActor'
    agent.policy.actor_hidden_dims=[512,512,256,128]
    agent.policy.critic_hidden_dims=[512,512,256,128]
    agent.policy.init_noise_std=.35
    agent.policy.noise_std_type='log'
    agent.policy.actor_obs_normalization=False
    agent.policy.critic_obs_normalization=False
    agent.algorithm.learning_rate=3e-4
    agent.algorithm.desired_kl=.016
    agent.algorithm.entropy_coef=.001
    agent.algorithm.num_learning_epochs=5
    agent.algorithm.num_mini_batches=4
    return env,vec,agent,runners.OnPolicyRunner


def update_estimator(env,opt):
    if not env.frames:
        return None
    records=env.frames
    env.frames=[]
    from core import components
    from scripts.tactile_literature_followup.anchors import unroll

    obs,target,reset,init=(torch.stack(fields) for fields in zip(*(r[:4] for r in records),strict=True))
    previous=torch.stack([r[4] if r[4] is not None else r[1] for r in records])
    anchors=torch.cat((previous,torch.zeros_like(init[...,13:])),dim=-1)
    use_anchor=torch.rand(reset.shape,device=reset.device)<env.anchor_probability
    if records[0][4] is None:
        use_anchor[0]=False
    valid=~reset
    count=valid.sum()
    if not int(count):
        return None
    state=unroll(env.estimator,obs,env.initial_belief,reset,init,use_anchor,anchors)
    total=(components(state,target)*valid[...,None]).sum((0,1))
    terms=total/count.clamp_min(1.)
    loss=(terms*terms.new_tensor(WEIGHTS)).sum()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(env.estimator.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    env.supervision_counters['optimizer_steps']+=1
    env.supervision_counters['valid_predictions']+=int(count)
    env.supervision_counters['anchor_predictions']+=int((use_anchor&valid).sum())
    return terms.detach().tolist()


def run(a):
    torch.set_num_threads(2)
    spec=json.loads(a.matrix.read_text())[int(os.getenv('SLURM_ARRAY_TASK_ID','0'))]
    torch.manual_seed(spec['seed'])
    out=a.output_root/spec['name']
    if (out/'complete.json').is_file():
        return
    out.mkdir(parents=True,exist_ok=True)
    atomic(out/'manifest.json',spec)
    env,vec,config,Base=make_runtime(spec)
    optimizer=torch.optim.AdamW(env.estimator.parameters(),lr=3e-4)
    started=time.monotonic()

    class Runner(Base):
        def save(self,path,infos=None):
            pass

        def log(self,locs,width=80,pad=35):
            n=locs['it']+1
            loss=update_estimator(env,optimizer)
            row=dict(updates=n,decisions=n*spec['envs']*config.num_steps_per_env,
                     next_oracle_probability=env.probability,estimated=int(env.estimated_decisions),
                     tracking_terminations=int(env.tracking_count),state_loss=loss,
                     estimator_counters=dict(env.supervision_counters),
                     mean_physical_step_deg=float(env.travel.rad2deg())/(spec['envs']*config.num_steps_per_env),
                     rollout_seconds=locs['collection_time'],ppo_seconds=locs['learn_time'],
                     orientation_error_deg=float(env.last_error.mean().rad2deg()),
                     seconds=time.monotonic()-started,**locs['loss_dict'])
            env.estimated_decisions=0
            env.tracking_count=0
            env.travel.zero_()
            with (out/'training.jsonl').open('a') as fp:
                fp.write(json.dumps(row,allow_nan=False)+'\n')
            if n<=4 or n%25==0 or n==spec['updates']:
                super().log(locs,width,pad)
            if n in (1,50,100,250,500,750,1000,1500,2000,3000,4000,spec['updates']):
                path=out/'latest.pt'
                tmp=path.with_suffix('.tmp')
                checkpoint=dict(spec=spec,update=n,model=self.alg.policy.state_dict(),belief=env.estimator.state_dict(),
                                estimator_counters=dict(env.supervision_counters))
                if not spec['name'].startswith(('smoke-','bench-')):
                    checkpoint.update(optimizer=self.alg.optimizer.state_dict(),belief_optimizer=optimizer.state_dict(),
                                      rng=torch.random.get_rng_state(),device_rng=torch.cuda.get_rng_state())
                torch.save(checkpoint,tmp)
                torch.load(tmp,weights_only=True,map_location='cpu')
                tmp.replace(path)
                if n in (250,1000,2000) and n<spec['updates'] and shutil.disk_usage(out).free>160*1024**2:
                    archive=out/f'milestone-{n:04d}.pt'
                    temp=archive.with_suffix('.tmp')
                    torch.save(dict(model=self.alg.policy.state_dict(),belief=env.estimator.state_dict()),temp)
                    temp.replace(archive)

    runner=Runner(vec,config.to_dict(),log_dir=str(out/'tensorboard'),device=env.device)
    if spec.get('phase')=='evaluate':
        evaluate(spec,env,vec,runner,out)
        return
    if spec.get('phase')=='warm':
        imitate(spec,env,vec,runner,out)
        return
    if spec.get('phase')=='observer':
        fit_observer(spec,env,vec,runner,optimizer,out)
        return
    if spec.get('warm'):
        warm=torch.load(spec['warm'],map_location=env.device,weights_only=True)
        runner.alg.policy.actor.load_state_dict(warm['actor'])
        env.estimator.load_state_dict(warm['belief'])
    last=out/'latest.pt'
    remaining=spec['updates']
    if last.exists():
        saved=torch.load(last,map_location=env.device,weights_only=True)
        if saved['spec']!=spec:
            raise ValueError('Cannot resume a different experiment')
        runner.alg.policy.load_state_dict(saved['model'])
        runner.alg.optimizer.load_state_dict(saved['optimizer'])
        env.estimator.load_state_dict(saved['belief'])
        optimizer.load_state_dict(saved['belief_optimizer'])
        env.supervision_counters.update(saved.get('estimator_counters',{}))
        runner.current_learning_iteration=saved['update']
        env.training_offset=saved['update']
        torch.random.set_rng_state(saved['rng'].cpu())
        torch.cuda.set_rng_state(saved['device_rng'].cpu())
        remaining-=saved['update']
    if remaining:
        runner.learn(remaining)
    atomic(out/'complete.json',dict(checkpoint=str(last),updates=spec['updates'],
           decisions=spec['updates']*spec['envs']*config.num_steps_per_env,seconds=time.monotonic()-started))


def evaluate(spec,env,vec,runner,out):
    from scripts.tactile_control_diagnostics.evaluate import evaluation_scenario
    import numpy as np
    from analysis import episode
    n=spec['envs']
    panel=spec.get('panel','distill')
    if panel!='successive':
        _,_,axis,degrees,_=evaluation_scenario(dict(panel=panel,n=n,index=spec.get('index',0),
                                                   ticks=env.max_episode_length,seed_offset=227000,shard=spec.get('index',0)))
        env.evaluation=(torch.tensor(axis,device=env.device,dtype=torch.float32),
                        torch.deg2rad(torch.tensor(degrees,device=env.device,dtype=torch.float32)))
    else:
        degrees=[None]*n
    state=torch.load(spec['checkpoint'],map_location=env.device,weights_only=True)
    if 'actor' in state:
        runner.alg.policy.actor.load_state_dict(state['actor'])
    else:
        runner.alg.policy.load_state_dict(state['model'])
    env.estimator.load_state_dict(state['belief'])
    runner.alg.policy.eval()
    obs,_=vec.reset()
    alive=torch.ones(n,dtype=torch.bool,device=env.device)
    trace=[]
    errors=[]

    def capture(error,award,drop):
        z=torch.zeros_like(error)
        trace.append(torch.cat((torch.stack((error,(env.object_pos-env.start_pos).norm(dim=-1),z,z,
                           award,drop,alive),-1),env.object_angvel,env.object_pos,env.object_rot),-1).cpu().numpy())

    env.capture_data=capture
    with torch.inference_mode():
        for _ in range(env.max_episode_length):
            assert env.oracle.all() if env.mode=='oracle' else not env.oracle.any()
            errors.append(torch.stack((env.last_error,alive)).cpu().numpy())
            obs,_,done,_=vec.step(runner.alg.policy.act_inference(obs))
            alive&=~done.bool()
    arr=np.asarray(trace)
    from scripts.tactile_literature_followup.evaluation import tolerance_metrics

    tolerance=tolerance_metrics(arr[:,:,0],arr[:,:,6].astype(bool),arr[:,:,5].astype(bool))
    items=[]
    for i,deg in enumerate(degrees):
        row=episode(arr[:,i],env.max_episode_length)
        frames=arr[arr[:,i,6].astype(bool),i]
        for bound in (5,10,20,30):
            inside=(np.rad2deg(frames[:,0])<=bound)&~frames[:,5].astype(bool)
            row[f'terminal_{bound}']=bool(len(inside)==env.max_episode_length and inside[-1])
            row[f'strict_{bound}']=bool((inside[2:]&inside[1:-1]&inside[:-2]).any())
        row['tolerances']={
            threshold:{metric:bool(values[i]) for metric,values in metrics.items()}
            for threshold,metrics in tolerance.items()
        }
        row.update(requested_deg=float(deg) if deg is not None else None,seed=spec['seed'],lane=i)
        items.append(row)
    track=np.asarray(errors)
    valid=track[:,1].astype(bool)
    masked=np.rad2deg(track[:,0][valid])
    if spec.get('save_trace'):
        temp=out/'trace.tmp.npz'
        np.savez_compressed(temp,trajectory=arr,tracking=track)
        temp.replace(out/'trace.npz')
    tolerance_totals={
        threshold:{metric:int(values.sum()) for metric,values in metrics.items()}
        for threshold,metrics in tolerance.items()
    }
    atomic(out/'complete.json',dict(n=n,tolerances=tolerance_totals,terminal=sum(r['terminal'] for r in items),strict=sum(r['strict'] for r in items),
           drops=sum(r['drop'] for r in items),mean_orientation_error_deg=float(masked.mean()),
           p95_orientation_error_deg=float(np.quantile(masked,.95)),episodes=items,checkpoint=spec['checkpoint']))


def imitate(spec,env,vec,runner,out):
    teacher=FrozenTeacher().to(env.device).eval()
    actor=runner.alg.policy.actor
    opt=torch.optim.AdamW(actor.parameters(),lr=3e-4)
    observer=torch.optim.AdamW(env.estimator.parameters(),lr=3e-4)
    obs,_=vec.reset()
    for update in range(1,spec['updates']+1):
        inputs=[]
        targets=[]
        with torch.no_grad():
            for _ in range(spec.get('steps',32)):
                command=teacher(obs['critic']).clamp(-1,1)
                inputs.append(obs['policy'].clone())
                targets.append(command)
                obs,_,_,_=vec.step(torch.atanh(command.clamp(-.999999,.999999)))
        xx,yy=[torch.cat(rows,0) for rows in (inputs,targets)]
        terms=update_estimator(env,observer)
        for _ in range(4):
            for ids in torch.randperm(len(xx),device=env.device).split(8192):
                loss=(actor(xx[ids]).tanh()-yy[ids]).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        if update%20==0 or update==spec['updates']:
            checkpoint=out/'warm.pt'
            tmp=checkpoint.with_suffix('.tmp')
            torch.save(dict(actor=actor.state_dict(),belief=env.estimator.state_dict()),tmp)
            tmp.replace(checkpoint)
            with (out/'training.jsonl').open('a') as f:
                f.write(json.dumps(dict(update=update,queries=update*len(xx),action_loss=float(loss.detach()),
                                        estimator=terms))+'\n')
    atomic(out/'complete.json',dict(checkpoint=str(checkpoint),queries=spec['updates']*len(xx)))


def fit_observer(spec,env,vec,runner,optimizer,out):
    actor=torch.load(spec['checkpoint'],map_location=env.device,weights_only=True)
    runner.alg.policy.load_state_dict(actor['model'])
    if spec.get('observer_start'):
        previous=torch.load(spec['observer_start'],map_location=env.device,weights_only=True)
        env.estimator.load_state_dict(previous['belief'])
    runner.alg.policy.eval()
    obs,_=vec.reset()
    for n in range(1,spec['updates']+1):
        with torch.no_grad():
            for _ in range(spec['steps']):
                obs,_,_,_=vec.step(runner.alg.policy.act_inference(obs))
        terms=update_estimator(env,optimizer)
        with (out/'training.jsonl').open('a') as f:
            f.write(json.dumps(dict(updates=n,decisions=n*spec['envs']*spec['steps'],state_loss=terms,
                                         estimator_counters=dict(env.supervision_counters)))+'\n')
    path=out/'latest.pt'
    tmp=path.with_suffix('.tmp')
    torch.save(dict(model=runner.alg.policy.state_dict(),belief=env.estimator.state_dict(),
                    belief_optimizer=optimizer.state_dict()),tmp)
    torch.load(tmp,weights_only=True,map_location='cpu')
    tmp.replace(path)
    atomic(out/'complete.json',dict(checkpoint=str(path),updates=n,decisions=n*spec['envs']*spec['steps']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matrix',type=Path,required=True)
    parser.add_argument('--output-root',type=Path,default=ROOT)
    launch(run,parser.parse_args())
