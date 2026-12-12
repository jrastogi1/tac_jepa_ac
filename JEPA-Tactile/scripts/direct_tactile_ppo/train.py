"""Direct recurrent asymmetric PPO with stock actions and a privileged value function."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tactile_control_diagnostics'))
from common import policy_input
from runtime import configs, launch


def classes():
    import torch
    from torch import nn
    from rsl_rl.modules import ActorCritic, ActorCriticRecurrent
    from rsl_rl.networks import MLP, Memory
    from rsl_rl.utils import unpad_trajectories

    class EmbeddedMemory(Memory):
        def __init__(self,features,encoded=False,trainable=False):
            super().__init__(256,256,1,'gru')
            self.sensor_encoder=None
            if encoded:
                from student import Encoder
                self.sensor_encoder=Encoder().requires_grad_(trainable)
                features=features-48+32
            self.embedding=nn.Sequential(nn.Linear(features,256),nn.ELU(),nn.Linear(256,256),nn.ELU())

        def forward(self,x,masks=None,hidden_state=None):
            if self.sensor_encoder is not None:
                p=x[...,:-48]
                force=x[...,-48:].reshape(*x.shape[:-1],16,3)*20.
                x=torch.cat((p,self.sensor_encoder(force)),-1)
            return super().forward(self.embedding(x),masks,hidden_state)

    class FeedforwardValueInput(nn.Module):
        hidden_state=None

        def forward(self,x,masks=None,hidden_state=None):
            if masks is not None:
                return unpad_trajectories(x,masks)
            if self.hidden_state is None:
                # The upstream recurrent storage expects both memories. The
                # critic is feedforward and its one stored channel stays zero.
                self.hidden_state=x.new_zeros((1,len(x),1))
            return x.unsqueeze(0)

        def reset(self,dones=None):
            if dones is None:
                self.hidden_state=None

    class Recurrent(ActorCriticRecurrent):
        def __init__(self,obs,obs_groups,num_actions,sensor_encoder=False,encoder_trainable=False,**kw):
            super().__init__(obs,obs_groups,num_actions,**kw)
            self.memory_a=EmbeddedMemory(obs['policy'].shape[-1],sensor_encoder,encoder_trainable)
            self.memory_c=FeedforwardValueInput()
            self.critic=MLP(146,1,[1024,512,256,128],'elu')

    return ActorCritic,Recurrent


def make_policy(variant,device):
    import torch
    from tensordict import TensorDict
    ff,rnn=classes()
    mode=ff if variant in ('R0','R1') else rnn
    x=TensorDict({'policy':torch.zeros((2,76 if variant in ('R0','R2') else 124),device=device),
                  'critic':torch.zeros((2,146),device=device)},batch_size=[2])
    common=dict(actor_obs_normalization=False,critic_obs_normalization=True,
                actor_hidden_dims=[256,128] if mode is rnn else [256,256,128],
                critic_hidden_dims=[1024,512,256,128],activation='elu',
                noise_std_type='log',init_noise_std=1.)
    if mode is rnn:
        common.update(rnn_type='gru',rnn_hidden_dim=256,sensor_encoder=variant.startswith('D'),encoder_trainable=variant=='D5')
    return mode(x,{'policy':['policy'],'critic':['critic']},16,**common).to(device)


def restore_policy(path,device):
    import torch
    saved=torch.load(path,map_location=device,weights_only=False)
    variant=saved['infos']['variant']
    model=make_policy(variant,device)
    model.load_state_dict(saved['model_state_dict'])
    return model.eval(),variant


def main(args):
    import torch
    import rsl_rl.runners.on_policy_runner as runner_module
    from environment import PrecisionEnv
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from sensors import attach,enable,enable_contact_processing,read
    from task_math import CURRICULUM

    torch.set_num_threads(2)
    if args.envs % 4:
        raise ValueError('The recurrent minibatches require environments divisible by four')
    spec=classes()
    runner_module.EmbeddedTactileActorCritic=spec[1]
    recurrent=args.variant not in ('R0','R1')
    tactile=args.variant not in ('R0','R2')
    cfg,agent=configs(args.envs,args.seed)
    cfg.observation_space=124 if tactile else 76
    if tactile:
        enable(cfg)
    agent.obs_groups={'policy':['policy'],'critic':['critic']}
    # Fixed physical scaling prevents likelihood changes from actor normalizer
    # updates between rollout and PPO replay.
    agent.policy.actor_obs_normalization=False
    agent.policy.critic_obs_normalization=True
    agent.policy.actor_hidden_dims=[256,128] if recurrent else [256,256,128]
    agent.policy.noise_std_type='log'
    agent.save_interval=250
    if recurrent:
        agent.policy.class_name='EmbeddedTactileActorCritic'
    agent_cfg=agent.to_dict()
    if recurrent:
        agent_cfg['policy'].update(rnn_type='gru',rnn_hidden_dim=256,
                                   sensor_encoder=args.variant.startswith('D'),encoder_trainable=args.variant=='D5')
    schedule=([(0,.2,3),(2,math.radians(8),10),(4,math.radians(5),15),(6,math.radians(5),30)] if args.smoke
              else [(int(a*args.total_updates/20000),b,c) for a,b,c in CURRICULUM])

    class Env(PrecisionEnv):
        def _setup_scene(self):
            super()._setup_scene()
            if tactile:
                enable_contact_processing()

        def __init__(self,cfg):
            super().__init__(cfg)
            self.excur=.1
            self.excursion_limit=self.excur
            self.sensor=attach(self) if tactile else None
            self.calibration=self.goal_rot.clone()

        def _reset_idx(self,ids):
            super()._reset_idx(ids)
            ids=self.hand._ALL_INDICES if ids is None else ids
            self.calibration[ids]=self.object_rot[ids]

        def _get_observations(self):
            x=super()._get_observations()['policy']
            f=None
            if self.sensor:
                f=read(self.sensor).clone()
                f[self.episode_length_buf==0]=0
            public=policy_input(x,self.calibration,f)
            return {'policy':public,'critic':x}

    args.output.mkdir(parents=True,exist_ok=False)
    env=Env(cfg)
    vec=RslRlVecEnvWrapper(env,clip_actions=agent.clip_actions)
    checkpoint_dir=args.output/'checkpoints'
    checkpoint_dir.mkdir()

    class Runner(runner_module.OnPolicyRunner):
        def save(self,path,infos=None):
            # User-facing checkpoints are completed-update counts, not indices.
            return

        def publish(self,completed):
            ident=dict(variant=args.variant,completed=completed,envs=args.envs,seed=args.seed,
                       total_updates=args.total_updates,decisions=completed*args.envs*16,
                       stage=env.stage,lr=self.alg.learning_rate)
            p=checkpoint_dir/f'update-{completed:05d}.pt'
            tmp=p.with_suffix('.tmp')
            super().save(str(tmp),ident)
            check=torch.load(tmp,map_location='cpu',weights_only=False)
            assert check['infos']==ident and check['optimizer_state_dict']['state']
            tmp.replace(p)
            return p

        def log(self,locs,width=80,pad=35):
            super().log(locs,width,pad)
            completed=locs['it']+1
            record=dict(updates=completed,decisions=completed*args.envs*16,
                        physics_steps=completed*args.envs*64,stage=env.stage+1,
                        elapsed_update_seconds=locs['collection_time']+locs['learn_time'],
                        mode_decisions=env.mode_decisions.tolist(),metrics=env.metrics.tolist(),
                        learning_rate=self.alg.learning_rate,**locs['loss_dict'])
            assert sum(record['mode_decisions'])==args.envs*16
            env.mode_decisions.zero_()
            env.metrics.zero_()
            with (args.output/'training.jsonl').open('a') as f:
                f.write(json.dumps(record,allow_nan=False)+'\n')
            if completed%250==0 or completed==args.end_update or completed in args.save_at:
                self.final_path=self.publish(completed)

    runner=Runner(vec,agent_cfg,log_dir=str(args.output/'tensorboard'),device=env.device)
    start=0
    if args.variant in ('D2','D3','D4','D5') and not args.resume:
        if args.encoder is None:
            raise ValueError(f'{args.variant} needs a matching pretrained encoder')
        payload=torch.load(args.encoder,map_location=env.device,weights_only=True)
        expected={'D2':6,'D3':7,'D4':8,'D5':8}[args.variant]
        if payload['variant']!=expected:
            raise ValueError('Encoder objective does not match the requested variant')
        runner.alg.policy.memory_a.sensor_encoder.load_state_dict(payload['encoder'])
    if args.resume:
        if args.require_complete:
            previous=json.loads(args.require_complete.read_text())
            if Path(previous['checkpoint']).resolve()!=args.resume.resolve():
                raise ValueError('Previous segment did not publish the final checkpoint')
        state=runner.load(str(args.resume))
        if (state['variant'],state['envs'],state['seed'],state['total_updates'])!=(args.variant,args.envs,args.seed,args.total_updates):
            raise ValueError('Resume configuration mismatch')
        start=state['completed']
        runner.alg.learning_rate=state['lr']
        assert all(g['lr']==state['lr'] for g in runner.alg.optimizer.param_groups)
    if not start<args.end_update<=args.total_updates:
        raise ValueError('Segment end does not follow the saved completed update')
    report=dict(variant=args.variant,seed=args.seed,gpu=torch.cuda.get_device_name(),
                envs=args.envs,rollout=16,total_updates=args.total_updates,end_update=args.end_update,
                curriculum=schedule,policy=agent_cfg['policy'],critic_obs=146,
                actor_obs=cfg.observation_space,planned_decisions=args.total_updates*args.envs*16,
                resumed_from=str(args.resume) if args.resume else None)
    (args.output/'manifest.json').write_text(json.dumps(report,indent=2,default=str)+'\n')
    if args.smoke:
        from tensordict import TensorDict
        model=runner.alg.policy
        with torch.inference_mode():
            obs=vec.get_observations()
            a=model.act_inference(obs)
            assert torch.isfinite(a).all()
            model.reset()
            obs2=TensorDict({'policy':obs['policy'],'critic':obs['critic']+50},
                            batch_size=obs.batch_size,device=env.device)
            torch.testing.assert_close(model.act_inference(obs2),a)
            model.reset()
            if tactile:
                change=obs.clone()
                change['policy'][:,-48:]+=1
                b=model.act_inference(change)
                assert (a-b).abs().max()>1e-5
                model.reset()
            if recurrent:
                model.act_inference(obs)
                old=model.memory_a.hidden_state.clone()
                done=torch.arange(args.envs,device=env.device)%2==0
                model.reset(done)
                assert not model.memory_a.hidden_state[:,done].any()
                torch.testing.assert_close(model.memory_a.hidden_state[:,~done],old[:,~done])
                model.reset()
        initial={k:v.clone() for k,v in model.actor.state_dict().items()}
        def finite_gradients(optimizer,ps,kw):
            assert all(torch.isfinite(p.grad).all() for g in optimizer.param_groups for p in g['params'] if p.grad is not None)
        runner.alg.optimizer.register_step_pre_hook(finite_gradients)
        base_update = runner.alg.update
        def checked_update():
            storage=runner.alg.storage
            assert all(torch.isfinite(v).all() for v in (storage.actions,storage.values,storage.advantages,storage.returns))
            if recurrent:
                obs,acts,_,_,_,logp,_,_,hidden,mask=next(storage.recurrent_mini_batch_generator(4,1))
                with torch.no_grad():
                    model.act(obs,masks=mask,hidden_state=hidden[0])
                    current=model.get_actions_log_prob(acts)
                    torch.testing.assert_close(current,logp.squeeze(-1),atol=2e-4,rtol=2e-5)
            return base_update()
        runner.alg.update=checked_update
    started=time.monotonic()
    for stop in [b for b,_,_ in schedule if start<b<args.end_update]+[args.end_update]:
        env.set_curriculum(start,schedule)
        runner.current_learning_iteration=start
        runner.tot_timesteps=start*args.envs*16
        runner.learn(stop-start)
        start=stop
    if args.smoke:
        assert any(not torch.equal(initial[k],v) for k,v in runner.alg.policy.actor.state_dict().items())
    runner.writer.flush()
    result=dict(completed=start,checkpoint=str(runner.final_path),decisions=start*args.envs*16,
                elapsed_seconds=time.monotonic()-started,peak_reserved_bytes=torch.cuda.max_memory_reserved())
    tmp=args.output/'complete.tmp'
    tmp.write_text(json.dumps(result,indent=2)+'\n')
    tmp.replace(args.output/'complete.json')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--envs',type=int,default=8192)
    p.add_argument('--encoder',type=Path)
    p.add_argument('--seed',type=int,default=5501)
    p.add_argument('--variant',choices=['R0','R1','R2','R3','D1','D2','D3','D4','D5'],default='R3')
    p.add_argument('--total-updates',type=int,default=20000)
    p.add_argument('--end-update',type=int,default=20000)
    p.add_argument('--resume',type=Path)
    p.add_argument('--require-complete',type=Path)
    p.add_argument('--save-at',type=int,nargs='*',default=[])
    p.add_argument('--smoke',action='store_true')
    launch(main,p.parse_args())
