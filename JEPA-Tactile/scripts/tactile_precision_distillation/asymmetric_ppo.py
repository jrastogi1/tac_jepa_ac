"""Fine-tune a distilled actor with sensor-only inputs and a privileged critic."""
import argparse
import json
import math
from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SCRIPTS/'precision_stock_ppo'))
sys.path.insert(0,str(SCRIPTS/'geometry_precision_ppo'))
from runtime import configs, launch
from sensors import current_stock_teacher, qualified_teacher


def main(args):
    import torch
    from torch import nn
    from environment import PrecisionEnv
    from geometry import configure
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner
    from sensors import attach, enable, enable_contact_processing, read
    from student import Student

    if args.current_stock_teacher:
        current_stock_teacher(args.teacher,args.geometry)
    else:
        qualified_teacher(args.qualification,args.teacher,args.geometry)
    saved = torch.load(args.student,map_location='cpu',weights_only=True)
    history = saved['history']
    cfg,agent = configs(args.envs,args.seed)
    configure(cfg,args.geometry)
    cfg.episode_length_s = 20.
    cfg.observation_space = {'policy':history*122,'critic':146}
    enable(cfg)
    agent.obs_groups = {'policy':['policy'],'critic':['critic']}
    # BC uses the native sensor/proprio units. Critic normalization is preserved.
    agent.policy.actor_obs_normalization = False
    agent.policy.init_noise_std = .15
    agent.algorithm.learning_rate = 5e-5
    agent.algorithm.entropy_coef = .001
    agent.algorithm.clip_param = .1
    agent.algorithm.desired_kl = .006

    class Env(PrecisionEnv):
        def _setup_scene(self):
            super()._setup_scene()
            enable_contact_processing()

        def __init__(self,cfg):
            super().__init__(cfg)
            self.sensor = attach(self)
            self.calibration = self.goal_rot.clone()
            self.memory = torch.zeros(self.num_envs,history,122,device=self.device)
            self.reset_memory = torch.ones(self.num_envs,dtype=torch.bool,device=self.device)
            self.observed_tick = -1
            self.tolerance, self.required = math.radians(5), 30
            self.excursion_limit = .1

        def _reset_idx(self,ids):
            super()._reset_idx(ids)
            ids = self.hand._ALL_INDICES if ids is None else ids
            # Initial deployment uses one fixed target, with reset calibration available.
            change = ids[~self.fixed[ids]]
            self.fixed[ids] = True
            if len(change):
                self._sample(change)
            self.calibration[ids] = self.object_rot[ids]
            self.reset_memory[ids] = True

        def _get_observations(self):
            pre = super()._get_observations()['policy']
            force = read(self.sensor).flatten(1).clone()
            force[self.reset_memory] = 0.
            visible = torch.cat((pre[:,:32],pre[:,108:140],pre[:,-6:-4],
                                 self.calibration,self.goal_rot,force),dim=-1)
            if self.observed_tick != self.common_step_counter:
                self.memory.copy_(torch.cat((self.memory[:,1:],visible[:,None]),dim=1))
                self.observed_tick = self.common_step_counter
            self.memory[self.reset_memory] = visible[self.reset_memory,None]
            self.reset_memory.zero_()
            return {'policy':self.memory.flatten(1).clone(),'critic':pre}

    class Actor(nn.Module):
        def __init__(self):
            super().__init__()
            self.student = Student(saved['variant'])
            self.student.load_state_dict(saved['model'])

        def forward(self,x):
            h = x.reshape(-1,history,122)
            return self.student(h[:,:,:74],h[:,:,74:].reshape(-1,history,16,3))

    class Runner(OnPolicyRunner):
        def _construct_algorithm(self,obs):
            algorithm = super()._construct_algorithm(obs)
            algorithm.policy.actor = Actor().to(self.device)
            reference = torch.load(args.teacher,map_location=self.device,weights_only=False)['model_state_dict']
            compatible = {k:v for k,v in reference.items()
                          if k.startswith(('critic.','critic_obs_normalizer.'))}
            model = algorithm.policy.state_dict()
            assert all(model[k].shape==v.shape for k,v in compatible.items())
            model.update(compatible)
            algorithm.policy.load_state_dict(model)
            algorithm.optimizer = type(algorithm.optimizer)(algorithm.policy.parameters(),**algorithm.optimizer.defaults)
            return algorithm

        def save(self,path,infos=None):
            path=Path(path)
            tmp=path.with_suffix('.tmp')
            completed=self.current_learning_iteration+1
            state=dict(completed=completed,decisions=completed*args.envs*16,
                       envs=args.envs,seed=args.seed,critic_calibration=args.critic_calibration)
            if infos:
                state.update(infos)
            super().save(str(tmp),state)
            torch.load(tmp,map_location='cpu',weights_only=False)
            tmp.replace(path)

    args.output.mkdir(parents=True,exist_ok=False)
    env = Env(cfg)
    vec = RslRlVecEnvWrapper(env,clip_actions=agent.clip_actions)
    runner = Runner(vec,agent.to_dict(),log_dir=str(args.output),device=env.device)
    start = 0
    if args.resume:
        info = runner.load(str(args.resume))
        if info['envs']!=args.envs or info['seed']!=args.seed:
            raise ValueError('Resume environment count and seed must match the checkpoint')
        start = info['completed']
        runner.current_learning_iteration = start
        runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]['lr']
    if not start < args.updates:
        raise ValueError('Target update must exceed the saved adaptation count')
    if args.critic_calibration and start==0:
        calibration = min(args.critic_calibration,args.updates-1)
        frozen = [p for name,p in runner.alg.policy.named_parameters()
                  if not name.startswith('critic.') and p.requires_grad]
        for parameter in frozen:
            parameter.requires_grad_(False)
        runner.learn(calibration)
        for parameter in frozen:
            parameter.requires_grad_(True)
        start = calibration
        runner.current_learning_iteration = start
    runner.tot_timesteps = start*args.envs*16
    runner.learn(args.updates-start)
    target = args.output/f'update-{args.updates:05d}.pt'
    runner.save(str(target),{'completed':args.updates,'decisions':args.updates*args.envs*16})
    verified = torch.load(target,map_location='cpu',weights_only=False)
    assert verified['infos']['completed']==args.updates
    torch.save(dict(model=runner.alg.policy.actor.student.state_dict(),variant=saved['variant'],
                    history=history),args.output/'student.pt')
    (args.output/'complete.json').write_text(json.dumps(dict(completed=args.updates,
        checkpoint=str(target), decisions=args.updates*args.envs*16,geometry=args.geometry,
        qualification=str(args.qualification),initialized_from=str(args.student)))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--qualification',type=Path)
    mode.add_argument('--current-stock-teacher',action='store_true')
    p.add_argument('--teacher',type=Path,required=True)
    p.add_argument('--student',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--geometry',required=True)
    p.add_argument('--envs',type=int,default=1024)
    p.add_argument('--updates',type=int,default=1000)
    p.add_argument('--seed',type=int,default=3801)
    p.add_argument('--resume',type=Path)
    p.add_argument('--critic-calibration',type=int,default=0)
    launch(main,p.parse_args())
