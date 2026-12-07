"""Run asymmetric PPO teachers, LeWM distillation, or closed-loop CEM in native TacSL Gym."""
import argparse
from collections import deque
import json
from pathlib import Path

from isaacgym import gymapi  # Load the native bindings before torch.
import numpy as np
import torch
from torch.nn import functional as F

from jepa_tactile.reorientation.gym_env import GymReorientationEnv
from jepa_tactile.reorientation.lewm_jai import TactileLeWM
from jepa_tactile.reorientation.lewm_control import AsymmetricTeacher, LeWMStudent, goal_panel, sample_goals
from jepa_tactile.reorientation.lewm_planner import LatentPlanner
from jepa_tactile.reorientation.tactile_ppo import goal_quaternion, quaternion_error
from train_tactile_lewm import digest, save


def append(path, record):
    with path.open('a') as f:
        f.write(json.dumps(record, allow_nan=False)+'\n')


class Experiment:
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda:0')
        self.rng = np.random.default_rng(args.seed)
        torch.manual_seed(args.seed)
        self.source = args.source
        protocol = json.loads((args.source/'protocol.json').read_text())
        self.groups = protocol['grasp_groups']
        sets = [set(self.groups[k]) for k in ('train','validation','test')]
        assert sum(map(len,sets)) == len(set.union(*sets))
        bank_path = args.source/'bootstrap/stable-grasps.pt'
        assert protocol['backend']=='native-isaacgym' and digest(bank_path)==protocol['hashes']['bootstrap/stable-grasps.pt']
        self.bank = torch.load(bank_path,map_location='cpu',weights_only=False)
        self.hindsight = None
        self.world = self.student = self.teacher = self.planner = None
        if args.world:
            base = torch.load(args.world,map_location=self.device,weights_only=False)
            self.world = TactileLeWM().to(self.device)
            self.world.load_state_dict(base['model'])
            self.world.eval().requires_grad_(False)
            self.world_scale = base['config']['native_action_scale']
            self.student = LeWMStudent(self.world, .3/self.world_scale).to(self.device)
        if args.teacher or args.mode == 'teacher':
            saved = torch.load(args.teacher,map_location=self.device,weights_only=False) if args.teacher else None
            variant = saved['variant'] if saved else args.variant
            self.teacher = AsymmetricTeacher(variant).to(self.device)
            if saved:
                self.teacher.load_state_dict(saved['teacher'])
                self.teacher.requires_grad_(False)
        if args.student:
            student = torch.load(args.student,map_location=self.device,weights_only=False)
            assert student['world_sha256'] == digest(args.world)
            self.student.load_state_dict(student['student'])
        if args.mode == 'cem':
            self.planner = LatentPlanner(self.world, args.source, .3/self.world_scale, base['config'].get('collection'))
        config = json.loads(Path('configs/reorientation-v1.json').read_text())
        config['action_scale'] = .3
        self.env = GymReorientationEnv(args.envs, config)
        self.manifest = dict(mode=args.mode, variant=self.teacher.variant if self.teacher else None, method=args.method, seed=args.seed,
                             iterations=args.iterations, envs=args.envs, action_scale=.3,
                             protocol_sha256=digest(args.source/'protocol.json'),
                             world_sha256=digest(args.world) if args.world else None,
                             teacher_sha256=digest(args.teacher) if args.teacher else None,
                             student_sha256=digest(args.student) if args.student else None,
                             device=torch.cuda.get_device_name(), steps=50, hold=5, tolerance_degrees=5.,
                             drop_distance_m=.1, split=args.split, hindsight=str(args.hindsight_replay) if args.hindsight_replay else None)
        (args.out/'manifest.json').write_text(json.dumps(self.manifest,indent=2))

    @torch.no_grad()
    def episode(self, ids, goals, policy, beta=0., generator=None):
        env = self.env
        env.restore(self.bank, ids)
        initial = env.score_state()['state'].to(self.device)
        goal = torch.as_tensor(goals,device=self.device)
        target = goal_quaternion(initial[:,3:7], goal/30.)
        previous = torch.zeros(env.n,4,device=self.device)
        dropped = torch.zeros(env.n,device=self.device,dtype=torch.bool)
        error = quaternion_error(initial[:,3:7],target)
        records = {}
        hidden = None
        if policy == 'cem':
            ref_error = self.planner.set_goal(env.observe().to(self.device), goal)
        for t in range(10):
            left = 1. - t/10.
            record = {}
            if policy in ('ppo','teacher','bc','dagger'):
                actor_obs, critic_obs = self.teacher.inputs(env, initial, target, goal, previous, left)
                dist = self.teacher.distribution(actor_obs)
                teacher_action = dist.mean.tanh()
            if policy in ('student','bc','dagger'):
                features = self.student.observe(env.observe().to(self.device),previous,goal,left)
                mean, hidden = self.student(features[:,None], hidden)
                action = mean[:,0]
                if policy in ('bc','dagger'):
                    record = dict(features=features, labels=teacher_action)
                    use_teacher = torch.rand(env.n,1,device=self.device) < beta
                    action = torch.where(use_teacher,teacher_action,action)
            elif policy == 'ppo':
                raw = dist.sample()
                action = raw.tanh()
                record = dict(actor_obs=actor_obs, critic_obs=critic_obs, raw=raw,
                              logp=dist.log_prob(raw).sum(-1), value=self.teacher.critic(critic_obs)[:,0])
            elif policy == 'teacher':
                action = teacher_action
            elif policy == 'cem':
                action = self.planner.command(env.observe().to(self.device),previous,generator)
            else:
                action = torch.zeros_like(previous)
            was_dropped = dropped.clone()
            for _ in range(5):
                env.step(action)
                state = env.score_state()['state'].to(self.device)
                dropped |= (state[:,:3]-initial[:,:3]).norm(dim=-1) >= .1
            new_error = quaternion_error(state[:,3:7],target)
            success = (new_error <= 5.) & ~dropped
            if policy == 'ppo':
                reward = (error-new_error).clamp(-45,45)/15 - 2.*(dropped & ~was_dropped).float()
                reward += .25*success.float() - .1*dropped.float() - .01*(action-previous).square().mean(-1)
                if t == 9:
                    reward += 5.*success.float()
                record['reward'] = reward
            for key, value in record.items():
                records.setdefault(key,[]).append(value)
            previous, error = action, new_error
        metric = dict(success=success.cpu().numpy(), error=error.cpu().numpy(), drop=dropped.cpu().numpy())
        if policy == 'cem':
            metric['goal_reference_error_deg'] = ref_error.cpu().numpy()
        return {key:torch.stack(x,1) for key,x in records.items()}, metric

    def evaluate(self, policy, split, tag):
        seed = 7123 if split=='validation' else 8383
        ids, goals, labels = goal_panel(self.groups[split],seed)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        values = {}
        for start in range(0,len(ids),self.env.n):
            valid = min(len(ids)-start,self.env.n)
            ix = np.arange(start,start+self.env.n).clip(max=len(ids)-1)
            _, result = self.episode(ids[ix], goals[ix], policy, generator=gen)
            for k,v in result.items():
                values.setdefault(k,[]).extend(v[:valid])
        values = {k:np.asarray(v) for k,v in values.items()}
        groups = np.array([label[0] for label in labels])
        rates = {}
        for group in np.unique(groups):
            mask = groups==group
            rates[group] = dict(n=int(mask.sum()), successes=int(values['success'][mask].sum()),
                                rate=float(values['success'][mask].mean()), error=float(values['error'][mask].mean()),
                                drop=float(values['drop'][mask].mean()))
        summary = dict(tag=tag, policy=policy, split=split, episodes=len(ids), grasps=len(set(ids)),
                       success=float(values['success'].mean()), macro_success=float(np.mean([v['rate'] for v in rates.values()])),
                       worst_group=min(v['rate'] for v in rates.values()), error=float(values['error'].mean()),
                       drop=float(values['drop'].mean()), groups=rates)
        np.savez_compressed(self.args.out/(tag+'.npz'), grasp=ids,goal_deg=goals,group=groups,**values)
        append(self.args.out/'evaluations.jsonl',summary)
        print(json.dumps({k:v for k,v in summary.items() if k!='groups'}), flush=True)
        return summary

    def update_ppo(self, replay, opt):
        value, reward = replay['value'], replay['reward']
        adv = torch.zeros_like(value)
        carry = torch.zeros_like(value[:,0])
        for t in reversed(range(value.shape[1])):
            following = value[:,t+1] if t+1 < value.shape[1] else 0.
            carry = reward[:,t] + .99*following - value[:,t] + .99*.95*carry
            adv[:,t] = carry
        returns = (adv+value).flatten()
        adv = ((adv-adv.mean()) / adv.std().clamp_min(1e-6)).flatten()
        flat = {k:v.flatten(0,1) for k,v in replay.items()}
        for _ in range(4):
            for ix in torch.randperm(len(adv),device=self.device).split(256):
                dist = self.teacher.distribution(flat['actor_obs'][ix])
                logp = dist.log_prob(flat['raw'][ix]).sum(-1)
                ratio = (logp-flat['logp'][ix]).clamp(-10,10).exp()
                objective = torch.minimum(ratio*adv[ix], ratio.clamp(.8,1.2)*adv[ix]).mean()
                critic = self.teacher.critic(flat['critic_obs'][ix])[:,0]
                loss = -objective + .5*F.mse_loss(critic, returns[ix]) - .003*dist.entropy().sum(-1).mean()
                if self.hindsight is not None:
                    loss = loss + .25*self.imitation_loss()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.teacher.parameters(), 1.,error_if_nonfinite=True)
                opt.step()
        return loss.detach().item()

    def imitation_loss(self):
        x,y = self.hindsight
        ix = torch.randint(len(x),(128,),device=self.device)
        return F.smooth_l1_loss(self.teacher.actor(x[ix]).tanh(),y[ix])

    def train(self):
        a = self.args
        is_ppo = a.mode == 'teacher'
        module = self.teacher if is_ppo else self.student
        opt = torch.optim.Adam([p for p in module.parameters() if p.requires_grad],lr=3e-4)
        if a.hindsight_replay:
            from jepa_tactile.reorientation.lewm_hindsight import load_hindsight
            x,y,stats = load_hindsight(a.hindsight_replay,a.source,self.device)
            self.hindsight = x,y
            warm = torch.optim.Adam(self.teacher.actor.parameters(),lr=3e-4)
            for _ in range(stats['warm_updates']):
                warm.zero_grad()
                self.imitation_loss().backward()
                torch.nn.utils.clip_grad_norm_(self.teacher.actor.parameters(),1.,error_if_nonfinite=True)
                warm.step()
            (a.out/'hindsight.json').write_text(json.dumps(stats,indent=2))
        memory = deque(maxlen=32)
        best = (-1., -float('inf'))
        for i in range(1,a.iterations+1):
            goals = sample_goals(self.rng,self.env.n,min(1.,(i-1)/max(1,a.iterations*.35)))
            ids = self.rng.choice(self.groups['train'],self.env.n)
            beta = 1. if a.method=='bc' else max(.05,1.-(i-1)/max(1.,.6*a.iterations))
            replay, metrics = self.episode(ids,goals,'ppo' if is_ppo else a.method,beta)
            if is_ppo:
                loss = self.update_ppo(replay,opt)
            else:
                memory.append((replay['features'],replay['labels']))
                for _ in range(12):
                    # Sample whole episodes to reconstruct the student's recurrent state.
                    block = memory[self.rng.integers(len(memory))]
                    ix = torch.randint(self.env.n,(32,),device=self.device)
                    out,_ = self.student(block[0][ix])
                    objective = F.smooth_l1_loss(out,block[1][ix])
                    opt.zero_grad()
                    objective.backward()
                    torch.nn.utils.clip_grad_norm_(module.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                loss = objective.detach().item()
            stats = dict(iteration=i,loss=loss,rollout_success=float(metrics['success'].mean()),
                         error=float(metrics['error'].mean()),drop=float(metrics['drop'].mean()))
            if not is_ppo:
                stats['teacher_fraction_requested'] = beta
            append(a.out/'training.jsonl',stats)
            if i==1 or i%50==0 or i==a.iterations:
                report = self.evaluate('teacher' if is_ppo else 'student','validation',f'val-{i}')
                key = (report['macro_success'],-report['error'])
                checkpoint = dict(iteration=i,variant=self.teacher.variant,method=a.method,
                                  world_sha256=self.manifest['world_sha256'],selection=report,
                                  **{a.mode:module.state_dict()})
                save(checkpoint,a.out/'latest.pt')
                if key>best:
                    best = key
                    save(checkpoint,a.out/'best.pt')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['teacher','student','cem','zero','eval-student','eval-teacher'])
    p.add_argument('--source',type=Path,default=Path('runs/gym-equivalent-v1'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--hindsight-replay',type=Path)
    p.add_argument('--world',type=Path)
    p.add_argument('--teacher',type=Path)
    p.add_argument('--student',type=Path)
    p.add_argument('--variant',choices=['pose','pose-joints'],default='pose')
    p.add_argument('--method',choices=['bc','dagger'],default='bc')
    p.add_argument('--envs',type=int,default=64)
    p.add_argument('--iterations',type=int,default=500)
    p.add_argument('--seed',type=int,default=1301)
    p.add_argument('--split',choices=['validation','test'],default='validation')
    a = p.parse_args()
    if a.hindsight_replay and (a.mode!='teacher' or a.variant!='pose'):
        p.error('Hindsight labels correspond to the pose-only teacher actor')
    if a.mode in ('student','eval-student','cem') and not a.world:
        p.error('This mode needs a frozen LeWM checkpoint')
    if (a.mode in ('student','eval-teacher') and not a.teacher) or (a.mode=='eval-student' and not a.student):
        p.error('Required policy checkpoint missing')
    if a.mode in ('teacher','student') and a.split!='validation':
        p.error('Training uses validation for checkpoint selection')
    a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    exp = Experiment(a)
    try:
        if a.mode in ('teacher','student'):
            exp.train()
        else:
            exp.evaluate(a.mode.replace('eval-',''),a.split,a.split)
    finally:
        exp.env.close()


if __name__=='__main__':
    main()
