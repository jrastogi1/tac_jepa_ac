"""Pretrain a visual LeWM, then optimize its goal-image policy in native TacSL Gym."""
import argparse
import json
from pathlib import Path

from isaacgym import gymapi
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from jepa_tactile.reorientation.lewm_control import goal_panel, sample_goals
from jepa_tactile.reorientation.lewm_vision import GoalImageActor, VisualLeWM
from jepa_tactile.reorientation.lewm_vision_task import VisionTask
from jepa_tactile.reorientation.tactile_ppo import goal_quaternion, quaternion_error, relative_rotvec
from train_tactile_lewm import digest, save


def sample_windows(data, env, step):
    """Four observations and three commands ending at the next decision boundary."""
    steps = step[:,None]+torch.arange(-2,2,device=step.device)
    obs = data['rgb'][env[:,None],steps.clamp_min(0)]
    force = data['tactile'][env[:,None],steps.clamp_min(0)] if 'tactile' in data else None
    index = steps[:,:-1]
    actions = data['actions'][env[:,None],index.clamp_min(0)]
    return obs,force,actions*(index>=0).unsqueeze(-1)


def load_replay(path, task, tactile):
    manifest = json.loads((path/'manifest.json').read_text())
    assert manifest['bank_sha256']==task.bank_hash and manifest['actions']==task.actions
    assert manifest['hold']==task.hold and manifest['decisions']==task.decisions
    keys = ['rgb','actions','goal','anchor']
    if tactile:
        keys.append('tactile')
    replay = {}
    for split in ('train','validation'):
        parts = {key:[] for key in keys}
        for entry in manifest['entries']:
            if entry['split'] != split:
                continue
            rows = torch.load(path/entry['path'],map_location='cpu',weights_only=True)
            assert set(rows['grasp_id']).issubset(task.groups[split])
            for key in keys:
                parts[key].append(rows[key])
        replay[split] = {k:torch.cat(xs).to(task.device) for k,xs in parts.items()}
    return replay


def update(loss, optimizer, parameters):
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
    optimizer.step()


class Training:
    def __init__(self, task, args):
        self.task, self.args = task,args
        self.rng = np.random.default_rng(args.seed)
        self.device = task.device
        self.tactile = args.mode == 'vision-tactile'
        self.actor = GoalImageActor(VisualLeWM(task.actions,self.tactile),task.actions).to(self.device)
        self.critic = nn.Sequential(nn.Linear(53+task.actions,256),nn.Tanh(),
                                    nn.Linear(256,256),nn.Tanh(),nn.Linear(256,1)).to(self.device)
        replay = load_replay(args.replay,task,self.tactile)
        self.train,self.validation = replay['train'],replay['validation']
        self.anchor = self.train['anchor'].nonzero()
        if not len(self.anchor):
            raise ValueError('No goal-directed labels in training replay')
        self.manifest = dict(mode=args.mode,seed=args.seed,envs=task.env.n,
            iterations=args.iterations,pretrain=args.pretrain,bc=args.bc,decisions=task.decisions,
            hold=task.hold,actions=task.actions,replay_sha256=digest(args.replay/'manifest.json'),
            bank_sha256=task.bank_hash,demonstrated_steps=len(self.anchor),
            device=torch.cuda.get_device_name(),torch=str(torch.__version__))
        (args.out/'manifest.json').write_text(json.dumps(self.manifest,indent=2))
        print(json.dumps(self.manifest),flush=True)

    def log(self, stream, record):
        with (self.args.out/(stream+'.jsonl')).open('a') as f:
            f.write(json.dumps(record,allow_nan=False)+'\n')
        print(json.dumps(record),flush=True)

    def encode(self,data,ids,steps):
        image,force,actions = sample_windows(data,ids,steps)
        return self.actor.world.encode(image,force),actions

    def pretrain(self):
        world = self.actor.world
        opt = torch.optim.AdamW(world.parameters(),lr=2e-4,weight_decay=.001)
        valid = torch.Generator(device=self.device).manual_seed(2348)
        ve = torch.randint(len(self.validation['rgb']),(512,),device=self.device,generator=valid)
        vt = torch.randint(2,self.task.decisions,(512,),device=self.device,generator=valid)
        best = float('inf')
        for i in range(1,self.args.pretrain+1):
            ids = torch.randint(len(self.train['rgb']),(128,),device=self.device)
            step = torch.randint(2,self.task.decisions,(128,),device=self.device)
            z,actions = self.encode(self.train,ids,step)
            loss,_,_ = world.losses(z,actions)
            update(loss,opt,world.parameters())
            if i==1 or i%1000==0 or i==self.args.pretrain:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]),torch.no_grad():
                    torch.manual_seed(30003)
                    rows = []
                    for env,steps in zip(ve.split(128),vt.split(128)):
                        z,actions = self.encode(self.validation,env,steps)
                        val,mse,reg = world.losses(z,actions)
                        persistence = F.mse_loss(z[:,:-1],z[:,1:])
                        shuffled = F.mse_loss(world.predict(z[:,:-1],actions.roll(1,0)),z[:,1:])
                        rows.append([x.item() for x in (val,mse,reg,persistence,shuffled)])
                val,mse,reg,persistence,shuffled = np.mean(rows,axis=0).tolist()
                self.log('world',dict(step=i,loss=val,mse=mse,sigreg=reg,
                                      persistence_mse=persistence,shuffled_action_mse=shuffled))
                if val<best:
                    best = val
                    save(dict(model=world.state_dict(),iteration=i,settings=self.manifest),self.args.out/'world-best.pt')
        world.load_state_dict(torch.load(self.args.out/'world-best.pt',map_location=self.device,weights_only=True)['model'])

    def imitation(self):
        draw = self.anchor[torch.randint(len(self.anchor),(64,),device=self.device)]
        ids,steps = draw.T
        z,actions = self.encode(self.train,ids,steps)
        goal = self.actor.world.sight(self.train['goal'][ids])
        time = (1.-steps.float()/self.task.decisions)[:,None]
        dist = self.actor.distribution(z[:,:-1],actions[:,:-1],goal,time)
        return F.smooth_l1_loss(dist.mean.tanh(),actions[:,-1])

    @torch.no_grad()
    def rollout(self, ids, goals, training):
        task = self.task
        initial = task.restore(ids)
        target = goal_quaternion(initial[:,3:7],torch.from_numpy(goals)/30.)
        target_device = target.to(self.device)
        goal = task.rgb.goal(initial.to(self.device),target_device)
        goal_z = self.actor.world.sight(goal)
        image,force = task.frames()
        data = dict(rgb=[image],actions=[],raw=[],old_logp=[],crit=[],value=[],reward=[])
        if self.tactile:
            data['tactile'] = [force]
        z = self.actor.world.encode(image,force)
        history = [z,z,z]
        previous = torch.zeros(len(ids),task.actions,device=self.device)
        actions = [previous,previous]
        dropped = torch.zeros(len(ids),dtype=torch.bool)
        state = initial
        error = quaternion_error(state[:,3:7],target)
        for step in range(task.decisions):
            time = torch.full((len(ids),1),1.-step/task.decisions,device=self.device)
            dist = self.actor.distribution(torch.stack(history,1),torch.stack(actions,1),goal_z,time)
            raw = dist.sample() if training else dist.mean
            command = raw.tanh()
            if training:
                env = task.env
                on_gpu = state.to(self.device)
                critic_input = torch.cat([on_gpu,target_device,
                    relative_rotvec(on_gpu[:,3:7],target_device),
                    env.dofs[:,env.ids,0].to(self.device),env.dofs[:,env.ids,1].to(self.device)*.1,
                    previous,time],-1)
                data['raw'].append(raw)
                data['old_logp'].append(dist.log_prob(raw).sum(-1))
                data['crit'].append(critic_input)
                data['value'].append(self.critic(critic_input)[:,0])
                data['actions'].append(command)
            state, lost = task.step(command,initial[:,:3])
            new_error = quaternion_error(state[:,3:7],target)
            newly = lost & ~dropped
            dropped |= lost
            success = (new_error<=5.)&~dropped
            if training:
                reward = (error-new_error).clamp(-45,45)/15 + .25*success.float()
                reward -= 2*newly.float()+.1*dropped.float()
                if step+1==task.decisions:
                    reward += 5*success.float()
                data['reward'].append(reward.to(self.device)-.01*(command-previous).square().mean(-1))
            error,previous = new_error,command
            image,force = task.frames()
            history = history[1:]+[self.actor.world.encode(image,force)]
            actions = actions[1:]+[command]
            if training:
                data['rgb'].append(image)
                if self.tactile:
                    data['tactile'].append(force)
        result = dict(error=error.numpy(),success=success.numpy(),drop=dropped.numpy())
        tensors = {k:torch.stack(x,1) for k,x in data.items()} if training else {}
        tensors['goal'] = goal
        return tensors,result

    def optimize(self,data,opt,parameters):
        value,reward = data['value'],data['reward']
        advantage = torch.zeros_like(reward)
        carry = torch.zeros_like(reward[:,0])
        for t in reversed(range(self.task.decisions)):
            next_value = value[:,t+1] if t+1<self.task.decisions else 0.
            carry = reward[:,t]+.99*next_value-value[:,t]+.99*.95*carry
            advantage[:,t] = carry
        returns = advantage+value
        advantage = (advantage-advantage.mean())/advantage.std().clamp_min(1e-6)
        for _ in range(3):
            for batch in torch.randperm(reward.numel(),device=self.device).split(192):
                ids,steps = batch//self.task.decisions,batch%self.task.decisions
                z,commands = self.encode(data,ids,steps)
                goal = self.actor.world.sight(data['goal'][ids])
                time = (1.-steps.float()/self.task.decisions)[:,None]
                dist = self.actor.distribution(z[:,:-1],commands[:,:-1],goal,time)
                logp = dist.log_prob(data['raw'][ids,steps]).sum(-1)
                ratio = (logp-data['old_logp'][ids,steps]).clamp(-10,10).exp()
                adv = advantage[ids,steps]
                policy = -torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
                critic = F.mse_loss(self.critic(data['crit'][ids,steps])[:,0],returns[ids,steps])
                dynamics,_,_ = self.actor.world.losses(z,commands)
                anchor = self.imitation()
                loss = policy+.5*critic-.002*dist.entropy().sum(-1).mean()+.1*dynamics+anchor
                update(loss,opt,parameters)
        return float(loss.detach())

    def evaluate(self,split,tag):
        ids,goals,groups = goal_panel(self.task.groups[split],7123 if split=='validation' else 8383)
        # Add identity and signed five-degree goals to the broad SO(3) panel.
        grasps = self.task.groups[split]
        near = np.concatenate([np.zeros((1,3)),5*np.eye(3),-5*np.eye(3)]).astype('float32')
        ids = np.concatenate([ids,np.repeat(grasps,len(near))])
        goals = np.concatenate([goals,np.tile(near,(len(grasps),1))])
        groups += [('near_identity','small',0.)]*(len(grasps)*len(near))
        if self.args.fast_eval:
            ids,goals,groups = ids[:self.task.env.n],goals[:self.task.env.n],groups[:self.task.env.n]
        labels = np.array([g[0] for g in groups])
        rows = []
        for start in range(0,len(ids),self.task.env.n):
            ix = np.arange(start,start+self.task.env.n).clip(max=len(ids)-1)
            _,stat = self.rollout(ids[ix],goals[ix],False)
            rows.append({k:x[:len(ids)-start] for k,x in stat.items()})
        outcome = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
        np.savez_compressed(self.args.out/(tag+'.npz'),grasp_id=ids,goals=goals,group=labels,**outcome)
        by_group = {}
        for name in np.unique(labels):
            mask = labels==name
            by_group[str(name)] = dict(n=int(mask.sum()),successes=int(outcome['success'][mask].sum()),
                                  rate=float(outcome['success'][mask].mean()),error=float(outcome['error'][mask].mean()),
                                  drop=float(outcome['drop'][mask].mean()))
        summary = dict(tag=tag,episodes=len(ids),successes=int(outcome['success'].sum()),
                       success=float(outcome['success'].mean()),error=float(outcome['error'].mean()),
                       drop=float(outcome['drop'].mean()),groups=by_group,
                       macro_success=float(np.mean([r['rate'] for r in by_group.values()])))
        self.log('evaluation',summary)
        return summary

    def run(self):
        self.pretrain()
        opt = torch.optim.AdamW(self.actor.parameters(),lr=2e-4)
        for i in range(1,self.args.bc+1):
            update(self.imitation(),opt,self.actor.parameters())
            if i%500==0:
                self.log('imitation',dict(step=i))
        parameters = list(self.actor.parameters())+list(self.critic.parameters())
        opt = torch.optim.AdamW(parameters,lr=2e-4)
        checkpoint = self.args.out/'best.pt'
        best = (-1.,-float('inf'))
        for i in range(self.args.iterations+1):
            if i:
                ids = self.rng.choice(self.task.groups['train'],self.task.env.n)
                curriculum = max(0.,(i-150)/max(1.,self.args.iterations*.65))
                goals = sample_goals(self.rng,len(ids),curriculum)
                if i<=150:
                    goals[:] = 0.
                    goals[:,1] = self.rng.choice([-15.,15.] if i<=40 else [-30.,-15.,15.,30.],len(ids))
                else:
                    small = self.rng.random(len(ids)) < .08
                    axis = self.rng.normal(size=(int(small.sum()),3))
                    axis /= np.linalg.norm(axis,axis=1,keepdims=True)
                    goals[small] = axis*self.rng.uniform(0.,10.,(len(axis),1))
                data,stat = self.rollout(ids,goals,True)
                loss = self.optimize(data,opt,parameters)
                if i==1 or i%10==0:
                    self.log('ppo',dict(iteration=i,loss=loss,success=float(stat['success'].mean()),
                                        error=float(stat['error'].mean()),drop=float(stat['drop'].mean())))
            if i==0 or i%50==0 or i==self.args.iterations:
                validation = self.evaluate('validation',f'val-{i}')
                point = (validation['macro_success'],-validation['error'])
                state = dict(actor=self.actor.state_dict(),critic=self.critic.state_dict(),iteration=i,
                             optimizer=opt.state_dict(),validation=validation,settings=self.manifest)
                save(state,self.args.out/'latest.pt')
                if point>best:
                    save(state,checkpoint)
                    best = point
        self.actor.load_state_dict(torch.load(checkpoint,map_location=self.device,weights_only=True)['actor'])
        self.evaluate('test','heldout')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('vision','vision-tactile'),required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--replay',type=Path,required=True)
    p.add_argument('--source',type=Path,default=Path('runs/gym-equivalent-v1'))
    p.add_argument('--envs',type=int,default=64)
    p.add_argument('--pretrain',type=int,default=16000)
    p.add_argument('--bc',type=int,default=2000)
    p.add_argument('--iterations',type=int,default=900)
    p.add_argument('--seed',type=int,default=193823)
    p.add_argument('--fast-eval',action='store_true')
    a = p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    task = VisionTask(a.envs,a.source)
    try:
        Training(task,a).run()
    finally:
        task.close()


if __name__=='__main__':
    main()
