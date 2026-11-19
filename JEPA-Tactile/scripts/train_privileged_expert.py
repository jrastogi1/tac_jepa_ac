"""Train or continue multimodal privileged PPO from the JEPA-Tactile directory."""
import argparse
import json
import os
import time
from pathlib import Path

from isaacgym import gymapi  # native loader must precede torch
import numpy as np
import torch
from torch.nn import functional as F

from jepa_tactile.reorientation.lewm_vision_task import VisionTask,vision_goal_panel
from jepa_tactile.reorientation.privileged_expert import Expert,observation
from jepa_tactile.reorientation.tactile_ppo import goal_quaternion,quaternion_error
from train_tactile_lewm import save

BANDS = np.array([0.,15.,30.,60.,90.,120.,150.,180.])


class RotationCurriculum:
    def __init__(self):
        self.rate = np.zeros(len(BANDS)-1)
        self.frontier = 0

    def sample(self,rng,n,expanded=False):
        # Always sample every band. Reserve extra practice for the current
        # difficulty and keep revisiting earlier rotations to avoid forgetting.
        uniform = .50 if expanded else .25
        p = np.full(len(self.rate),uniform/len(self.rate))
        p[:self.frontier+1] += .20/(self.frontier+1)
        p[self.frontier] += 1.-uniform-.20
        band = rng.choice(len(p),n,p=p)
        angles = rng.uniform(BANDS[band],BANDS[band+1])
        boundary = rng.random(n)<.30
        angles[boundary] = BANDS[band[boundary]+1]
        axes = rng.normal(size=(n,3))
        axes /= np.linalg.norm(axes,axis=1,keepdims=True)
        canonical = rng.random(n)<(.35 if expanded else .5)
        count = canonical.sum()
        axes[canonical] = np.eye(3)[rng.integers(3,size=count)]*rng.choice([-1,1],(count,1))
        return (axes*angles[:,None]).astype('float32'),band

    def observe(self,band,success):
        for i in np.unique(band):
            self.rate[i] = .95*self.rate[i]+.05*success[band==i].mean()
        if self.rate[self.frontier]>.65 and self.frontier<len(self.rate)-1:
            self.frontier += 1


def expanded_panel(grasps,seed):
    ids,goals,labels = vision_goal_panel(grasps,seed)
    rng = np.random.default_rng(seed+104729)
    # Sample a fixed set of continuous-angle goals in every band, including
    # near identity, and cross the same goals with every grasp in the split.
    count = 8
    angles = rng.uniform(BANDS[:-1,None],BANDS[1:,None],size=(len(BANDS)-1,count)).ravel()
    axes = rng.normal(size=(len(angles),3))
    axes /= np.linalg.norm(axes,axis=1,keepdims=True)
    extra = (angles[:,None]*axes).astype('float32')
    groups = [('continuous_'+str(int(high)),'oblique',float(angle))
              for high,band_angles in zip(BANDS[1:],angles.reshape(-1,count)) for angle in band_angles]
    return (np.concatenate([ids,np.repeat(grasps,len(extra))]),
            np.concatenate([goals,np.tile(extra,(len(grasps),1))]),
            labels + groups*len(grasps))


def potential(error):
    return -error/18.+2.*torch.exp(-error/15.)+torch.exp(-error/5.)


class Trainer:
    def __init__(self,a,task):
        self.a,self.task = a,task
        self.model = Expert().to(task.device)
        self.opt = torch.optim.Adam(self.model.parameters(),lr=a.lr,eps=1e-5)
        self.rng = np.random.default_rng(a.seed)
        self.curriculum = RotationCurriculum()
        self.start = 0
        self.best = (-1.,-1.,-float('inf'))
        self.streak = 0
        self.origin = 0
        self.settings = dict(seed=a.seed,envs=task.env.n,iterations=a.iterations,lr=a.lr,
            bank_sha256=task.bank_hash,decisions=task.decisions,hold=task.hold,actions=task.actions,
            physics_dt=task.env.cfg['physics_dt'],simulate_calls_per_tick=task.env.sim_calls_per_tick,
            init='random',method='on-policy PPO',smoke=a.smoke,angle_bands=BANDS.tolist(),
            success_degrees=5.,max_displacement_m=.1,validation_goal=.90,min_family_goal=.80,
            device=torch.cuda.get_device_name(),torch=str(torch.__version__))
        self.settings.update(expanded=a.expanded,minibatch=a.minibatch)
        checkpoint = a.out/'latest.pt' if a.resume else a.continue_from
        if checkpoint is not None:
            ck = torch.load(checkpoint,map_location='cpu',weights_only=True)
            keys = ('seed','lr','bank_sha256','hold','actions')
            if a.resume:
                keys += ('envs','iterations','decisions','smoke','expanded','minibatch')
            for key in keys:
                original = ck['settings'].get(key,{'expanded':False,'minibatch':384}.get(key))
                if self.settings[key] != original:
                    raise ValueError(f'Checkpoint setting {key} differs from requested run')
            if ck['iteration'] > a.iterations or (not a.resume and ck['iteration'] == a.iterations):
                raise ValueError('Requested iteration limit does not extend the checkpoint')
            self.model.load_state_dict(ck['model'])
            self.opt.load_state_dict(ck['optimizer'])
            self.start = ck['iteration']
            self.origin = ck.get('origin',0) if a.resume else self.start
            if a.resume:
                self.best,self.streak = tuple(ck['best']),ck['streak']
                for key in ('parent_checkpoint','initial_iteration'):
                    if key in ck['settings']:
                        self.settings[key] = ck['settings'][key]
            else:
                self.settings.update(init='continued',parent_checkpoint=str(checkpoint),initial_iteration=self.start)
            self.curriculum.rate = np.array(ck['curriculum'])
            self.curriculum.frontier = ck['frontier']
            self.rng.bit_generator.state = ck['numpy_rng']
            torch.set_rng_state(ck['torch_rng'])
            torch.cuda.set_rng_state(ck['cuda_rng'])
        if not a.resume:
            (a.out/'manifest.json').write_text(json.dumps(self.settings,indent=2))
        print(json.dumps(self.settings),flush=True)

    def log(self,name,record):
        with (self.a.out/(name+'.jsonl')).open('a') as f:
            f.write(json.dumps(record,allow_nan=False)+'\n')
        print(json.dumps(record),flush=True)

    @torch.no_grad()
    def rollout(self,ids,goals,training):
        task,model = self.task,self.model
        initial = task.restore(ids).to(task.device)
        goal = torch.from_numpy(goals).to(task.device)
        target = goal_quaternion(initial[:,3:7],goal/30.)
        old_error = quaternion_error(initial[:,3:7],target)
        dropped = torch.zeros(len(ids),device=task.device,dtype=torch.bool)
        previous = torch.zeros(len(ids),task.actions,device=task.device)
        buffer = {}
        position = initial[:,:3].cpu()
        for step in range(task.decisions):
            image,touch,features = observation(task,initial,target,previous,step)
            dist = model.distribution(image,touch,features)
            raw = dist.sample() if training else dist.mean
            command = raw.tanh()
            state,lost = task.step(command,position)
            state = state.to(task.device)
            alive = ~dropped
            dropped = dropped | lost.to(task.device)
            error = quaternion_error(state[:,3:7],target)
            success = (error<=5.) & ~dropped
            if training:
                reward = (potential(error)-potential(old_error)).clamp(-6.,6.)
                reward += .3*success.float() + .08*torch.exp(-error/20.)
                reward -= .005*(command-previous).square().mean(-1)
                reward -= 6.*(alive & dropped).float()
                if step+1==task.decisions:
                    reward += 8.*success.float()+2.*torch.exp(-error/12.)*(~dropped)
                row = dict(rgb=image,touch=touch,state=features,raw=raw,
                           logp=dist.log_prob(raw).sum(-1),value=model.critic(features)[:,0],
                           reward=reward*alive,alive=alive,continuing=~dropped)
                for k,v in row.items():
                    buffer.setdefault(k,[]).append(v)
            previous,old_error = command,error
        metrics = dict(success=success.cpu().numpy(),error=error.cpu().numpy(),drop=dropped.cpu().numpy())
        return {k:torch.stack(v,1) for k,v in buffer.items()},metrics

    def optimize(self,b):
        value = b['value']
        carry = torch.zeros_like(value[:,0])
        adv = torch.zeros_like(value)
        for t in reversed(range(self.task.decisions)):
            next_value = value[:,t+1] if t+1<self.task.decisions else 0.
            cont = b['continuing'][:,t]
            delta = b['reward'][:,t]+.99*cont*next_value-value[:,t]
            carry = b['alive'][:,t]*(delta+.99*.95*cont*carry)
            adv[:,t] = carry
        keep = b['alive']
        returns = (adv+value)[keep]
        adv = adv[keep]
        adv = (adv-adv.mean())/adv.std(unbiased=False).clamp_min(1e-5)
        flat = {k:b[k][keep] for k in ('rgb','touch','state','raw','value','logp')}
        for epoch in range(4):
            divergences = []
            for ix in torch.randperm(len(adv),device=self.task.device).split(self.a.minibatch):
                dist = self.model.distribution(flat['rgb'][ix],flat['touch'][ix],flat['state'][ix])
                logratio = dist.log_prob(flat['raw'][ix]).sum(-1)-flat['logp'][ix]
                ratio = logratio.clamp(-12.,12.).exp()
                policy = -torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix]).mean()
                critic = F.smooth_l1_loss(self.model.critic(flat['state'][ix])[:,0],returns[ix])
                loss = policy+.5*critic-.002*dist.entropy().sum(-1).mean()
                self.opt.zero_grad()
                loss.backward()
                if self.a.smoke and epoch==0:
                    for branch in (self.model.visual,self.model.tactile,self.model.state):
                        if not any(p.grad is not None and p.grad.abs().max().item()>0 for p in branch.parameters()):
                            raise RuntimeError('A policy observation branch received zero gradient')
                torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.,error_if_nonfinite=True)
                self.opt.step()
                divergences.append(float(((ratio-1)-logratio).detach().mean()))
            if np.mean(divergences)>.035:
                break
        return dict(loss=float(loss.detach()),kl=float(np.mean(divergences)),epochs=epoch+1)

    def evaluate(self,split,tag,expanded=None):
        expanded = self.a.expanded if expanded is None else expanded
        panel = expanded_panel if expanded else vision_goal_panel
        ids,goals,labels = panel(self.task.groups[split],7123 if split=='validation' else 8383)
        labels = np.array([g[0] for g in labels])
        if self.a.smoke:
            pick = np.linspace(0,len(ids)-1,num=self.task.env.n,dtype=int)
            ids,goals,labels = ids[pick],goals[pick],labels[pick]
        parts = []
        for start in range(0,len(ids),self.task.env.n):
            batch = np.arange(start,start+self.task.env.n).clip(max=len(ids)-1)
            _,stat = self.rollout(ids[batch],goals[batch],False)
            parts.append({k:x[:len(ids)-start] for k,x in stat.items()})
        rows = {k:np.concatenate([part[k] for part in parts]) for k in parts[0]}
        np.savez_compressed(self.a.out/(tag+'.npz'),grasp=ids,goals=goals,group=labels,**rows)
        groups = {}
        for name in np.unique(labels):
            mask = labels==name
            groups[str(name)] = dict(n=int(mask.sum()),success=float(rows['success'][mask].mean()),
                                    error=float(rows['error'][mask].mean()),drop=float(rows['drop'][mask].mean()))
        rates = [v['success'] for v in groups.values()]
        record = dict(tag=tag,split=split,decisions=self.task.decisions,episodes=len(ids),successes=int(rows['success'].sum()),
                      success=float(rows['success'].mean()),macro=float(np.mean(rates)),worst_family=min(rates),
                      error=float(rows['error'].mean()),drop=float(rows['drop'].mean()),groups=groups)
        self.log('evaluation',record)
        return record

    def checkpoint(self,i):
        return dict(model=self.model.state_dict(),optimizer=self.opt.state_dict(),iteration=i,
                    settings=self.settings,best=list(self.best),streak=self.streak,origin=self.origin,
                    curriculum=self.curriculum.rate.tolist(),frontier=self.curriculum.frontier,
                    numpy_rng=self.rng.bit_generator.state,torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state())

    def qualifies(self,r):
        return r['success']>=self.settings['validation_goal'] and r['worst_family']>=self.settings['min_family_goal']

    def validate(self,i):
        val = self.evaluate('validation',f'val-{i}')
        self.streak = self.streak+1 if self.qualifies(val) else 0
        key = val['worst_family'],val['macro'],-val['error']
        if key>self.best or self.streak>=2:
            self.best = key
            save(self.checkpoint(i),self.a.out/'best.pt')

    def evaluate_legacy(self,split,tag):
        decisions = self.task.decisions
        try:
            self.task.decisions = VisionTask.decisions
            return self.evaluate(split,tag,expanded=False)
        finally:
            self.task.decisions = decisions

    def run(self):
        a = self.a
        end = min(a.iterations,self.start+a.segment)
        last = self.start
        validated = None
        if a.expanded and not a.resume:
            self.evaluate_legacy('validation',f'legacy-val-{self.start}')
            self.validate(self.start)
            validated = self.start
        started = time.monotonic()
        budget_hit = False
        for i in range(self.start+1,end+1):
            if a.deadline is not None and time.time() >= a.deadline-a.finalization_seconds:
                budget_hit = True
                break
            ids = self.rng.choice(self.task.groups['train'],self.task.env.n)
            goals,band = self.curriculum.sample(self.rng,len(ids),a.expanded)
            data,stat = self.rollout(ids,goals,True)
            losses = self.optimize(data)
            self.curriculum.observe(band,stat['success'])
            last = i
            if i==1 or i%10==0 or i==a.iterations:
                log = dict(iteration=i,success=float(stat['success'].mean()),error=float(stat['error'].mean()),
                           drop=float(stat['drop'].mean()),frontier_deg=float(BANDS[self.curriculum.frontier+1]),**losses)
                if a.expanded:
                    log.update(
                        continuation_episodes=(i-self.origin)*self.task.env.n,
                        seconds_per_iteration=(time.monotonic()-started)/(i-self.start),
                        bands=[dict(n=int((band==b).sum()),
                                    successes=int(stat['success'][band==b].sum()),
                                    mean_error=float(stat['error'][band==b].mean()) if (band==b).any() else None)
                               for b in range(len(BANDS)-1)])
                self.log('training',log)
            if i==1 or i%a.validation_interval==0 or i==a.iterations:
                self.validate(i)
                validated = i
                save(self.checkpoint(i),a.out/'latest.pt')
                if self.streak>=2:
                    break
            elif i%25==0 or i==end:
                save(self.checkpoint(i),a.out/'latest.pt')
        if end<a.iterations and self.streak<2 and not budget_hit:
            print(f'Checkpoint saved for continuation at iteration {last}',flush=True)
            return
        if validated != last and (a.expanded or budget_hit):
            self.validate(last)
        save(self.checkpoint(last),a.out/'latest.pt')
        selected = torch.load(a.out/'best.pt',map_location='cpu',weights_only=True)
        self.model.load_state_dict(selected['model'])
        self.model.eval()
        split = 'validation' if a.smoke else 'test'
        result = self.evaluate(split,'smoke-reload' if a.smoke else 'heldout')
        completion = dict(qualified_expert=not a.smoke and self.qualifies(result),evaluation=result,
                          last_iteration=last,selected_iteration=selected['iteration'],
                          stop_reason='wall_clock_budget' if budget_hit else 'validation_goal' if self.streak>=2 else 'iteration_limit')
        if a.expanded:
            completion['legacy_evaluation'] = self.evaluate_legacy(split,'legacy-heldout')
            completion['continuation_episodes'] = (last-self.origin)*self.task.env.n
        (a.out/'completion.json').write_text(json.dumps(completion,indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',type=Path,default=Path('runs/gym-equivalent-v1'))
    p.add_argument('--envs',type=int,default=128)
    p.add_argument('--iterations',type=int,default=6000)
    p.add_argument('--segment',type=int,default=2000)
    p.add_argument('--lr',type=float,default=.00025)
    p.add_argument('--seed',type=int,default=17321)
    p.add_argument('--smoke',action='store_true')
    checkpoint = p.add_mutually_exclusive_group()
    checkpoint.add_argument('--resume',action='store_true')
    checkpoint.add_argument('--continue-from',type=Path)
    p.add_argument('--expanded',action='store_true',help='Use broader training and evaluation goal distributions.')
    p.add_argument('--decisions',type=int,default=VisionTask.decisions)
    p.add_argument('--minibatch',type=int,default=384)
    p.add_argument('--validation-interval',type=int,default=100)
    p.add_argument('--budget-minutes',type=float)
    p.add_argument('--finalization-seconds',type=float,default=240.)
    a = p.parse_args()
    if min(a.decisions,a.envs,a.iterations,a.segment,a.minibatch,a.validation_interval)<1:
        p.error('Rollout, batch, and iteration counts must be positive')
    if a.finalization_seconds<0 or (a.budget_minutes is not None and a.budget_minutes*60<=a.finalization_seconds):
        p.error('The wall-clock budget must exceed the nonnegative finalization reserve')
    a.deadline = None
    if a.budget_minutes is not None:
        a.deadline = float(os.environ.get('JEPA_PPO_START_EPOCH',time.time()))+a.budget_minutes*60
    if os.environ.get('SLURM_JOB_END_TIME','').isdigit():
        allocation_end = float(os.environ['SLURM_JOB_END_TIME'])
        a.deadline = min(a.deadline,allocation_end) if a.deadline is not None else allocation_end
    if a.resume and (a.out/'completion.json').exists():
        print('Expert evaluation already complete',flush=True)
        return
    a.out.mkdir(parents=True,exist_ok=a.resume)
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    task = VisionTask(a.envs,a.source,batch_substeps=True)
    task.decisions = a.decisions
    try:
        Trainer(a,task).run()
    finally:
        task.close()


if __name__=='__main__':
    main()
