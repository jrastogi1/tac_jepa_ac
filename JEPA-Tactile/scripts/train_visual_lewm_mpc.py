"""Train and refine multiview LeWM with closed-loop CEM instead of a policy network."""
import argparse
import json
import time
from pathlib import Path

from isaacgym import gymapi
import numpy as np
import torch
from torch.nn import functional as F

from jepa_tactile.reorientation.lewm_control import sample_goals
from jepa_tactile.reorientation.lewm_vision_mpc import CEM, PlanningLeWM, conjugate, rotation_error
from jepa_tactile.reorientation.lewm_vision_task import VisionTask, vision_goal_panel
from jepa_tactile.reorientation.tactile_ppo import goal_quaternion, quaternion_error, quaternion_multiply
from train_tactile_lewm import digest, save
from train_visual_lewm import update


def merge(entries):
    return {key:torch.cat([row[key] for row in entries]) for key in entries[0]}


class Campaign:
    def __init__(self, args, task):
        self.args, self.task = args,task
        self.device = task.device
        self.tactile = args.mode == 'vision-tactile'
        self.rng = np.random.default_rng(args.seed)
        self.generator = torch.Generator(device=self.device).manual_seed(args.seed+2)
        self.world = PlanningLeWM(task.actions,self.tactile).to(self.device)
        inherited = torch.load(args.init,map_location='cpu',weights_only=True)
        assert inherited['settings']['mode']==args.mode and inherited['settings']['actions']==task.actions
        missing, unexpected = self.world.load_state_dict(inherited['model'],strict=False)
        assert all(k.split('.')[0] in ('orientation','retention','goal_orientation') for k in missing)
        assert len(missing)==12 and not unexpected
        self.train,self.validation,self.library = self.read_replay()
        self.goals,self.goal_val = self.goal_replay()
        self.online = []
        self.experts = []
        self.expert_weights = np.empty(0)
        self.expert_entries = []
        self.expert_labels = []
        self.optimizer = torch.optim.AdamW(self.world.parameters(),lr=2e-4,weight_decay=.001)
        if args.bootstrap_init:
            carried = torch.load(args.bootstrap_init,map_location='cpu',weights_only=True)
            assert carried['settings']['mode']==args.mode and carried['settings']['bank_sha256']==task.bank_hash
            self.world.load_state_dict(carried['model'])
            self.optimizer.load_state_dict(carried['optimizer'])
        self.settings = dict(mode=args.mode,seed=args.seed,horizon=args.horizon,rounds=args.rounds,
            candidates=args.candidates,stages=args.stages,updates_per_stage=args.updates,
            online_batches=args.online_batches,decisions=task.decisions,hold=task.hold,envs=task.env.n,
            replay_sha256=digest(args.replay/'manifest.json'),initialization_sha256=digest(args.init),
            training_episodes=len(self.train['rgb']),validation_episodes=len(self.validation['rgb']),
            bank_sha256=task.bank_hash,device=torch.cuda.get_device_name(),
            goal_image_training=len(self.goals[0]),goal_image_validation=len(self.goal_val[0]),
            solve_overall=args.solve_overall,solve_each_group=args.solve_each_group,
            verified_expert_replay=str(args.expert_replay) if args.expert_replay else None,
            bootstrap_initialization_sha256=digest(args.bootstrap_init) if args.bootstrap_init else None)
        (args.out/'manifest.json').write_text(json.dumps(self.settings,indent=2))
        print(json.dumps(self.settings),flush=True)

    def read_replay(self):
        path, task = self.args.replay,self.task
        manifest = json.loads((path/'manifest.json').read_text())
        assert manifest['mpc_labels'] and manifest['bank_sha256']==task.bank_hash
        assert (manifest['actions'],manifest['decisions'],manifest['hold'])==(task.actions,task.decisions,task.hold)
        keys = ['rgb','actions','state','retained'] + (['tactile'] if self.tactile else [])
        shards = {'train':[], 'validation':[]}
        demos = []
        for entry in manifest['entries']:
            rows = torch.load(path/entry['path'],map_location='cpu',weights_only=True)
            split = entry['split']
            assert set(rows['grasp_id']).issubset(task.groups[split])
            if self.args.expert_replay and entry['search']:
                continue
            shards[split].append({k:rows[k] for k in keys})
            if split=='train' and entry['search']:
                demos.append({k:rows[k] for k in ['state','retained','actions','anchor']})
        train,val = [{k:v.to(self.device) for k,v in merge(shards[split]).items()} for split in ('train','validation')]
        return train,val,self.make_library(demos) if demos else {}

    def make_library(self,demos):
        task = self.task
        labels = merge(demos)
        library = {}
        for h in range(1,self.args.horizon+1):
            start = torch.arange(task.decisions-h+1)
            action = labels['actions'][:,start[:,None]+torch.arange(h)]
            current = labels['state'][:,start,3:7]
            end = labels['state'][:,start+h,3:7]
            keep = labels['retained'][:,start+h] & labels['anchor'][:,start]
            library[h] = action[keep].to(self.device),quaternion_multiply(end[keep],conjugate(current[keep])).to(self.device)
            assert len(library[h][0])>0
        return library

    def refresh_experts(self):
        root = self.args.expert_replay
        path = root/'manifest.json'
        if not path.exists():
            return False,False
        manifest = json.loads(path.read_text())
        task = self.task
        assert manifest['mpc_labels'] and manifest['bank_sha256']==task.bank_hash
        assert (manifest['actions'],manifest['decisions'],manifest['hold'])==(task.actions,task.decisions,task.hold)
        entries = manifest['entries']
        assert self.expert_entries == entries[:len(self.expert_entries)]
        new = entries[len(self.expert_entries):]
        for entry in new:
            assert entry['verified'] and entry['split']=='train'
            data = torch.load(root/entry['path'],map_location='cpu',weights_only=True)
            assert set(data['grasp_id']).issubset(task.groups['train'])
            assert len(data['rgb'])==entry['episodes'] and data['retained'].all()
            goal = goal_quaternion(data['state'][:,0,3:7],data['goals_deg']/30.)
            assert (quaternion_error(data['state'][:,-1,3:7],goal)<=5.).all()
            self.experts.append({k:data[k].to(self.device) for k in self.train})
            self.expert_labels.append({k:data[k] for k in ('state','retained','actions','anchor')})
        self.expert_entries = entries
        if new:
            counts = np.asarray([entry['episodes'] for entry in entries],dtype=float)
            self.expert_weights = counts/counts.sum()
            self.log('experts',dict(ingested=int(counts.sum()),target=manifest['target'],
                                   complete=manifest['complete'],angle_counts=manifest['angle_counts']))
        if manifest['complete']:
            assert sum(entry['episodes'] for entry in entries)==manifest['target']
            self.library = self.make_library(self.expert_labels)
            self.settings['verified_expert_count'] = manifest['target']
            self.settings['verified_expert_sha256'] = digest(path)
            self.settings['verified_expert_angle_counts'] = manifest['angle_counts']
            (self.args.out/'manifest.json').write_text(json.dumps(self.settings,indent=2))
        return bool(new),manifest['complete']

    def training_replay(self):
        if self.online and self.rng.random()<(.25 if self.experts else .45):
            return self.online[self.rng.integers(len(self.online))]
        if self.experts and self.rng.random()<.65:
            return self.experts[self.rng.choice(len(self.experts),p=self.expert_weights)]
        return self.train

    def bootstrap_experts(self):
        # Only published, verified shards participate in collection-time
        # updates. The full comparison starts after loading the final manifest.
        deadline = time.monotonic()+3600.
        block = 0
        print('Waiting for published uninterrupted expert replays',flush=True)
        while True:
            new,complete = self.refresh_experts()
            if complete:
                return
            if new:
                deadline = time.monotonic()+3600.
                block += 1
                for step in range(self.args.expert_bootstrap_updates):
                    loss = self.train_step(self.training_replay(),min(3,self.args.horizon),self.args.batch)
                    if step==0 or step+1==self.args.expert_bootstrap_updates:
                        self.log('expert-training',dict(block=block,step=step+1,loss=loss))
                save(dict(model=self.world.state_dict(),optimizer=self.optimizer.state_dict(),settings=self.settings),
                     self.args.out/'expert-bootstrap.pt')
            elif time.monotonic()>deadline:
                raise RuntimeError('No new verified expert shards published for one hour')
            else:
                time.sleep(20.)

    @torch.no_grad()
    def goal_replay(self):
        # Supervise target-image orientation over the entire rotation group.
        rng = torch.Generator().manual_seed(7741)
        count = 2048 if self.args.fast_eval else 26624
        positions = self.task.bank['object_state'][self.task.groups['train'],:3]
        quaternion = F.normalize(torch.randn(count,4,generator=rng),dim=-1).to(self.device)
        initial = positions[torch.randint(len(positions),(count,),generator=rng)]
        initial = (initial + .004*torch.randn(initial.shape,generator=rng)).to(self.device)
        rgb = torch.cat([self.task.rgb.goal(x,q) for x,q in zip(initial.split(128),quaternion.split(128))])
        val = count//13
        return (rgb[val:],quaternion[val:]),(rgb[:val],quaternion[:val])

    def log(self,name,record):
        with (self.args.out/(name+'.jsonl')).open('a') as f:
            f.write(json.dumps(record,allow_nan=False)+'\n')
        print(json.dumps(record),flush=True)

    def forecast(self,replay,env,step,horizon):
        steps = step[:,None]+torch.arange(-2,horizon+1,device=self.device)
        index = steps.clamp_min(0)
        command = replay['actions'][env[:,None],index[:,:-1]]*(steps[:,:-1]>=0).unsqueeze(-1)
        force = replay['tactile'][env[:,None],index] if self.tactile else None
        z = self.world.encode(replay['rgb'][env[:,None],index],force)
        prediction = self.world.simulate(z[:,:3],command[:,2:],command[:,:2])
        state = replay['state'][env[:,None],index,3:7]
        retained = replay['retained'][env[:,None],index]
        return z,prediction,state,retained

    def train_step(self,replay,horizon,batch):
        env = torch.randint(len(replay['rgb']),(batch,),device=self.device)
        step = torch.randint(self.task.decisions-horizon+1,(batch,),device=self.device)
        z,pred,state,retained = self.forecast(replay,env,step,horizon)
        q,r = self.world.read(torch.cat([z[:,:3],pred],1))
        pose = (rotation_error(q,state)*retained).sum()/retained.sum().clamp_min(1)
        risk = F.binary_cross_entropy_with_logits(r,retained.float())
        ix = torch.randint(len(self.goals[0]),(batch,),device=self.device)
        goal = rotation_error(self.world.target(self.goals[0][ix]),self.goals[1][ix]).mean()
        # Keep the base LeWM objective and train for the longer rollouts used by CEM.
        from jepa_tactile.reorientation.lewm_jai import sigreg
        prediction = F.mse_loss(pred[:,:1],z[:,3:4]) + .5*F.mse_loss(pred,z[:,3:])
        loss = prediction+.09*sigreg(z[:,:4],256)+1.5*pose+.5*risk+2.*goal
        update(loss,self.optimizer,self.world.parameters())
        return float(loss.detach())

    @torch.no_grad()
    def model_validation(self,stage,step,loss):
        valid = torch.Generator(device=self.device).manual_seed(993)
        h = self.args.horizon
        summary = []
        for _ in range(4):
            env = torch.randint(len(self.validation['rgb']),(64,),device=self.device,generator=valid)
            t = torch.randint(self.task.decisions-h+1,(64,),device=self.device,generator=valid)
            _,pred,truth,retained = self.forecast(self.validation,env,t,h)
            q,r = self.world.read(pred)
            error = quaternion_error(q,truth[:,3:])
            features = torch.cat([error,retained[:,3:].float(),r.sigmoid()],1)
            summary.append(features)
        error,retained,risk = torch.cat(summary).split(h,1)
        goal_preds = torch.cat([self.world.target(x) for x in self.goal_val[0].split(128)])
        goal_error = quaternion_error(goal_preds,self.goal_val[1])
        self.log('world',dict(stage=stage,step=step,loss=loss,goal_error_deg=float(goal_error.mean()),
            goal_error_median_deg=float(goal_error.median()),
            forecast_error_deg=((error*retained).sum(0)/retained.sum(0).clamp_min(1)).tolist(),
            retained_brier=float((risk-retained).square().mean())))

    @torch.no_grad()
    def episode(self,ids,goals,seed,collect=False):
        task = self.task
        initial = task.restore(ids)
        goal_q = goal_quaternion(initial[:,3:7],torch.from_numpy(goals)/30.)
        target = self.world.target(task.rgb.goal(initial.to(self.device),goal_q.to(self.device)))
        generator = torch.Generator(device=self.device).manual_seed(seed)
        planner = CEM(self.world,self.library,self.args.candidates,self.args.rounds,self.args.horizon,generator)
        past = torch.zeros(len(ids),2,task.actions,device=self.device)
        image,force = task.frames()
        z = self.world.encode(image,force)
        history = z[:,None].expand(-1,3,-1)
        retained = torch.ones(len(ids),dtype=torch.bool)
        actions,images,touch,states,kept = [],[image],[force],[initial],[retained.clone()]
        last = None
        for t in range(task.decisions):
            horizon = min(planner.horizon,task.decisions-t)
            noise = .07 if collect and t%3==0 else 0.
            action,last = planner.plan(history,past,target,last,horizon,noise)
            state,lost = task.step(action,initial[:,:3])
            retained &= ~lost
            # Stop spending CEM compute for a batch when all objects have been
            # dropped at evaluation. Data collection still produces full windows.
            if not collect and not retained.any():
                break
            image,force = task.frames()
            z = self.world.encode(image,force)
            history = torch.cat([history[:,1:],z[:,None]],1)
            past = torch.cat([past[:,1:],action[:,None]],1)
            if collect:
                actions.append(action)
                images.append(image)
                touch.append(force)
                states.append(state)
                kept.append(retained.clone())
        error = quaternion_error(state[:,3:7],goal_q)
        result = dict(error=error.numpy(),drop=(~retained).numpy(),success=((error<=5)&retained).numpy())
        if not collect:
            return result
        record = dict(rgb=torch.stack(images,1),actions=torch.stack(actions,1),
                      state=torch.stack(states,1).to(self.device),retained=torch.stack(kept,1).to(self.device))
        if self.tactile:
            record['tactile'] = torch.stack(touch,1)
        return record,result

    def evaluate(self,split,tag):
        task = self.task
        seed = 7123 if split=='validation' else 8383
        ids,goals,labels = vision_goal_panel(task.groups[split],seed)
        if self.args.fast_eval:
            ids,goals,labels = ids[:task.env.n],goals[:task.env.n],labels[:task.env.n]
        result = []
        for start in range(0,len(ids),task.env.n):
            ix = np.arange(start,start+task.env.n).clip(max=len(ids)-1)
            summary = self.episode(ids[ix],goals[ix],seed+start)
            result.append({k:v[:len(ids)-start] for k,v in summary.items()})
        arrays = {k:np.concatenate([r[k] for r in result]) for k in result[0]}
        labels = np.array([g[0] for g in labels])
        groups = {}
        for label in np.unique(labels):
            mask = labels==label
            groups[str(label)] = dict(n=int(mask.sum()),successes=int(arrays['success'][mask].sum()),
                rate=float(arrays['success'][mask].mean()),error=float(arrays['error'][mask].mean()),
                drop=float(arrays['drop'][mask].mean()))
        record = dict(tag=tag,split=split,episodes=len(ids),successes=int(arrays['success'].sum()),
            success=float(arrays['success'].mean()),error=float(arrays['error'].mean()),drop=float(arrays['drop'].mean()),
            macro_success=float(np.mean([r['rate'] for r in groups.values()])),
            min_group=min(r['rate'] for r in groups.values()),groups=groups)
        np.savez_compressed(self.args.out/(tag+'.npz'),grasp_id=ids,goals=goals,group=labels,**arrays)
        self.log('evaluation',record)
        return record

    def refine(self,stage):
        fragments = []
        for i in range(self.args.online_batches):
            ids = self.rng.choice(self.task.groups['train'],self.task.env.n)
            goals = sample_goals(self.rng,len(ids), min(1.,(stage+i/2)/3))
            if i==0:
                goals[:] = 0
                goals[:,1] = self.rng.choice([-30.,-15.,15.,30.],len(ids))
            record,stat = self.episode(ids,goals,91063+stage*200+i,collect=True)
            fragments.append(record)
            self.log('on-policy',dict(stage=stage,batch=i,episodes=len(ids),
                success=float(stat['success'].mean()),error=float(stat['error'].mean()),drop=float(stat['drop'].mean())))
        snapshot = merge(fragments)
        save({k:v.cpu() for k,v in snapshot.items()},self.args.out/f'on-policy-{stage}.pt')
        self.online.append(snapshot)
        self.online = self.online[-4:]

    def solved(self,metric):
        return metric['success']>=self.args.solve_overall and metric['min_group']>=self.args.solve_each_group

    def run(self):
        a = self.args
        if a.expert_replay:
            self.bootstrap_experts()
        checkpoint = a.out/'best.pt'
        best = (-1.,-float('inf'))
        for stage in range(1,a.stages+1):
            for step in range(1,a.updates+1):
                replay = self.training_replay()
                h = min(a.horizon,1+(step-1)//max(1,a.updates//5)) if stage==1 else a.horizon
                loss = self.train_step(replay,h,a.batch)
                if step==1 or step%2000==0 or step==a.updates:
                    self.model_validation(stage,step,loss)
                if step%2000==0:
                    save(dict(model=self.world.state_dict(),optimizer=self.optimizer.state_dict(),stage=stage,
                              step=step,settings=self.settings),a.out/'latest.pt')
            val = self.evaluate('validation',f'val-{stage}')
            state = dict(model=self.world.state_dict(),optimizer=self.optimizer.state_dict(),stage=stage,
                         step=a.updates,settings=self.settings,validation=val)
            save(state,a.out/'latest.pt')
            point = (val['macro_success'],-val['error'])
            reached = self.solved(val)
            if point>best or reached:
                best = point
                save(state,checkpoint)
            if reached:
                break
            if stage<a.stages:
                self.refine(stage)
        self.world.load_state_dict(torch.load(checkpoint,map_location=self.device,weights_only=True)['model'])
        result = self.evaluate('test','heldout')
        (a.out/'completion.json').write_text(json.dumps(dict(stages=stage,heldout=result,
            met_success_threshold=self.solved(result)),indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('vision','vision-tactile'),required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--replay',type=Path,required=True)
    p.add_argument('--expert-replay',type=Path)
    p.add_argument('--expert-bootstrap-updates',type=int,default=1000)
    p.add_argument('--init',type=Path,required=True)
    p.add_argument('--bootstrap-init',type=Path)
    p.add_argument('--source',type=Path,default=Path('runs/gym-equivalent-v1'))
    p.add_argument('--envs',type=int,default=16)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--updates',type=int,default=10000)
    p.add_argument('--stages',type=int,default=8)
    p.add_argument('--online-batches',type=int,default=8)
    p.add_argument('--horizon',type=int,default=6)
    p.add_argument('--candidates',type=int,default=80)
    p.add_argument('--rounds',type=int,default=4)
    p.add_argument('--seed',type=int,default=29311)
    p.add_argument('--solve-overall',type=float,default=.90)
    p.add_argument('--solve-each-group',type=float,default=.80)
    p.add_argument('--fast-eval',action='store_true')
    a = p.parse_args()
    if a.candidates<12 or min(a.rounds,a.updates,a.stages,a.online_batches,a.horizon,a.batch,a.envs,a.expert_bootstrap_updates)<1 or a.horizon>VisionTask.decisions:
        p.error('Require positive budgets, at least 12 CEM candidates, and a horizon within the episode')
    a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    task = VisionTask(a.envs,a.source)
    try:
        Campaign(a,task).run()
    finally:
        task.close()


if __name__ == '__main__':
    main()
