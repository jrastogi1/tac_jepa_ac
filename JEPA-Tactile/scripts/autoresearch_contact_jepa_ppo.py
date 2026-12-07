"""Matched frozen representations with online policy training (contact-JEPA stage 2).

Actor: force history, previous commanded action, explicit relative goal only.
Simulator state: reward, training critic, resets and validation scorer only.
"""
import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--encoder',type=Path,default=ROOT/'runs/autoresearch-v1/replication/seed-1/terminal-residual/pretraining.pt')
p.add_argument('--seed',type=int,default=1)
p.add_argument('--num-envs',type=int,default=128)
p.add_argument('--iterations',type=int,default=200)
p.add_argument('--jepa-weight',type=float,default=.1)
p.add_argument('--jepa-mode',choices=['encoder','memory'],default='memory')
p.add_argument('--action-scale',type=float,default=.3)
p.add_argument('--resume',type=Path)
p.add_argument('--initialize-from',type=Path,help='Fork all model weights with fresh optimizer/RNG/history; permits a new replay dataset or auxiliary weight')
p.add_argument('--decision-interval',type=int,choices=[1,5],default=1)
p.add_argument('--bc-data',type=Path)
p.add_argument('--bc-updates',type=int,default=0)
p.add_argument('--warm-log-std',type=float,default=-.9)
p.add_argument('--bc-anchor',type=float,default=0.)
p.add_argument('--bc-goals',choices=['all','collection'],default='all')
p.add_argument('--bc-retained-only',action='store_true',help='Sample imitation targets only from prefixes with a retained candidate; preserve all raw negative data')
p.add_argument('--pretrained-actor',type=Path,required=True)
a=p.parse_args()
if a.resume or a.initialize_from or a.jepa_weight or a.bc_updates:
    raise ValueError('Stage 2 uses a fixed pretrained actor, frozen encoder, zero auxiliary weight, and no additional BC warm-start')
if a.resume and a.initialize_from:
    raise ValueError('Exact continuation and a model-weight fork are mutually exclusive')
if (a.bc_anchor or a.bc_updates) and a.bc_data is None:
    raise ValueError('Imitation supervision requires an explicit training-only dataset')
a.output.mkdir(parents=True,exist_ok=False)
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},experience=str(ROOT/'configs/physics-headless.kit'))
try:
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F
    from jepa_tactile.reorientation.env import ReorientationEnv
    from jepa_tactile.reorientation.models import load
    from jepa_tactile.reorientation.temporal import regularization,update_ema
    from jepa_tactile.reorientation.tactile_ppo import TactileActor,PrivilegedCritic,relative_rotvec,goal_quaternion,quaternion_error
    from jepa_tactile.reorientation.predictive_memory import PredictiveMemoryActor,MemoryPredictor,sample_predictions
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    rng=np.random.default_rng(9300+a.seed)
    config=json.loads((ROOT/'configs/reorientation-v1.json').read_text())
    config['action_scale']=a.action_scale
    protocol=json.loads((ROOT/'runs/reorientation-progress-v1/protocol.json').read_text())
    bank=torch.load(ROOT/'runs/reorientation-bootstrap-v2/stable-grasps.pt',map_location='cuda:0',weights_only=False)
    source,_=load(a.encoder,'cuda:0')
    actor=PredictiveMemoryActor(source).cuda()
    pretrained=torch.load(a.pretrained_actor,map_location='cuda:0',weights_only=False)
    actor.load_state_dict(pretrained['actor'])
    assert pretrained['settings']['frozen_encoder']
    for key,value in source.encoder.state_dict().items():
        assert torch.equal(value,actor.encoder.state_dict()[key])
    actor.encoder.requires_grad_(False)
    frozen_initial={key:value.clone() for key,value in actor.encoder.state_dict().items()}
    origin=dict(checkpoint=str(a.pretrained_actor),sha256=hashlib.sha256(a.pretrained_actor.read_bytes()).hexdigest(),
        arm=pretrained['settings']['arm'],pretraining_settings=pretrained['settings'])
    critic=PrivilegedCritic().cuda()
    teacher=copy.deepcopy(actor.encoder).eval().requires_grad_(False)
    # Construct both in the same order so initialization and rollout RNG match
    # across the two auxiliary formulations before learning diverges.
    encoder_predictor=nn.Sequential(nn.Linear(36,128),nn.GELU(),nn.Linear(128,32)).cuda()
    memory_predictor=MemoryPredictor().cuda()
    predictor=memory_predictor if a.jepa_mode=='memory' else encoder_predictor
    del encoder_predictor,memory_predictor
    parameters=[v for v in actor.parameters() if v.requires_grad]+list(critic.parameters())+list(predictor.parameters())
    optimizer=torch.optim.Adam(parameters,lr=3e-4,eps=1e-5)
    env=ReorientationEnv(a.num_envs,config=config)
    completed=0
    best=-1
    history=[]
    lineage=None
    if a.initialize_from:
        saved=torch.load(a.initialize_from,map_location='cuda:0',weights_only=False)
        assert saved['settings'].get('actor_type')=='goal-free-memory'
        assert saved['settings'].get('jepa_mode')==a.jepa_mode
        assert saved['settings']['action_scale']==a.action_scale
        assert saved['settings'].get('decision_interval',1)==a.decision_interval
        assert saved['settings']['encoder_sha256']==hashlib.sha256(a.encoder.read_bytes()).hexdigest()
        exact={}
        for key,module in [('actor',actor),('critic',critic),('teacher',teacher),('predictor',predictor)]:
            module.load_state_dict(saved[key])
            exact[key]=all(torch.equal(v,saved[key][k]) for k,v in module.state_dict().items())
        assert all(exact.values())
        lineage=dict(source=str(a.initialize_from),source_sha256=hashlib.sha256(a.initialize_from.read_bytes()).hexdigest(),
            source_iterations=saved['iterations'],
            source_online_transitions=saved['iterations']*saved['settings'].get('num_envs',128)*50,
            exact_module_matches=exact,optimizer='fresh Adam',rng='fresh declared seed')
        (a.output/'initialization-audit.json').write_text(json.dumps(lineage,indent=2)+'\n')
    if a.resume:
        saved=torch.load(a.resume,map_location='cuda:0',weights_only=False)
        assert saved['settings'].get('actor_type')=='goal-free-memory'
        assert saved['settings'].get('jepa_mode')==a.jepa_mode
        assert saved['settings']['seed']==a.seed
        assert saved['settings']['action_scale']==a.action_scale
        assert saved['settings']['jepa_weight']==a.jepa_weight
        assert saved['settings'].get('decision_interval',1)==a.decision_interval
        assert saved['settings'].get('bc_anchor',0.)==a.bc_anchor
        assert saved['settings'].get('bc_goals','all')==a.bc_goals
        assert saved['settings'].get('bc_retained_only',False)==a.bc_retained_only
        assert saved['settings']['encoder_sha256']==hashlib.sha256(a.encoder.read_bytes()).hexdigest()
        if a.bc_data and saved['settings'].get('bc_data_sha256'):
            assert saved['settings']['bc_data_sha256']==hashlib.sha256(a.bc_data.read_bytes()).hexdigest()
        exact={}
        for key,module in [('actor',actor),('critic',critic),('teacher',teacher),('predictor',predictor)]:
            module.load_state_dict(saved[key])
            exact[key]=all(torch.equal(v,saved[key][k]) for k,v in module.state_dict().items())
        assert all(exact.values())
        optimizer.load_state_dict(saved['optimizer'])
        rng.bit_generator.state=saved['numpy_rng']
        torch.set_rng_state(saved['torch_rng'].cpu())
        torch.cuda.set_rng_state(saved['cuda_rng'].cpu())
        assert rng.bit_generator.state==saved['numpy_rng']
        assert torch.equal(torch.get_rng_state(),saved['torch_rng'].cpu())
        assert torch.equal(torch.cuda.get_rng_state(),saved['cuda_rng'].cpu())
        completed=saved['iterations']
        history=saved['history']
        best=saved['best_validation']
        lineage=saved['settings'].get('initialization')
        previous_validation=next(r['validation'] for r in reversed(history) if 'validation' in r)
        previous_envs=saved['settings'].get('num_envs',sum(r['episodes'] for r in previous_validation['rows']))
        assert previous_envs==a.num_envs
        assert a.iterations>completed
        for record in history:
            if 'validation' in record:
                name=f'validation-{record["iteration"]}.npz'
                original=a.resume.parent/name
                if not original.exists():
                    raise FileNotFoundError(f'Missing resume validation artifact: {original}')
                (a.output/name).symlink_to(os.path.relpath(original.resolve(),a.output.resolve()))
        prior_best=a.resume.with_name('best.pt')
        prior=torch.load(prior_best,map_location='cpu',weights_only=False)
        assert prior['iterations']<=completed and prior['best_validation']==best
        shutil.copy2(prior_best,a.output/'best.pt')
        (a.output/'resume-audit.json').write_text(json.dumps(dict(source=str(a.resume),
            source_sha256=hashlib.sha256(a.resume.read_bytes()).hexdigest(),completed_iterations=completed,
            exact_module_matches=exact,optimizer_max_step=max(float(v['step']) for v in optimizer.state.values()),
            numpy_rng_restored=True,torch_rng_restored=True,cuda_rng_restored=True,
            physical_replay='New episodes reset normally; PhysX caches are not bitwise restored'),indent=2)+'\n')
    started=time.monotonic()
    (a.output/'source.py').write_text(Path(__file__).read_text())
    (a.output/'actor-source.py').write_text((ROOT/'jepa_tactile/reorientation/tactile_ppo.py').read_text())
    (a.output/'memory-source.py').write_text((ROOT/'jepa_tactile/reorientation/predictive_memory.py').read_text())

    def privileged(state,initial,goal,previous):
        rotation=relative_rotvec(initial[:,3:7],state[:,3:7])/(torch.pi/6.)
        return torch.cat((rotation,goal,state[:,7:13],(state[:,:3]-initial[:,:3])*10,
            env.hand.data.joint_pos[:,env.ids],env.hand.data.joint_vel[:,env.ids]*.1,previous),-1)

    @torch.no_grad()
    def evaluate(iteration):
        valid=protocol['grasp_groups']['validation']
        ids=np.resize(np.repeat(valid,4),a.num_envs)
        angles=np.resize(np.tile([15.,-15.,30.,-30.],len(valid)),a.num_envs)
        env.restore(bank,ids)
        initial=env.score_state()['state'].clone()
        goal=torch.zeros(a.num_envs,3,device='cuda:0')
        goal[:,1]=torch.as_tensor(angles/30,device='cuda:0',dtype=torch.float32)
        target=goal_quaternion(initial[:,3:7],goal)
        previous=torch.zeros(a.num_envs,4,device='cuda:0')
        hidden=None
        dropped=torch.zeros(a.num_envs,dtype=torch.bool,device='cuda:0')
        states=[]
        actions=[]
        forces=[env.observe().cpu().numpy()]
        for step in range(50):
            mean,hidden=actor(env.observe()[:,None],previous[:,None],goal[:,None],hidden)
            if step%a.decision_interval==0:
                previous=mean[:,0]
            observed=env.step(previous)
            state=env.score_state()['state'].clone()
            dropped|=(state[:,:3]-initial[:,:3]).norm(dim=-1)>=.1
            states.append(state.cpu().numpy())
            actions.append(previous.cpu().numpy())
            forces.append(observed.cpu().numpy())
        error=quaternion_error(state[:,3:7],target)
        success=(error<=5)&~dropped
        rows=[]
        for angle in (15.,-15.,30.,-30.):
            mask=torch.as_tensor(angles==angle,device='cuda:0')
            rows.append(dict(goal_degrees=angle,success=float(success[mask].float().mean()),
                error=float(error[mask].mean()),drops=float(dropped[mask].float().mean()),episodes=int(mask.sum())))
        np.savez_compressed(a.output/f'validation-{iteration}.npz',states=np.asarray(states),actions=np.asarray(actions),
            forces=np.asarray(forces),initial=initial.cpu().numpy(),goal=target.cpu().numpy(),grasp_id=ids,angles=angles)
        return dict(iteration=iteration,rows=rows,success=float(success.float().mean()),
            mean_error=float(error.mean()),drop_rate=float(dropped.float().mean()))

    def save(name,iteration):
        assert all(torch.equal(value,actor.encoder.state_dict()[key]) for key,value in frozen_initial.items())
        torch.save(dict(actor=actor.state_dict(),critic=critic.state_dict(),teacher=teacher.state_dict(),
            predictor=predictor.state_dict(),optimizer=optimizer.state_dict(),numpy_rng=rng.bit_generator.state,
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),iterations=iteration,
            settings=dict(seed=a.seed,num_envs=a.num_envs,jepa_weight=a.jepa_weight,action_scale=a.action_scale,
                actor_type='goal-free-memory',jepa_mode=a.jepa_mode,
                arm=origin['arm'],frozen_encoder=True,privileged_inputs=False,
                force_scale=pretrained['settings']['force_scale'],pretraining_origin=origin,
                decision_interval=a.decision_interval,bc_data=str(a.bc_data) if a.bc_data else None,bc_updates=a.bc_updates,
                warm_log_std=a.warm_log_std,bc_anchor=a.bc_anchor,
                bc_goals=a.bc_goals,bc_retained_only=a.bc_retained_only,initialization=lineage,
                bc_data_sha256=hashlib.sha256(a.bc_data.read_bytes()).hexdigest() if a.bc_data else None,
                encoder=str(a.encoder),encoder_sha256=hashlib.sha256(a.encoder.read_bytes()).hexdigest(),
                actor_inputs=['normal force history','previous executed command','explicit relative goal'],
                privileged_state='Reward/training critic/evaluation only; never actor input',
                physics=config),history=history,best_validation=best),a.output/name)

    if a.bc_data and (a.bc_anchor or (a.bc_updates and not a.resume)):
        if a.bc_data is None:
            raise ValueError('BC updates require an explicit training-only counterfactual file')
        from jepa_tactile.reorientation.progress import angular_error,relative_goal
        with np.load(a.bc_data) as f:
            demonstrations={key:f[key] for key in f.files}
        assert set(demonstrations['grasp_id']).issubset(protocol['grasp_groups']['train'])
        assert demonstrations['after_quaternion'].shape[1]==1
        metadata=json.loads(a.bc_data.with_name('results.json').read_text())
        assert metadata['split']=='train'
        action_factor=metadata.get('action_scale',.15)/a.action_scale
        bc_obs=torch.as_tensor(demonstrations['prefix_observations'],device='cuda:0')
        bc_previous=torch.as_tensor(demonstrations['prefix_actions']*action_factor,device='cuda:0')
        bc_length=torch.as_tensor(demonstrations['length'],device='cuda:0')
        endpoint=demonstrations['after_quaternion'][:,0,:,-1]
        retained=demonstrations['retained'][:,0,:,-1]
        eligible=np.flatnonzero(retained.any(1)) if a.bc_retained_only else np.arange(len(retained))
        if not len(eligible):
            raise ValueError('No admissible imitation prefixes')
        bc_eligible=torch.as_tensor(eligible,device='cuda:0')
        (a.output/'imitation-data-audit.json').write_text(json.dumps(dict(
            total_prefixes=len(retained),sampled_prefixes=len(eligible),excluded_from_imitation=len(retained)-len(eligible),
            criterion='At least one no-drop candidate at the five-step endpoint' if a.bc_retained_only else 'All prefixes (historical default)',
            raw_data_preserved=True,action_rescaling=action_factor),indent=2)+'\n')
        labels=[]
        for angle in (15.,-15.,30.,-30.):
            target=relative_goal(demonstrations['initial_quaternion'],angle)
            cost=angular_error(endpoint,np.broadcast_to(target[:,None],endpoint.shape))+180*(~retained)
            chosen=cost.argmin(1)
            labels.append(demonstrations['actions'][np.arange(len(chosen)),chosen,0]*action_factor)
        bc_targets=torch.as_tensor(np.stack(labels,1),device='cuda:0')
        bc_goals=torch.tensor([.5,-.5,1.,-1.],device='cuda:0')
        if a.bc_goals=='collection':
            requested=demonstrations['collection_goal_degrees']
            goal_ids=np.array([{15.:0,-15.:1,30.:2,-30.:3}[float(g)] for g in requested])
            bc_goal_indices=torch.as_tensor(goal_ids,device='cuda:0')
        bc_optimizer=torch.optim.Adam(actor.parameters(),lr=3e-4)
        for update in range(0 if a.resume else a.bc_updates):
            ix=bc_eligible[torch.as_tensor(rng.integers(len(bc_eligible),size=32),device='cuda:0')]
            gi=bc_goal_indices[ix] if a.bc_goals=='collection' else torch.as_tensor(rng.integers(4,size=32),device='cuda:0')
            goals=torch.zeros(32,bc_obs.shape[1],3,device='cuda:0')
            goals[:,:,1]=bc_goals[gi,None]
            mean,_=actor(bc_obs[ix],bc_previous[ix],goals)
            selected=mean[torch.arange(32,device='cuda:0'),bc_length[ix]-1]
            loss=F.smooth_l1_loss(selected,bc_targets[ix,gi].clamp(-1,1))
            bc_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(),1.)
            bc_optimizer.step()
            if (update+1)%250==0:
                print(json.dumps(dict(bc_updates=update+1,bc_loss=float(loss.detach()))),flush=True)
        if not a.resume:
            if not a.initialize_from or a.bc_updates:
                with torch.no_grad():
                    actor.log_std.fill_(a.warm_log_std)
                teacher.load_state_dict(actor.encoder.state_dict())
            initial_validation=evaluate(0)
            best=initial_validation['success']
            history.append(dict(iteration=0,transitions=0,validation=initial_validation,
                bc_updates=a.bc_updates,supervision='Training-only physical counterfactual teacher actions'))
            save('bc-initial.pt',0)
            save('best.pt',0)
            (a.output/'history.json').write_text(json.dumps(history,indent=2)+'\n')
            print(json.dumps(history[-1]),flush=True)
        del bc_optimizer
        if not a.bc_anchor:
            del bc_obs,bc_previous,bc_length,bc_targets

    if a.initialize_from and not history:
        initial_validation=evaluate(0)
        best=initial_validation['success']
        history.append(dict(iteration=0,transitions=0,validation=initial_validation,
            supervision='Model-weight fork; no additional imitation warm-start'))
        save('best.pt',0)
        (a.output/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        print(json.dumps(history[-1]),flush=True)

    for iteration in range(completed,a.iterations):
        ids=rng.choice(protocol['grasp_groups']['train'],a.num_envs)
        # Predeclared curriculum: signed 15-degree commands for 25 iterations,
        # then the same four signed 15/30-degree conditions used in validation.
        curriculum_iteration=iteration+(lineage['source_iterations'] if lineage else 0)
        angles=rng.choice([15.,-15.] if curriculum_iteration<25 else [15.,-15.,30.,-30.],a.num_envs)
        env.restore(bank,ids)
        initial=env.score_state()['state'].clone()
        goal=torch.zeros(a.num_envs,3,device='cuda:0')
        goal[:,1]=torch.as_tensor(angles/30,device='cuda:0',dtype=torch.float32)
        target=goal_quaternion(initial[:,3:7],goal)
        previous=torch.zeros(a.num_envs,4,device='cuda:0')
        hidden=None
        dropped=torch.zeros(a.num_envs,dtype=torch.bool,device='cuda:0')
        old_error=quaternion_error(initial[:,3:7],target)
        buffers={key:[] for key in ('observations','next_observations','previous','goals','actions','logp','value','critic','reward')}
        with torch.no_grad():
            for step in range(50):
                observation=env.observe()
                state=env.score_state()['state'].clone()
                vf=privileged(state,initial,goal,previous)
                value=critic(vf)
                mean,hidden=actor(observation[:,None],previous[:,None],goal[:,None],hidden)
                distribution=actor.distribution(mean[:,0])
                if step%a.decision_interval==0:
                    raw_action=distribution.sample()
                action=raw_action.clamp(-1,1)
                logp=distribution.log_prob(raw_action).sum(-1)
                observed=env.step(action)
                after=env.score_state()['state'].clone()
                error=quaternion_error(after[:,3:7],target)
                now_dropped=(after[:,:3]-initial[:,:3]).norm(dim=-1)>=.1
                newly_dropped=now_dropped&~dropped
                dropped|=now_dropped
                success=(error<=5)&~dropped
                reward=(old_error-error).clamp(-30,30)/15+.1*success.float()-2*newly_dropped.float()
                reward-=.01*(action-previous).square().mean(-1)+.02*dropped.float()
                if step==49:
                    reward+=5*success.float()
                for key,value0 in dict(observations=observation,next_observations=observed,previous=previous,
                    goals=goal,actions=raw_action,logp=logp,value=value,critic=vf,reward=reward).items():
                    buffers[key].append(value0.clone())
                previous=action
                old_error=error
        tensors={key:torch.stack(value,1) for key,value in buffers.items()}
        advantage=torch.zeros_like(tensors['reward'])
        last=torch.zeros(a.num_envs,device='cuda:0')
        for step in reversed(range(50)):
            next_value=tensors['value'][:,step+1] if step<49 else 0
            delta=tensors['reward'][:,step]+.99*next_value-tensors['value'][:,step]
            last=delta+.99*.95*last
            advantage[:,step]=last
        returns=advantage+tensors['value']
        advantage=(advantage-advantage.mean())/advantage.std().clamp_min(1e-6)
        losses=[]
        for epoch in range(4):
            permutation=torch.randperm(a.num_envs,device='cuda:0')
            for selection in permutation.split(32):
                obs=tensors['observations'][selection]
                mean,_,belief=actor.with_belief(obs,tensors['previous'][selection],tensors['goals'][selection])
                distribution=actor.distribution(mean)
                logp=distribution.log_prob(tensors['actions'][selection]).sum(-1)
                ratio=(logp-tensors['logp'][selection]).clamp(-10,10).exp()
                adv=advantage[selection]
                policy=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv)[:,::a.decision_interval].mean()
                values=critic(tensors['critic'][selection])
                value_loss=F.mse_loss(values,returns[selection])
                entropy=distribution.entropy().sum(-1)[:,::a.decision_interval].mean()
                jepa=torch.zeros((),device='cuda:0')
                if a.jepa_weight:
                    if a.jepa_mode=='memory':
                        samples=sample_predictions(belief,obs,tensors['next_observations'][selection],tensors['actions'][selection])
                        present=samples['present']
                        future=samples['future']
                    else:
                        flat=obs.flatten(0,1)
                        ix=torch.randint(len(flat),(256,),device='cuda:0')
                        present=flat[ix]
                        future=tensors['next_observations'][selection].flatten(0,1)[ix]
                        action=tensors['actions'][selection].flatten(0,1)[ix].clamp(-1,1)
                    z=actor.encode(present)
                    with torch.no_grad():
                        current=(teacher(actor.preprocess(present[:,-1:].expand_as(present)))-actor.latent_mean)/actor.latent_std
                        targetz=(teacher(actor.preprocess(future[:,-1:].expand_as(future)))-actor.latent_mean)/actor.latent_std
                    if a.jepa_mode=='memory':
                        predicted=current+predictor(samples['belief'],samples['actions'],samples['horizon_index'])
                    else:
                        predicted=current+predictor(torch.cat((z,action),-1))
                    jepa=F.mse_loss(predicted,targetz)+.1*regularization(z)
                anchor=torch.zeros((),device='cuda:0')
                if a.bc_anchor:
                    ix=bc_eligible[torch.as_tensor(rng.integers(len(bc_eligible),size=16),device='cuda:0')]
                    gi=bc_goal_indices[ix] if a.bc_goals=='collection' else torch.as_tensor(rng.integers(4,size=16),device='cuda:0')
                    anchor_goal=torch.zeros(16,bc_obs.shape[1],3,device='cuda:0')
                    anchor_goal[:,:,1]=bc_goals[gi,None]
                    anchor_mean,_=actor(bc_obs[ix],bc_previous[ix],anchor_goal)
                    chosen=anchor_mean[torch.arange(16,device='cuda:0'),bc_length[ix]-1]
                    anchor=F.smooth_l1_loss(chosen,bc_targets[ix,gi].clamp(-1,1))
                loss=policy+.5*value_loss-.005*entropy+a.jepa_weight*jepa+a.bc_anchor*anchor
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters,1.)
                optimizer.step()
                update_ema(teacher,actor.encoder)
                losses.append([float(policy.detach()),float(value_loss.detach()),float(jepa.detach()),float(anchor.detach())])
        record=dict(iteration=iteration+1,transitions=(iteration+1)*a.num_envs*50,
            train_success=float(success.float().mean()),train_error=float(error.mean()),train_drops=float(dropped.float().mean()),
            reward=float(tensors['reward'].sum(1).mean()),losses=np.mean(losses,axis=0).tolist(),seconds=time.monotonic()-started)
        if (iteration+1)%25==0 or iteration+1==a.iterations:
            validation=evaluate(iteration+1)
            record['validation']=validation
            history.append(record)
            if validation['success']>best:
                best=validation['success']
                save('best.pt',iteration+1)
            save('latest.pt',iteration+1)
            (a.output/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        else:
            history.append(record)
        if (iteration+1)%5==0:
            print(json.dumps(record),flush=True)
    env.close()
except BaseException:
    import traceback
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
