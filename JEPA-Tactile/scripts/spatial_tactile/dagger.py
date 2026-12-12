"""Vectorized student-driven physical DAgger with per-rollout recurrent updates."""
import argparse
from collections import deque
import json
import math
from pathlib import Path
import sys
import time

from base import ROOT, atomic, FrozenTeacher, launch, physical_action, policy_input, sim, state_labels
from common import estimator_input
from models import Student, load_factor, mask_hidden, select_hidden
from sensor import Contact, WIDTHS
from task_math import angle, multiply
from common import quat_conj
import torch
from torch import nn


def actor_input(obs,calibration,channels,sensor,oracle,tracker=None,matched_width=0):
    common=policy_input(obs,calibration)
    if oracle=='O0':
        return obs
    values=[common]
    if sensor!='F0':
        measurement=channels[sensor]
        if matched_width:
            parts=[measurement]
            for i in range(1,math.ceil(matched_width/measurement.shape[-1])):
                parts.append(torch.sin(i*measurement))
            measurement=torch.cat(parts,-1)[...,:matched_width]
        values.append(measurement)
    if oracle=='O1':
        values.append(obs[:,35:39])
    if oracle=='O2':
        values.append(obs[:,52:56])
    if oracle=='O3':
        values.append(angle(obs[:,35:39],obs[:,48:52])[:,None])
    if oracle=='O4':
        values.append(tracker.step(estimator_input(common[:,:74],channels['F1'].reshape(-1,16,3)*20))[:,:4])
    return torch.cat(values,-1)


def variants(sensor,oracle):
    return {sensor,'F1'} if oracle=='O4' else {sensor}


def penalties(net,pred,target,physical,state,delta,z,limits,scale,latent_objective):
    acts,code,h=pred
    lo,hi=limits
    if net.loss=='A0':
        loss=(acts-target).square().mean()
    elif net.loss=='A1':
        loss=(acts-target.clamp(-1,1)).square().mean()
    else:
        loss=(physical_action(acts,lo,hi)-physical).square().mean()
    action_loss=loss
    if net.latent:
        loss=loss*int(latent_objective!='LD0')
        if latent_objective!='LD3':
            loss=loss+((code-z)/scale).square().mean()
    if net.objective in ('D1','D3') or latent_objective=='LD2':
        q=nn.functional.normalize(net.orientation(h),dim=-1)
        loss=loss+.1*angle(q,state[...,:4]).square().mean()
    if net.objective in ('D2','D3'):
        r=net.delta(h)
        norms=r.norm(dim=-1,keepdim=True)
        q=torch.cat((torch.cos(norms/2),r*.5*torch.sinc(norms/(2*math.pi))),-1)
        loss=loss+.1*angle(q,delta).square().mean()
    if net.objective=='D3':
        p=net.state(h)
        std=h.new_tensor([.05]*3+[.3]*3+[3.]*3)
        error=((p-state[...,4:])/std).square()
        loss=loss+.05*(error[...,:3].mean()+error[...,3:].mean())
    return loss,action_loss


def open_tracker(path,env):
    if not path:
        return None
    sys.path.insert(0,str(ROOT/'scripts/tactile_state_estimation'))
    from estimator import restore, Tracker
    return Tracker(restore(path,env.device),env.calibrated)


def main(a):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    a.output.mkdir(parents=True,exist_ok=True)
    sensors=variants(a.sensor,a.oracle)
    env,vec=sim(a.envs,a.seed,sensors!={'F0'},tolerance=a.tolerance)
    contact=Contact(env,sensors,selected=json.loads(a.site_selection.read_text()) if a.site_selection else None)
    vec.reset()
    tracker=open_tracker(a.estimator,env)
    expert=FrozenTeacher().eval().to(env.device)
    factor=load_factor(a.factor,env.device) if a.factor else None
    if a.factor_adapter:
        net=load_factor(a.factor_adapter,env.device)
        model_config={'latent':net.latent}
    else:
        width=146 if a.oracle=='O0' else 76+(a.matched_width or WIDTHS[a.sensor])+{'O1':4,'O2':4,'O3':1,'O4':4}.get(a.oracle,0)
        model_config=dict(width=width,objective=a.objective,loss=a.loss,
                          latent=factor.latent if factor else 0,mode=a.motor,temporal=a.temporal)
        if a.representation!='raw':
            model_config['representation']=a.representation
        net=Student(**model_config).to(env.device)
        if factor:
            net.inherit(factor)
        if a.encoder:
            enc=torch.load(a.encoder,map_location=env.device,weights_only=True)
            if enc['sensor']!=a.sensor:
                raise ValueError('Sensor representation and dataset must match')
            net.sensor_encoder.load_state_dict(enc['encoder'])
        if a.state_initialize:
            from estimate import SpatialEstimate
            available=torch.load(a.state_initialize,map_location=env.device,weights_only=True)
            if available['sensor']!=a.sensor or available['arch']!='persistent' or a.oracle!='none':
                raise ValueError('State warm-start requires a matched persistent tactile estimator')
            prior=SpatialEstimate(a.sensor,available['arch']).to(env.device)
            prior.load_state_dict(available['model'])
            with torch.no_grad():
                indices=list(range(64))+list(range(66,70))+list(range(76,width))
                weights=prior.embedding[0].weight/prior.input_scale
                net.embedding[0].weight.zero_()
                net.embedding[0].weight[:,indices]=weights
                net.embedding[0].bias.copy_(prior.embedding[0].bias-weights@prior.input_center)
                net.embedding[2].load_state_dict(prior.embedding[2].state_dict())
                net.memory.load_state_dict(prior.memory.state_dict())
    optimizer=torch.optim.AdamW(net.parameters(),lr=1e-4)
    start=0
    is_factor=bool(a.factor_adapter)
    ident=dict(sensor=a.sensor,oracle=a.oracle,objective=a.objective,loss=a.loss,
               envs=a.envs,rollout=a.rollout,seed=a.seed,model_config=model_config,
               optimizer='AdamW',learning_rate=1e-4,epochs=a.epochs,minibatches=a.batches,
               gradient_clip=1.,teacher_mix=a.mix,retention='stock',tolerance=a.tolerance,
               latent_objective=a.latent_objective,teacher_factor=str(a.factor) if a.factor else None,
               factor_adapter=is_factor,temporal=a.temporal,hidden_mode=a.hidden,
               replay=a.replay,gpu=torch.cuda.get_device_name(),estimator=str(a.estimator) if a.estimator else None)
    if a.site_selection:
        ident['site_selection']=str(a.site_selection)
    if a.matched_width:
        ident['matched_width']=a.matched_width
    updates=teacher_queries=supervised=0
    if a.resume:
        old=torch.load(a.resume,map_location=env.device,weights_only=True)
        saved=old['manifest']
        if any(saved[k]!=v for k,v in ident.items() if k!='gpu'):
            raise ValueError('Resume configuration differs from checkpoint')
        net.load_state_dict(old['model'])
        optimizer.load_state_dict(old['optimizer'])
        start=old['iteration']
        updates,teacher_queries,supervised=old['accounting']
        if not start<a.iterations:
            raise ValueError('Resume endpoint must exceed the saved iteration')
    if a.initialize:
        saved=torch.load(a.initialize,map_location=env.device,weights_only=True)
        net.load_state_dict(saved['model'],strict=True)
    atomic(a.output/'manifest.json',dict(**ident,parameters=sum(p.numel() for p in net.parameters()),
                                      start=start,end=a.iterations))
    obs=vec.get_observations()['policy']
    done=torch.ones(a.envs,device=env.device,dtype=torch.bool)
    old_q=env.calibrated.clone()
    h=None if is_factor else net.initial(a.envs,env.device)
    lo,hi=env.hand_dof_lower_limits.clone(),env.hand_dof_upper_limits.clone()
    account_path=a.output/'training.jsonl'
    replay=deque(maxlen=4)
    carry=deque(maxlen=16)
    stopped=a.output/'stop-after-checkpoint'
    ticks_per_rollout=a.envs*a.rollout

    def publish(i):
        path=a.output/f'iter-{i:05d}.pt'
        tmp=path.with_suffix('.tmp')
        saved=dict(model=net.state_dict(),model_config=model_config,manifest=ident,
                   optimizer=optimizer.state_dict(),iteration=i,accounting=(updates,teacher_queries,supervised))
        if is_factor:
            saved['latent']=net.latent
        torch.save(saved,tmp)
        check=torch.load(tmp,map_location='cpu',weights_only=True)
        assert check['iteration']==i and check['optimizer']['state']
        tmp.replace(path)
        return path

    for i in range(start+1,a.iterations+1):
        begin=time.monotonic()
        if factor and a.motor=='M1' and i>=200:
            net.motor.requires_grad_(True)
        data=[]
        h0=h
        interventions=0
        expert_wall=0.
        with torch.no_grad():
            for _ in range(a.rollout):
                measure=contact.sample()
                for value in measure.values():
                    value[done]=0
                x=actor_input(obs,env.calibrated,measure,a.sensor,a.oracle,tracker,a.matched_width)
                q=obs[:,35:39]
                delta=multiply(q,quat_conj(torch.where(done[:,None],q,old_q)))
                old_q=q.clone()
                teacher_start=time.monotonic()
                raw=(factor or expert)(obs)
                z=factor.encode(obs)[1] if factor else obs[:,:0]
                expert_wall+=time.monotonic()-teacher_start
                if is_factor:
                    command=net(obs)
                else:
                    if a.hidden=='recompute':
                        carry.append((x,done,h))
                    result,h=net.sequence(x[None],h)
                    command=result[0][0]
                if a.smoke and not (torch.isfinite(command).all() and torch.isfinite(raw).all()):
                    raise ValueError('Non-finite teacher or student action')
                action=command
                if a.mix:
                    probability=.5*max(0.,1-teacher_queries/10_000_000)
                    mask=torch.rand(a.envs,device=env.device)<probability
                    interventions+=int(mask.sum())
                    action=torch.where(mask[:,None],raw,command)
                physical=physical_action(raw,lo,hi)
                data.append((x,raw,physical,state_labels(obs),delta,z,done.clone(),action.clamp(-1,1)))
                new,_,done,_=vec.step(action)
                done=done.bool()
                if tracker:
                    tracker.reset_lanes(done,env.calibrated)
                if h is not None:
                    h=mask_hidden(h,done)
                obs=new['policy']
                teacher_queries+=a.envs
        torch.cuda.synchronize()
        collection=time.monotonic()-begin
        current=tuple(torch.stack(v) for v in zip(*data))
        losses=[]
        phys_errors=[]
        if a.replay and replay:
            historical,hist_h=replay[i%len(replay)]
        else:
            historical=hist_h=None
        for _ in range(a.epochs):
            for ids in torch.randperm(a.envs,device=env.device).chunk(a.batches):
                x,y,target,state,delta,z,boundaries,_=(v[:,ids] for v in current)
                if historical is not None:
                    cut=math.ceil(len(ids)*.75)
                    x,y,target,state,delta,z,boundaries,_=(torch.cat((v[:,ids[:cut]],w[:,ids[cut:]]),1)
                                                           for v,w in zip(current,historical))
                if is_factor:
                    pred=net(x)
                    loss=(pred-y).square().mean()
                    action_loss=loss
                else:
                    initial=select_hidden(h0,ids)
                    if historical is not None:
                        def merge(left,right):
                            return tuple(merge(a,b) for a,b in zip(left,right)) if isinstance(left,tuple) else torch.cat((left[:,:cut],right[:,cut:]),1)
                        initial=merge(initial,select_hidden(hist_h,ids))
                    pred,_=net.sequence(x,initial,boundaries)
                    loss,action_loss=penalties(net,pred,y,target,state,delta,z,
                                               (lo[ids],hi[ids]),factor.latent_scale if factor else None,
                                               a.latent_objective)
                    pred=pred[0]
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
                losses.append(loss.detach())
                phys_errors.append((physical_action(pred.detach(),lo[ids],hi[ids])-target).square().mean())
                updates+=1
                supervised+=len(ids)*a.rollout
        if a.replay:
            replay.append((current,h0))
        if carry:
            with torch.no_grad():
                xx,rr,hh=zip(*carry)
                _,h=net.sequence(torch.stack(xx),hh[0],torch.stack(rr))
                h=mask_hidden(h,done)
        m=env.metrics.cpu().tolist()
        env.metrics.zero_()
        env.mode_decisions.zero_()
        row=dict(iteration=i,decisions=i*ticks_per_rollout,expert_queries=teacher_queries,
                 optimizer_updates=updates,supervised_examples=supervised,teacher_interventions=interventions,
                 reward_metrics=m,collect_seconds=collection,iteration_seconds=time.monotonic()-begin,
                 teacher_dispatch_seconds=expert_wall,loss=float(torch.stack(losses).mean()),
                 physical_rmse_rad=float(torch.stack(phys_errors).mean().sqrt()),
                 peak_reserved_bytes=torch.cuda.max_memory_reserved())
        with account_path.open('a') as handle:
            handle.write(json.dumps(row,allow_nan=False)+'\n')
        print(row,flush=True)
        if i%25==0 or i in (50,100,200,400,800,1125,1500,2000,a.iterations) or stopped.exists():
            checkpoint=publish(i)
        if stopped.exists():
            atomic(a.output/'stopped.json',dict(**row,checkpoint=str(checkpoint)))
            return
    atomic(a.output/'complete.json',dict(**row,checkpoint=str(checkpoint)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--envs',type=int,default=2048)
    p.add_argument('--rollout',type=int,default=64)
    p.add_argument('--iterations',type=int,default=200)
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--batches',type=int,default=4)
    p.add_argument('--seed',type=int,default=5501)
    p.add_argument('--sensor',choices=WIDTHS,default='F1')
    p.add_argument('--oracle',choices=('none','O0','O1','O2','O3','O4'),default='none')
    p.add_argument('--objective',choices=('D0','D1','D2','D3'),default='D0')
    p.add_argument('--loss',choices=('A0','A1','A2'),default='A2')
    p.add_argument('--factor',type=Path)
    p.add_argument('--factor-adapter',type=Path)
    p.add_argument('--estimator',type=Path)
    p.add_argument('--latent-objective',choices=('LD0','LD1','LD2','LD3'),default='LD1')
    p.add_argument('--motor',choices=('M0','M1','M2','M3'),default='M0')
    p.add_argument('--temporal',choices=('gru','lstm','ar'),default='gru')
    p.add_argument('--hidden',choices=('carry','recompute'),default='carry')
    p.add_argument('--tolerance',type=float,default=5)
    p.add_argument('--resume',type=Path)
    p.add_argument('--initialize',type=Path)
    p.add_argument('--state-initialize',type=Path)
    p.add_argument('--representation',choices=('raw','random','learned','frozen','finetune'),default='raw')
    p.add_argument('--encoder',type=Path)
    p.add_argument('--site-selection',type=Path)
    p.add_argument('--matched-width',type=int,default=0)
    p.add_argument('--replay',action='store_true')
    p.add_argument('--mix',action='store_true')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    if (args.oracle=='O4')!=bool(args.estimator):
        p.error('Estimated orientation requires an estimator checkpoint')
    if args.temporal=='ar' and not args.factor:
        p.error('Autoregressive latent tracking requires a factorized teacher')
    launch(main,args)
