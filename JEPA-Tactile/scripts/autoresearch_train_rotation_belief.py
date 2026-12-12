"""Train a force/action-only recurrent controller model with offline pose labels.

The encoder is frozen. Physical rotation/retention supervision and latent future
prediction are explicitly separated; this is a hybrid JEPA control experiment.
"""
import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torch.nn import functional as F
from jepa_tactile.reorientation.models import load
from jepa_tactile.reorientation.progress import signed_rotation
from jepa_tactile.reorientation.rotation_belief import RotationBelief


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--encoder',type=Path,default=ROOT/'runs/reorientation-v3/size-20000/seed-1/jepa/model.pt')
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--updates',type=int,default=3000)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--action-only',action='store_true')
    p.add_argument('--extra-paths',type=Path,help='Train/validation counterfactual path root; split membership is checked')
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    rng=np.random.default_rng(9100+a.seed)
    started=time.monotonic()
    encoder,_=load(a.encoder,a.device)
    encoder.requires_grad_(False)
    with np.load(ROOT/'data/reorientation-shared-v1/transitions.npz') as f:
        data={key:f[key] for key in f.files}
    with np.load(ROOT/'data/reorientation-temporal-v1/index.npz') as f:
        step=f['step'].copy()
    tensors={}
    counter={}
    used_grasps={}
    for split in ('train','validation'):
        rows=np.flatnonzero((data['split']==split)&(step>=0))
        episodes=[]
        for eid in np.unique(data['episode_id'][rows]):
            ix=rows[data['episode_id'][rows]==eid]
            ix=ix[np.argsort(step[ix])]
            if len(ix)!=50 or not np.array_equal(step[ix],np.arange(50)):
                continue
            assert np.array_equal(data['next_observations'][ix[:-1]],data['observations'][ix[1:]])
            episodes.append(ix)
        order=np.stack(episodes)
        used_grasps[split]=np.unique(data['grasp_id'][order]).tolist()
        obs=np.concatenate((data['observations'][order[:,:1]],data['next_observations'][order]),1)
        q=np.concatenate((data['object_states'][order[:,:1],3:7],data['next_object_states'][order,3:7]),1)
        target=signed_rotation(np.broadcast_to(q[:,:1],q.shape).reshape(-1,4),q.reshape(-1,4)).reshape(len(q),51,3)/30.
        rawacts=data['actions'][order]
        previous=np.concatenate((np.zeros((len(q),1,4),np.float32),rawacts),1)
        retained=np.concatenate((data['retained'][order[:,:1]],data['next_retained'][order]),1)
        retained=np.logical_and.accumulate(retained,axis=1)
        with torch.no_grad():
            encoded=[]
            flat=torch.as_tensor(obs.reshape(-1,10,16,3),device=a.device)
            for batch in flat.split(2048):
                encoded.append(encoder.encode(batch))
            features=torch.cat(encoded).reshape(len(q),51,-1)
        if a.action_only:
            features.zero_()
        tensors[split]=dict(features=features,previous=torch.as_tensor(previous,device=a.device),
            actions=torch.as_tensor(rawacts,device=a.device),target=torch.as_tensor(target,dtype=torch.float32,device=a.device),
            retained=torch.as_tensor(retained,dtype=torch.float32,device=a.device))
        with np.load(ROOT/f'runs/reorientation-progress-v1/data/{split}/counterfactuals.npz') as f:
            d={k:f[k] for k in f.files}
        assert set(d['grasp_id']).issubset(set(used_grasps[split]))
        sh=d['prefix_observations'].shape
        with torch.no_grad():
            features=encoder.encode(torch.as_tensor(d['prefix_observations'].reshape(-1,10,16,3),device=a.device)).reshape(sh[0],sh[1],-1)
        if a.action_only:
            features.zero_()
        after=d['after_quaternion']
        initial=np.broadcast_to(d['initial_quaternion'][:,None,None,None,:],after.shape)
        target=signed_rotation(initial.reshape(-1,4),after.reshape(-1,4)).reshape(after.shape[:-1]+(3,))/30.
        current=signed_rotation(d['initial_quaternion'],d['current_quaternion'])/30.
        counter[split]=dict(features=features,previous=torch.as_tensor(d['prefix_actions'],device=a.device),
            lengths=torch.as_tensor(d['length'],device=a.device),actions=torch.as_tensor(d['actions'],device=a.device),
            target=torch.as_tensor(target.mean(1),dtype=torch.float32,device=a.device),
            current=torch.as_tensor(current,dtype=torch.float32,device=a.device),
            retained=torch.as_tensor(d['retained'].mean(1),dtype=torch.float32,device=a.device))
    assert not set(used_grasps['train'])&set(used_grasps['validation'])
    if a.extra_paths:
        for split in ('train','validation'):
            with np.load(a.extra_paths/split/'counterfactuals.npz') as f:
                d={key:f[key] for key in f.files}
            assert set(d['grasp_id']).issubset(set(used_grasps[split]))
            sh=d['prefix_observations'].shape
            with torch.no_grad():
                raw=torch.as_tensor(d['prefix_observations'].reshape(-1,10,16,3),device=a.device)
                features=torch.cat([encoder.encode(part) for part in raw.split(2048)]).reshape(sh[0],sh[1],-1)
                del raw
            if a.action_only:
                features.zero_()
            after=d['after_quaternion']
            initial=np.broadcast_to(d['initial_quaternion'][:,None,None,None,:],after.shape)
            target=signed_rotation(initial.reshape(-1,4),after.reshape(-1,4)).reshape(after.shape[:-1]+(3,))/30.
            current=signed_rotation(d['initial_quaternion'],d['current_quaternion'])/30.
            counter[split+'_paths']=dict(features=features,previous=torch.as_tensor(d['prefix_actions'],device=a.device),
                lengths=torch.as_tensor(d['length'],device=a.device),actions=torch.as_tensor(d['actions'],device=a.device),
                target=torch.as_tensor(target.mean(1),dtype=torch.float32,device=a.device),
                current=torch.as_tensor(current,dtype=torch.float32,device=a.device),
                retained=torch.as_tensor(d['retained'].mean(1),dtype=torch.float32,device=a.device))
    model=RotationBelief(encoder.dim).to(a.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4)
    best=float('inf')
    history=[]

    @torch.no_grad()
    def validate():
        t=tensors['validation']
        beliefs,_=model.observe(t['features'],t['previous'])
        current=model.current(beliefs)
        keep=t['retained'].bool()
        belief_error=(current-t['target']).norm(dim=-1)*30
        zero=t['target'].norm(dim=-1)*30
        errors=[]
        regrets=[]
        for key in ('validation','validation_paths'):
            if key not in counter:
                continue
            c=counter[key]
            # Bound validation memory for long prefixes.
            beliefs=[]
            for start in range(0,len(c['features']),64):
                cb,_=model.observe(c['features'][start:start+64],c['previous'][start:start+64])
                beliefs.append(cb[torch.arange(len(cb),device=a.device),c['lengths'][start:start+64]-1])
            cb=torch.cat(beliefs)
            count=c['actions'].shape[1]
            for hi,k in enumerate((1,3,5)):
                b=cb[:,None].expand(-1,count,-1).reshape(-1,128)
                pred,_,_=model.predict(b,c['actions'][:,:,:k].reshape(-1,k,4),k)
                pred=pred.reshape(-1,count,3)
                mask=c['retained'][:,:,hi]>.5
                errors.append(float(((pred-c['target'][:,:,hi]).norm(dim=-1)*30)[mask].mean()))
                # Prospective goal-magnitude validation, never a pose input.
                for angle in (-30,-15,15,30):
                    g=torch.zeros_like(pred)
                    g[:,:,1]=angle/30
                    scores=(pred-g).norm(dim=-1)
                    truth=(c['target'][:,:,hi]-g).norm(dim=-1)*30
                    ids=scores.argmin(1)
                    regrets.append(float((truth[torch.arange(len(ids),device=a.device),ids]-truth.min(1).values).mean()))
        return dict(belief_error_degrees=float(belief_error[keep].mean()),
            zero_belief_error_degrees=float(zero[keep].mean()),
            future_error_degrees=errors,mean_counterfactual_regret_degrees=float(np.mean(regrets)),
            selection='Mean retained future rotation error; validation only; rotvec-distance surrogate')

    for update in range(a.updates):
        if update%2==0:
            t=tensors['train']
            ix=torch.as_tensor(rng.integers(len(t['features']),size=16),device=a.device)
            b,_=model.observe(t['features'][ix],t['previous'][ix])
            keep=t['retained'][ix]
            current=model.current(b)
            loss=(F.smooth_l1_loss(current,t['target'][ix],reduction='none').mean(-1)*keep).sum()/keep.sum().clamp_min(1)
            k=int(rng.choice([1,3,5]))
            start=torch.as_tensor(rng.integers(51-k,size=16),device=a.device)
            bb=b[torch.arange(16,device=a.device),start]
            seq=t['actions'][ix[:,None],start[:,None]+torch.arange(k,device=a.device)]
            future,logit,latent=model.predict(bb,seq,k)
            target=t['target'][ix,start+k]
            retained=t['retained'][ix,start+k]
            loss=loss+((future-target).square().mean(-1)*retained).sum()/retained.sum().clamp_min(1)
            loss=loss+.1*F.binary_cross_entropy_with_logits(logit,retained)
            if not a.action_only:
                loss=loss+.1*F.mse_loss(latent,t['features'][ix,start+k])
        else:
            c=counter['train_paths' if a.extra_paths and rng.random()<.75 else 'train']
            ix=torch.as_tensor(rng.integers(len(c['features']),size=32),device=a.device)
            b,_=model.observe(c['features'][ix],c['previous'][ix])
            b=b[torch.arange(32,device=a.device),c['lengths'][ix]-1]
            hi=int(rng.integers(3))
            k=(1,3,5)[hi]
            current=model.current(b)
            count=c['actions'].shape[1]
            b=b[:,None].expand(-1,count,-1).reshape(-1,128)
            future,logit,_=model.predict(b,c['actions'][ix,:,:k].reshape(-1,k,4),k)
            target=c['target'][ix,:,hi].reshape(-1,3)
            retained=c['retained'][ix,:,hi].reshape(-1)
            loss=F.mse_loss(current,c['current'][ix])+((future-target).square().mean(-1)*retained).sum()/retained.sum().clamp_min(1)
            loss=loss+.1*F.binary_cross_entropy_with_logits(logit,retained)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        optimizer.step()
        if (update+1)%100==0:
            metrics=validate()
            score=float(np.mean(metrics['future_error_degrees']))
            record=dict(updates=update+1,loss=float(loss.detach()),validation=metrics)
            history.append(record)
            if score<best:
                best=score
                saved=copy.deepcopy(model.state_dict())
                selected_update=update+1
            print(json.dumps(record),flush=True)
    if not history:
        raise ValueError('At least 100 updates required')
    model.load_state_dict(saved)
    metrics=dict(seed=a.seed,updates=a.updates,selected_update=selected_update,validation=validate(),
        encoder=str(a.encoder.relative_to(ROOT) if a.encoder.is_relative_to(ROOT) else a.encoder),
        encoder_sha256=hashlib.sha256(a.encoder.read_bytes()).hexdigest(),
        action_only=a.action_only,history=history,training_grasps=used_grasps,
        extra_paths=str(a.extra_paths) if a.extra_paths else None,
        pose_supervision='Training current/future reset-relative world-frame rotvec; retained labels; never deployment input',
        latent_prediction_weight=0 if a.action_only else .1,encoder_frozen=True,seconds=time.monotonic()-started)
    torch.save(dict(model=model.state_dict(),dim=encoder.dim,metrics=metrics),a.output/'model.pt')
    (a.output/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')


if __name__=='__main__':
    main()
