"""Phase-balanced sequence BC. GRU state is rebuilt from each episode's prefix."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from jepa_tactile.learning.recurrent_bc import RecurrentPolicy,load


def read(directories,split):
    episodes=[]
    for directory in directories:
        for path in sorted((directory/'accepted').glob('*.npz')):
            with np.load(path,allow_pickle=False) as z:
                meta=json.loads(str(z['metadata']))
                if meta['split']!=split or not meta['success']:continue
                episodes.append({k:z[k].copy() for k in ('observations','actions','phases','bounds')})
    return episodes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=100);p.add_argument('--updates',type=int,default=16)
    p.add_argument('--init-checkpoint',type=Path);p.add_argument('--window',type=int,default=32);p.add_argument('--seed',type=int,default=7)
    a=p.parse_args();torch.set_num_threads(2);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
    train=read(a.data,'train');val=read(a.data,'validation')
    if not train or not val:raise ValueError('Require successful training AND independently collected validation episodes; failures are excluded')
    for ep in train+val:
        if not np.array_equal(ep['bounds'],train[0]['bounds']):raise ValueError('Joint bounds differ')
    model=load(a.init_checkpoint) if a.init_checkpoint else RecurrentPolicy(train[0]['bounds'])
    if not torch.equal(model.bounds,torch.from_numpy(train[0]['bounds'])):raise ValueError('Initial checkpoint bounds differ')
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4)
    a.output.mkdir(parents=True,exist_ok=False);best=float('inf');history=[]
    joint_scale=.5*(model.bounds[:,1]-model.bounds[:,0])
    def objective(error):
        # Arm errors have much larger Cartesian consequences than finger
        # errors. Compare radians with .01 rad arm and .1 rad hand tolerances.
        joint_error=error*joint_scale
        return .5*((joint_error[...,:6]/.01).square().mean()+(joint_error[...,6:]/.1).square().mean())
    # Select phase, episode containing it, then a timestep in that phase.
    phases=sorted(set(np.concatenate([e['phases'] for e in train])))
    pools={s:[e for e in train if s in e['phases']] for s in phases}
    def loss(ep,start,end):
        # Keep gradients through the complete prefix so a late grasp loss
        # can teach the GRU to retain tactile localization hundreds of steps ago.
        pred,_=model(torch.from_numpy(ep['observations'][:end])[None])
        err=pred[0,start:end]-torch.from_numpy(ep['actions'][start:end])
        return objective(err)
    def validate():
        model.eval()
        with torch.no_grad():
            scores=[]
            for ep in val:
                pred,_=model(torch.from_numpy(ep['observations'])[None]);err=pred[0]-torch.from_numpy(ep['actions'])
                scores.extend([float(objective(err[ep['phases']==s])) for s in set(ep['phases'])])
        return float(np.mean(scores))
    def save_checkpoint(epoch,score):
        torch.save(dict(policy_class='RecurrentPolicy',hidden=model.hidden,policy=model.state_dict(),epoch=epoch,
            validation_loss=score,initial_checkpoint=str(a.init_checkpoint) if a.init_checkpoint else None,
            data_directories=[str(p) for p in a.data],
            loss='joint-space error, arm tolerance .01 rad, hand tolerance .1 rad'),a.output/'bc.pt')
    if a.init_checkpoint:
        best=validate();save_checkpoint(-1,best)
    for epoch in range(a.epochs):
        model.train();losses=[]
        for _ in range(a.updates):
            phase=rng.choice(phases);ep=pools[phase][rng.integers(len(pools[phase]))]
            anchor=int(rng.choice(np.flatnonzero(ep['phases']==phase)))
            start=max(0,anchor-a.window//2);end=min(len(ep['actions']),start+a.window)
            training_loss=loss(ep,start,end);optimizer.zero_grad();training_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();losses.append(training_loss.item())
        score=validate()
        history.append(dict(epoch=epoch,train_loss=float(np.mean(losses)),validation_phase_loss=score))
        if score<best:
            best=score;save_checkpoint(epoch,score)
        (a.output/'metrics.json').write_text(json.dumps(dict(train_episodes=len(train),validation_episodes=len(val),train_transitions=sum(len(e['actions']) for e in train),initial_checkpoint=str(a.init_checkpoint) if a.init_checkpoint else None,history=history),indent=2))
        if epoch%10==0:print(json.dumps(history[-1]),flush=True)


if __name__=='__main__':main()
