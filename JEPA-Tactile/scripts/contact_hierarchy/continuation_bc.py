"""Clone successful physical MPC continuations and evaluate on disjoint grasps."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback

from common import ROOT, load_banks

sys.path.insert(0,str(ROOT/'scripts'))
from train_mpc_scaffold import start_sim


def run(args):
    import torch
    from torch import nn
    from jepa_tactile.reorientation.env import ReorientationEnv
    from jepa_tactile.reorientation.rotation_skill import observe, target_quaternion
    from jepa_tactile.reorientation.tactile_ppo import quaternion_error

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    angles = (105,120,135,150,160,170,175,180)
    physics = json.loads((ROOT/'configs/reorientation-v1.json').read_text())
    physics.update(action_scale=.48,joint_residual_scale=.70)
    env = ReorientationEnv(96,config=physics)
    device = env.device
    _, splits = load_banks(device)
    records = []
    for folder in args.datasets:
        report = json.loads((folder/'oracle.json').read_text())
        data = torch.load(folder/'trajectories.pt',weights_only=True,map_location='cpu')
        for lane,outcome in enumerate(report['checkpoints']['160']):
            if outcome['terminal']:
                grasp = int(data['handoffs']['grasp'][lane])
                assert grasp in splits['train']
                x = torch.stack([step['observation'][lane] for step in data['decisions']])
                y = torch.stack([step['action'][lane] for step in data['decisions']])
                records.append((grasp,-report['degrees'],x,y))
    grasps = sorted({g for g,_,_,_ in records})
    if len(grasps)<4:
        raise RuntimeError('Successful demonstrations cover fewer than four training grasps')
    order = torch.randperm(len(grasps)).tolist()
    holdout = {grasps[i] for i in order[:max(1,len(grasps)//4)]}
    def tensors(is_holdout):
        kept = [r for r in records if (r[0] in holdout)==is_holdout]
        return (*(torch.cat([r[c] for r in kept]).to(device) for c in (2,3)),len(kept))
    x,y,train_count=tensors(False)
    vx,vy,valid_count=tensors(True)
    center=x.mean(0)
    scale=x.std(0).clamp_min(.02)
    actor=nn.Sequential(nn.Linear(x.shape[1],256),nn.ELU(),nn.Linear(256,256),nn.ELU(),
                        nn.Linear(256,128),nn.ELU(),nn.Linear(128,y.shape[1]),nn.Tanh()).to(device)
    optimizer=torch.optim.AdamW(actor.parameters(),lr=3e-4)
    metrics=[]
    for epoch in range(1,101):
        for ix in torch.randperm(len(x),device=device).split(256):
            loss=(actor((x[ix]-center)/scale)-y[ix]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch in (1,10,25,50,100):
            with torch.no_grad():
                metrics.append(dict(epoch=epoch,train_mse=float((actor((x-center)/scale)-y).square().mean()),
                    holdout_mse=float((actor((vx-center)/scale)-vy).square().mean()),
                    holdout_basis_action_mse=(actor((vx-center)/scale)-vy).square().mean(0).tolist()))
            torch.save(dict(actor=actor.state_dict(),center=center,scale=scale,epoch=epoch,
                            train_grasps=sorted(set(grasps)-holdout),action='physical MPC expanded absolute basis'),
                       args.output/f'bc-{epoch:03}.pt')
    bank=torch.load(ROOT/'runs/rotation-followup-8544338/validation.pt',weights_only=True,map_location=device)
    assert set(bank['grasp'].tolist()) <= set(splits['validation'])
    selected={}
    for idx in (bank['sign']==-1).nonzero().flatten().tolist():
        if bank['first_ticks'][idx]<=440:
            selected.setdefault(int(bank['grasp'][idx]),idx)
    cases=[(i,-a) for i in selected.values() for a in angles]
    lanes=torch.arange(env.n,device=device)
    tips=[env.hand.body_names.index(f'{f}_link_3') for f in ('index','middle','ring','thumb')]
    outcomes=[]
    with torch.no_grad():
        for start in range(0,len(cases),env.n):
            batch=cases[start:start+env.n]
            padded=batch+[batch[-1]]*(env.n-len(batch))
            ids,goals=zip(*padded)
            ids=torch.as_tensor(ids,device=device)
            env.restore_lanes(bank,ids,lanes)
            env.base.copy_(env.targets)
            env.history.copy_(bank['history'][ids])
            goal=target_quaternion(bank['initial_quat'][ids],torch.as_tensor(goals,device=device))
            previous=torch.zeros(env.n,16,device=device)
            dropped=torch.zeros(env.n,dtype=torch.bool,device=device)
            first=torch.zeros_like(lanes)
            dwell=torch.zeros_like(lanes)
            for tick in range(2,161,2):
                state=env.object_state()
                obs=observe(env,tips,previous,state,goal)
                previous=actor((obs-center)/scale)
                for _ in range(2):
                    env.step(previous,track_tactile=False)
                    state=env.object_state()
                    dropped|=(state[:,:3]-bank['origin'][ids]).norm(dim=-1)>=.10
                error=quaternion_error(state[:,3:7],goal)
                aligned=(error<=5)&~dropped
                dwell=torch.where(aligned,dwell+1,0)
                first=torch.where((first==0)&(dwell>=3),tick,first)
            outcomes.extend(dict(grasp=int(bank['grasp'][i]),goal=angle,first_leg_ticks=int(bank['first_ticks'][i]),
                                 terminal=bool(aligned[j]),reach_tick=int(first[j]),dropped=bool(dropped[j]),
                                 terminal_error=float(error[j])) for j,(i,angle) in enumerate(batch))
    report=dict(seed=args.seed,successful_demos=len(records),train_demos=train_count,holdout_demos=valid_count,
                train_grasps=sorted(set(grasps)-holdout),action_holdout_grasps=sorted(holdout),
                metrics=metrics,validation_rollouts=outcomes)
    (args.output/'bc.json').write_text(json.dumps(report,indent=2))
    print(f'BC terminal successes {sum(r["terminal"] for r in outcomes)}/{len(outcomes)}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=4517)
    p.add_argument('--jobs',type=int,nargs='+',required=True)
    args=p.parse_args()
    args.datasets=[Path(f'runs/contact-hierarchy-{job}') for job in args.jobs]
    if any(not (path/'oracle.json').is_file() for path in args.datasets):
        raise FileNotFoundError('An MPC shard is missing its completed report')
    if len(args.datasets)!=8:
        raise RuntimeError(f'Expected eight collection shards, found {len(args.datasets)}')
    args.output.mkdir(parents=True,exist_ok=False)
    app=start_sim()
    try:
        run(args)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)
