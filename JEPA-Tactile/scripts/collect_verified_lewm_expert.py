"""Search for rotations and keep only trajectories verified by continuous replay."""
import argparse
import fcntl
import json
from pathlib import Path

from isaacgym import gymapi
import numpy as np
import torch

from jepa_tactile.reorientation.lewm_vision_task import VisionTask
from jepa_tactile.reorientation.tactile_ppo import goal_quaternion, quaternion_error
from train_tactile_lewm import save

EDGES = np.array([8,30,60,90,120,150,180])


def write_manifest(path, manifest):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(manifest,indent=2)+'\n')
    temporary.replace(path)


def sample_goals(rng, size):
    # Give small angles more opportunities, with explicit support to 180°.
    band = rng.choice(6,size,p=[.26,.24,.20,.14,.10,.06])
    angle = rng.uniform(EDGES[band],EDGES[band+1])
    axis = rng.normal(size=(size,3))
    axis /= np.linalg.norm(axis,axis=1,keepdims=True)
    principal = rng.random(size)<.6
    axis[principal] = np.eye(3)[rng.integers(3,size=principal.sum())]*rng.choice([-1.,1.],(principal.sum(),1))
    return (angle[:,None]*axis).astype('float32')


@torch.no_grad()
def search(task, ids, goals, rng, repeats):
    env = task.env
    count = len(ids)
    group = torch.arange(count)*repeats
    repeat = torch.arange(count).repeat_interleave(repeats)
    repeated_ids = np.repeat(ids,repeats)
    initial = task.restore(repeated_ids,record_tactile=False)[group]
    target = goal_quaternion(initial[:,3:7],torch.from_numpy(goals)/30.)
    start_position = initial[repeat,:3]
    wanted = target[repeat]
    canonical = group
    previous = torch.zeros(count,task.actions)
    kept = torch.ones(count,dtype=torch.bool)
    actions = []
    reanchor_steps = {8,16,20,22,23}
    for t in range(task.decisions):
        prefix_drop = ~kept[repeat]
        if t in reanchor_steps:
            # PhysX solver caches are rebuilt by replaying the selected prefix.
            fresh = task.restore(repeated_ids,record_tactile=False)
            start_position = fresh[:,:3]
            target = goal_quaternion(fresh[group,3:7],torch.from_numpy(goals)/30.)
            wanted = target[repeat]
            prefix_drop = torch.zeros(env.n,dtype=torch.bool)
            for prefix in actions:
                _,lost = task.step(prefix[repeat],start_position,record_tactile=False)
                prefix_drop |= lost
        elif t:
            snapshot = {k:v[canonical] for k,v in env.snapshot().items()}
            env.restore(snapshot,repeat,warmup=0,record_tactile=False)
        variants = rng.uniform(-1,1,(count,repeats,task.actions)).astype('float32')
        n_local = repeats//2
        variants[:,:n_local] = np.clip(previous[:,None].numpy()+.3*variants[:,:n_local],-1,1)
        variants[:,n_local:n_local+repeats//4,4:] = 0
        variants[:,0] = previous.numpy()
        variants[:,1] = 0.
        commands = torch.from_numpy(variants.reshape(-1,task.actions))
        state,drop = task.step(commands,start_position,record_tactile=False)
        error = quaternion_error(state[:,3:7],wanted)
        cost = error + 300.*(prefix_drop|drop).float()
        cost += 30.*((state[:,:3]-start_position).norm(dim=1)-.03).clamp_min(0)
        # Prefer stable endpoints and smaller command changes when costs tie.
        cost += .35*state[:,10:13].norm(dim=1) + .5*(commands-previous[repeat]).square().mean(1)
        chosen = cost.reshape(count,repeats).argmin(1)
        canonical = group+chosen
        kept = ~(prefix_drop|drop)[canonical]
        previous = commands[canonical]
        actions.append(previous)
    final = error[canonical]
    success = kept & (final<=5.)
    sequence = torch.stack(actions,1)
    return [(int(ids[i]),goals[i].copy(),sequence[i],float(final[i]))
            for i in success.nonzero().flatten().tolist()]


@torch.no_grad()
def verify(task, attempts, limit):
    count = len(attempts)
    ids,goals,commands,oracle_errors = zip(*attempts)
    initial = task.restore(np.resize(ids,task.env.n))
    goals = torch.from_numpy(np.asarray(goals,np.float32))
    target = goal_quaternion(initial[:count,3:7],goals/30.)
    alive = torch.ones(count,dtype=torch.bool)
    poses, forces, states = [], [], []
    command = torch.stack(commands)
    padded = torch.arange(task.env.n)%count
    state = initial
    for t in range(task.decisions+1):
        poses.append(task.rgb.observed_poses()[:count].cpu())
        forces.append(task.env.last_force[:count].clone())
        states.append(state[:count])
        if t<task.decisions:
            state,lost = task.step(command[padded,t],initial[:,:3])
            alive &= ~lost[:count]
    error = quaternion_error(state[:count,3:7],target)
    all_pass = (alive & (error<=5.)).nonzero().flatten()
    diagnostics = dict(replayed=count,passed=len(all_pass),dropped=int((~alive).sum()),
                       mean_replay_error=float(error.mean()))
    ok = all_pass[:limit]
    if not len(ok):
        return None,diagnostics
    pose = torch.stack(poses,1)[ok].to(task.device)
    rgb = task.rgb.render(pose.flatten(0,1)).unflatten(0,(len(ok),task.decisions+1)).cpu()
    goal_rgb = task.rgb.goal(initial[ok].to(task.device),target[ok].to(task.device)).cpu()
    rows = dict(rgb=rgb,tactile=torch.stack(forces,1)[ok],actions=command[ok],goal=goal_rgb,
                state=torch.stack(states,1)[ok],grasp_id=[ids[i] for i in ok.tolist()],goals_deg=goals[ok],
                final_error_deg=error[ok],branch_error_deg=torch.tensor(oracle_errors)[ok],
                retained=torch.ones(len(ok),task.decisions+1,dtype=torch.bool),
                anchor=torch.ones(len(ok),task.decisions,dtype=torch.bool))
    return rows,diagnostics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',type=Path,default=Path('runs/gym-equivalent-v1'))
    p.add_argument('--target',type=int,default=3000)
    p.add_argument('--envs',type=int,default=384)
    p.add_argument('--candidates',type=int,default=24)
    p.add_argument('--max-batches',type=int,default=1600)
    p.add_argument('--seed',type=int,default=31127)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--backfill',action='store_true',
                   help='Collect on a shared allocation until the dedicated worker takes over.')
    a = p.parse_args()
    if a.target<1 or a.candidates<8 or a.envs<a.candidates or a.envs%a.candidates or a.max_batches<1:
        p.error('Require positive budgets and an environment count divisible by the candidate count')
    # Independent Slurm steps can cover the same worker serially. Only the
    # lock owner opens its simulator or writes to its manifest and shard files.
    lock_path = a.out.with_name(a.out.name+'.backfill.lock')
    handoff = a.out.with_name(a.out.name+'.dedicated')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    shared = a.out.with_name(a.out.name+'.shared')
    if not a.backfill:
        handoff.touch()
    with lock_path.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if a.backfill:
            if handoff.exists():
                return
            if not a.out.exists() or a.resume:
                shared.touch()
        if shared.exists():
            a.resume = (a.out/'manifest.json').is_file()
        collect(a,handoff if a.backfill else None,shared.exists())


def collect(a,handoff,shared):
    manifest_path = a.out/'manifest.json'
    saved = json.loads(manifest_path.read_text()) if a.resume else None
    if saved:
        if (saved['target'],saved['seed'],saved['candidates']) != (a.target,a.seed,a.candidates):
            raise ValueError('Collector target, seed or candidate count differs from the saved worker')
        if 'envs' in saved and saved['envs'] != a.envs:
            raise ValueError('Environment count differs from the saved worker')
    if saved and saved['complete']:
        print('All requested expert demonstrations are already verified',flush=True)
        return
    a.out.mkdir(parents=True,exist_ok=a.resume or shared)
    torch.set_num_threads(2)
    task = VisionTask(a.envs,a.source,batch_substeps=True)
    entries, pending = [], []
    accepted, replayed, branch_pass = 0,0,0
    angles = np.zeros(6,dtype=int)
    manifest = dict(bank_sha256=task.bank_hash,decisions=task.decisions,hold=task.hold,
                    actions=task.actions,mpc_labels=True,entries=entries,seed=a.seed,envs=a.envs,
                    target=a.target,candidates=a.candidates,verification='uninterrupted commanded replay',
                    search_prefix_replay_decisions=[8,16,20,22,23],
                    physics_dt=task.env.cfg['physics_dt'],simulate_calls_per_tick=task.env.sim_calls_per_tick,
                    angle_edges_deg=EDGES.tolist(),complete=False)
    n = a.envs//a.candidates
    first = 1
    if saved:
        for key in ('bank_sha256','decisions','hold','actions','angle_edges_deg'):
            assert saved[key]==manifest[key]
        accepted,replayed,branch_pass = (saved[key] for key in ('accepted','replayed','branch_successes'))
        entries.extend(saved['entries'])
        angles = np.asarray(saved['angle_counts'],dtype=int)
        first = saved['attempted']//n+1
    rng = np.random.default_rng(a.seed if first==1 else np.random.SeedSequence([a.seed,first]))
    if saved and 'numpy_rng' in saved:
        rng.bit_generator.state = saved['numpy_rng']
    last = a.max_batches+first-1
    try:
        for batch in range(first,last+1):
            goals = sample_goals(rng,n)
            ids = rng.choice(task.groups['train'],size=n)
            candidates = search(task,ids,goals,rng,a.candidates)
            pending.extend(candidates)
            branch_pass += len(candidates)
            # Smaller early shards let LeWM get started while the remaining
            # search runs on its own allocation.
            flush = min(a.envs,32 if accepted<128 else 160)
            # Near the quota, verify the pending commands as soon as their
            # observed pass rate predicts enough successes for the last shard.
            if accepted and replayed:
                needed = int(np.ceil((a.target-accepted) * replayed / accepted))
                flush = min(flush,needed)
            if len(pending)<flush and not (batch%24==0 or batch==last):
                continue
            if not pending:
                continue
            rows,info = verify(task,pending,a.target-accepted)
            replayed += info['replayed']
            pending.clear()
            if rows is not None:
                number = len(rows['grasp_id'])
                path = a.out/f'expert-{len(entries):04d}.pt'
                save(rows,path)
                entries.append(dict(path=path.name,split='train',search=True,verified=True,episodes=number))
                accepted += number
                theta = rows['goals_deg'].norm(dim=1).numpy()
                angles += np.bincount(np.searchsorted(EDGES[1:-1],theta),minlength=len(angles))
            manifest.update(accepted=accepted,attempted=batch*n,branch_successes=branch_pass,
                            replayed=replayed,angle_counts=angles.tolist(),complete=accepted>=a.target)
            manifest['numpy_rng'] = rng.bit_generator.state
            write_manifest(manifest_path,manifest)
            print(json.dumps(dict({k:v for k,v in manifest.items() if k not in ('entries','replayed','numpy_rng')},**info,total_replayed=replayed)),flush=True)
            if manifest['complete']:
                break
            if handoff is not None and handoff.exists():
                print('Dedicated allocation requested handoff at a published shard',flush=True)
                return
    finally:
        task.close()
    if accepted<a.target:
        raise RuntimeError(f'Collection budget exhausted at {accepted}/{a.target} verified trajectories')


if __name__=='__main__':
    main()
