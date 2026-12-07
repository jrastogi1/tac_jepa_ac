"""Train a privileged PPO rotation skill and compare direct and staged execution."""
import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--envs', type=int, default=512)
    p.add_argument('--iterations', type=int, default=2400)
    p.add_argument('--evaluate-every', type=int, default=100)
    p.add_argument('--rollout', type=int, default=32)
    p.add_argument('--minibatch', type=int, default=2048)
    p.add_argument('--eval-ticks', type=int, choices=(300,450,600), default=600)
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--seed', type=int, default=2501)
    p.add_argument('--retention',action='store_true',help='Keep training after first reach and reward holding within 5 degrees')
    p.add_argument('--handoffs',type=Path,help='Train on saved post-90 states and evaluate disjoint validation handoffs')
    p.add_argument('--monolithic-control',action='store_true',
                   help='Train the same hard goals from original resets and evaluate the same handoffs')
    p.add_argument('--resume', type=Path)
    a = p.parse_args()
    if a.monolithic_control and not a.handoffs:
        p.error('The matched comparison requires the held-out handoff file')
    if a.retention and a.handoffs:
        p.error('Choose retention or continuation training')
    if (a.retention or a.handoffs) and not a.resume:
        p.error('Follow-up training requires the qualified checkpoint')
    if min(a.envs,a.iterations,a.evaluate_every,a.rollout,a.minibatch,a.repeats) <= 0:
        p.error('Use positive rollout, evaluation and training budgets')
    return a


def train(a):
    import torch
    from torch import distributed as dist
    from jepa_tactile.reorientation.env import ReorientationEnv
    from jepa_tactile.reorientation.poise import Policy, ppo_update
    from jepa_tactile.reorientation.rotation_skill import STAGES, gate, observe as observe_state, reward, sample_goals, target_quaternion
    from jepa_tactile.reorientation.tactile_ppo import quaternion_error, relative_rotvec

    rank, workers = int(os.environ.get('RANK',0)), int(os.environ.get('WORLD_SIZE',1))
    primary = rank == 0
    dev = 'cuda:0'
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.manual_seed(a.seed)
    if workers > 1:
        dist.init_process_group('nccl',timeout=timedelta(minutes=15))
    rng = torch.Generator(device=dev).manual_seed(a.seed+1+104729*rank)
    torch.cuda.manual_seed(a.seed+104729*rank)
    start = time.monotonic()
    env = ReorientationEnv(a.envs)
    lanes = torch.arange(a.envs,device=dev)
    fingertip = [env.hand.body_names.index(f'{finger}_link_3') for finger in ('index','middle','ring','thumb')]
    main = torch.load(ROOT/'runs/reorientation-bootstrap-v2/stable-grasps.pt',map_location=dev,weights_only=True)
    extra = torch.load(ROOT/'runs/mpc-scaffold-grasps-8485189/stable-grasps.pt',map_location=dev,weights_only=True)
    splits = json.loads((ROOT/'runs/reorientation-progress-v1/protocol.json').read_text())['grasp_groups']
    assert all(set(splits['train']).isdisjoint(splits[s]) for s in ('validation','test'))
    ids_train = torch.tensor(splits['train']+list(range(len(main['base']),len(main['base'])+len(extra['base']))),device=dev)
    base_bank = {k:torch.cat((v,extra[k])) for k,v in main.items()}
    bank = base_bank
    cache_count = 0
    handoffs = {}
    if a.handoffs:
        for split,allowed in (('train',ids_train.tolist()),('validation',splits['validation'])):
            handoffs[split] = torch.load(a.handoffs/f'{split}.pt',map_location=dev,weights_only=True)
            if not set(handoffs[split]['grasp'].tolist()).issubset(allowed):
                raise ValueError(f'Invalid grasp split for {split} handoffs')
        route = {sign:(handoffs['train']['sign']==sign).nonzero().flatten() for sign in (-1,1)}
        if not all(len(ids) for ids in route.values()):
            raise ValueError('Both first-leg routes must supply training states')
    stage, completed = 0, 0
    goal = torch.zeros(a.envs,4,device=dev)
    start_pos = torch.zeros(a.envs,3,device=dev)
    count = torch.zeros(a.envs,device=dev,dtype=torch.long)
    deadline, streak = count.clone(),count.clone()
    verified_once = torch.zeros(a.envs,device=dev,dtype=torch.bool)
    last_command = torch.zeros(a.envs,16,device=dev)

    def log(name, **row):
        if primary:
            line = json.dumps(dict(seconds=round(time.monotonic()-start,2),**row),allow_nan=False)
            with (a.output/f'{name}.jsonl').open('a') as f:
                f.write(line+'\n')
            print(name,line,flush=True)

    def observe(state,target):
        return observe_state(env,fingertip,last_command,state,target)

    @torch.no_grad()
    def reset(which, source=None, angles=None, settle=False, cohort=None):
        if a.handoffs and not a.monolithic_control and source is None:
            cohort = 'train'
            first = route[-1][torch.randint(len(route[-1]),(len(which),),device=dev,generator=rng)]
            second = route[1][torch.randint(len(route[1]),(len(which),),device=dev,generator=rng)]
            signs = torch.rand(len(which),device=dev,generator=rng)<.5
            source = torch.where(signs,first,second)
            final = torch.where(torch.rand(len(which),device=dev,generator=rng)<.5,150.,180.)
            angles = final*handoffs[cohort]['sign'][source]
        if cohort is not None:
            source_bank = handoffs[cohort]
            env.restore_lanes(source_bank,source,which)
            state = env.object_state()
            start_pos[which] = source_bank['origin'][source]
            goal[which] = target_quaternion(source_bank['initial_quat'][source],angles)
            deadline[which] = a.eval_ticks//2
            last_command[which] = source_bank['previous'][source]
        else:
            training_reset = source is None
            near_goal = None
            if training_reset:
                source = ids_train[torch.randint(len(ids_train),(len(which),),device=dev,generator=rng)]
                if cache_count and not a.monolithic_control:
                    cached = len(base_bank['base'])+torch.randint(cache_count,(len(which),),device=dev,generator=rng)
                    near_goal = torch.rand(len(which),device=dev,generator=rng)<.25
                    source = torch.where(near_goal,cached,source)
            env.restore_lanes(bank,source,which)
            if settle:
                for _ in range(10):
                    env.command(env.targets,track_tactile=False)
            state = env.object_state()
            start_pos[which] = state[which,:3]
            if angles is None:
                angles = sample_goals(len(which),stage,rng,dev)
                if a.monolithic_control:
                    sign = torch.where(torch.rand(len(which),device=dev,generator=rng)<.5,-1.,1.)
                    magnitude = torch.where(torch.rand(len(which),device=dev,generator=rng)<.5,150.,180.)
                    angles = sign*magnitude
                if a.retention and near_goal is not None:
                    offsets = torch.rand(len(which),device=dev,generator=rng)*9+3
                    angles = torch.where(near_goal,offsets*angles.sign(),angles)
                deadline[which] = a.eval_ticks//2 if a.retention or a.monolithic_control else torch.randint(
                    150,301,(len(which),),device=dev,generator=rng)
            goal[which] = target_quaternion(state[which,3:7],angles)
            last_command[which] = 0
        count[which],streak[which],verified_once[which] = 0,0,False
        return state

    @torch.no_grad()
    def advance(action):
        last_command.copy_(action)
        target = env.targets + .20*action
        dropped = torch.zeros(a.envs,dtype=torch.bool,device=dev)
        for _ in range(2):
            env.command(target,track_tactile=False)
            state = env.object_state()
            dropped |= (state[:,:3]-start_pos).norm(dim=-1)>=env.cfg['drop_distance']
        return state,dropped

    state = reset(lanes,settle=True)
    initial_obs = observe(state,goal)
    # This shared PPO utility takes a separate critic tensor. Both networks receive only
    # the same explicit simulator state here.
    policy = Policy(initial_obs.shape[-1],0).to(dev)
    with torch.no_grad():
        policy.log_std.fill_(math.log(.35))
        if workers > 1:
            for p in policy.parameters():
                dist.broadcast(p,src=0)
    opt = torch.optim.AdamW(policy.parameters(),lr=1e-4)
    archive = a.output/'skill-90.pt'
    preserve = None

    def load_payload(path):
        return torch.load(path,map_location=dev,weights_only=True)

    def activate_cache(path):
        nonlocal bank,cache_count
        if path.exists():
            cache = load_payload(path)
            cache_count = len(cache['base'])
            bank = {key:torch.cat((v,cache[key])) for key,v in base_bank.items()}
        else:
            bank,cache_count = base_bank,0

    if a.resume:
        previous = load_payload(a.resume)
        policy.load_state_dict(previous['policy'])
        opt.load_state_dict(previous['optimizer'])
        stage,completed = previous['stage'],previous['iteration']
        cache = a.resume.parent/'stable-rotation-bank.pt'
        activate_cache(cache)
        if primary and cache.exists():
            (a.output/cache.name).write_bytes(cache.read_bytes())
        old = a.resume.parent/archive.name
        if old.exists():
            preserve = load_payload(old)
            if primary:
                (a.output/archive.name).write_bytes(old.read_bytes())

    def save(name,iteration):
        if primary:
            dest = a.output/name
            torch.save(dict(policy=policy.state_dict(),optimizer=opt.state_dict(),
                            stage=stage,iteration=iteration),dest.with_suffix('.tmp'))
            dest.with_suffix('.tmp').replace(dest)

    @torch.no_grad()
    def evaluate(iteration,hierarchy=False):
        fixture = [(gid,angle) for angle in (-150,-120,-90,-60,-30,-15,15,30,60,90,120,150,180)
                   for gid in splits['validation'] for _ in range(a.repeats)]
        if a.handoffs:
            fixture = [(i,int(sign)*angle) for i,sign in enumerate(handoffs['validation']['sign'].tolist())
                       for angle in (150,180)]
        frozen = None
        if hierarchy:
            frozen = Policy(initial_obs.shape[-1],0).to(dev)
            frozen.load_state_dict(preserve['policy'])
        rows = []
        horizons = (50,160,a.eval_ticks)
        for start_index in range(0,len(fixture),a.envs):
            cases = fixture[start_index:start_index+a.envs]
            ids,angles = zip(*(cases+[cases[-1]]*(a.envs-len(cases))))
            angles = torch.tensor(angles,device=dev,dtype=torch.float32)
            state = reset(lanes,torch.tensor(ids,device=dev),angles,settle=not a.handoffs,
                          cohort='validation' if a.handoffs else None)
            intermediate = target_quaternion(state[:,3:7],angles.sign()*90)
            first_leg = (angles.abs()>90) & hierarchy
            dropped = torch.zeros(a.envs,device=dev,dtype=torch.bool)
            reaches = torch.zeros((2,a.envs),device=dev,dtype=torch.bool)
            dwell = torch.zeros_like(count)
            metrics = []
            for tick in range(2,a.eval_ticks+1,2):
                move = policy.actor(observe(state,goal)).tanh()
                if hierarchy:
                    leg_move = frozen.actor(observe(state,intermediate)).tanh()
                    use_skill = first_leg | (angles.abs()==90)
                    move = torch.where(use_skill[:,None],leg_move,move)
                state,drop = advance(move)
                dropped |= drop
                error = quaternion_error(state[:,3:7],goal)
                if hierarchy:
                    first_leg &= quaternion_error(state[:,3:7],intermediate)>10
                dwell = torch.where((error<=5)&~dropped,dwell+1,0)
                reaches[0] |= (error<=10)&~dropped
                reaches[1] |= dwell>=3
                if tick in horizons:
                    metrics.append(torch.stack((error,dropped,reaches[0],reaches[1],
                                                (error<=5)&~dropped),dim=-1)[:len(cases)].cpu().tolist())
            for i,(grasp,angle) in enumerate(cases):
                trace = {str(t):dict(error=m[i][0],drop=bool(m[i][1]),reach10=bool(m[i][2]),
                                      reach5=bool(m[i][3]),terminal5=bool(m[i][4])) for t,m in zip(horizons,metrics)}
                row = dict(grasp=grasp,angle=angle,horizons=trace,**trace[str(a.eval_ticks)])
                if a.handoffs:
                    row.update(handoff=grasp,grasp=int(handoffs['validation']['grasp'][grasp]),
                               sign=int(handoffs['validation']['sign'][grasp]))
                rows.append(row)
        summary = {str(t):{field:sum(row['horizons'][str(t)][field] for row in rows)
                   for field in ('drop','reach10','reach5','terminal5')} for t in horizons}
        if a.handoffs:
            hardest = [r['reach5'] for r in rows if abs(r['angle'])==180]
            passed,worst = False,sum(hardest)/len(hardest)
        else:
            passed,worst = gate(stage,rows)
        tag = 'hierarchy' if hierarchy else 'direct'
        (a.output/f'eval-{iteration:05}-{tag}.json').write_text(json.dumps(dict(rows=rows,summary=summary)))
        log('evaluation',iteration=iteration,mode=tag,frontier=STAGES[stage],episodes=len(rows),
            worst_frontier_reach=worst,promotion=passed,horizons=summary,
            per_angle={str(angle):{key:sum(r[key] for r in rows if r['angle']==angle)
                        for key in ('reach5','terminal5','drop')} for angle in sorted({r['angle'] for r in rows})})
        if a.retention:
            terminal90 = [sum(r['terminal5'] for r in rows if r['angle']==angle) for angle in (-90,90)]
            worst = min(terminal90)/max(1, len(splits['validation'])*a.repeats)
        return passed,worst,summary[str(a.eval_ticks)]['terminal5' if a.retention else 'reach5']

    @torch.no_grad()
    def harvest(angle):
        """On training grasps, retain endpoints that survive 30 further physical ticks."""
        source = ids_train[torch.randint(len(ids_train),(a.envs,),device=dev,generator=rng)]
        angles = torch.where(lanes%2==0,float(angle),-float(angle))
        state = reset(lanes,source,angles,settle=True)
        crossed = torch.zeros(a.envs,dtype=torch.bool,device=dev)
        dropped = crossed.clone()
        settled = torch.ones_like(crossed)
        started = state[:,:7].clone()
        ticks = torch.zeros_like(count)
        observations,commands,interacting = [],[],[]
        for _ in range(a.eval_ticks//2):
            inputs = observe(state,goal)
            command = policy.actor(inputs).tanh()
            active = ~crossed & ~dropped
            observations.append(inputs)
            commands.append(command)
            interacting.append(active)
            state,popped = advance(torch.where(active[:,None],command,0.))
            dropped |= popped
            fresh = ~crossed & ~dropped & (quaternion_error(state[:,3:7],goal)<=5)
            started = torch.where(fresh[:,None],state[:,:7],started)
            crossed |= fresh
            ticks += crossed
            drift = ((state[:,:3]-started[:,:3]).norm(dim=-1)>.015) | (quaternion_error(state[:,3:7],started[:,3:7])>8)
            settled &= ~crossed | ~drift
        stable = crossed & ~dropped & settled & (ticks>=16) & (state[:,10:13].norm(dim=-1)<.5)
        # Capture only physical states from training lanes. The zero-command hold above
        # keeps the attained targets in place during the stability check.
        stable &= env.score_state()['contacts'] >= 2
        if stable.any():
            snap = {key:v[stable].cpu() for key,v in env.snapshot().items()}
            snap['history'].zero_()
            path = a.output/'stable-rotation-bank.pt'
            if path.exists():
                old = torch.load(path,weights_only=True)
                snap = {k:torch.cat((old[k],v))[-2048:] for k,v in snap.items()}
            torch.save(snap,path.with_suffix('.tmp'))
            path.with_suffix('.tmp').replace(path)
        if angle == 90:
            keep = torch.stack(interacting) & crossed[None] & ~dropped[None]
            obs90 = torch.stack(observations)[keep].cpu()
            act90 = torch.stack(commands)[keep].cpu()
            torch.save(dict(policy=policy.state_dict(),obs=obs90,commands=act90),archive.with_suffix('.tmp'))
            archive.with_suffix('.tmp').replace(archive)
        log('training',phase='training_grasp_harvest',angle=angle,reached=int(crossed.sum()),stable=int(stable.sum()))

    def sync():
        if workers > 1:
            dist.barrier()

    def verify():
        if workers > 1:
            command = torch.cat([p.detach().flatten() for p in policy.parameters()])
            selected = command.clone()
            dist.broadcast(selected,src=0)
            discrepancy = (selected-command).abs().max()
            dist.all_reduce(discrepancy,op=dist.ReduceOp.MAX)
            if discrepancy > 1e-6:
                raise ValueError('PPO workers disagree on policy weights')
            log('training',phase='worker_sync',workers=workers,max_difference=float(discrepancy))

    sync()
    if primary and (a.retention or a.handoffs):
        evaluate(completed)
    sync()
    state = reset(lanes,settle=True)
    old_degrees = STAGES[stage]
    log('training',phase='start',workers=workers,environments=a.envs*workers,frontier=old_degrees)
    best_score = (-1.,-1)
    for iteration in range(completed+1,a.iterations+1):
        history = [[] for _ in range(7)]
        totals = torch.zeros(4,device=dev)
        with torch.no_grad():
            for _ in range(a.rollout):
                obs = observe(state,goal)
                empty = obs[:,:0]
                distribution = policy.distribution(obs)
                raw = distribution.sample()
                logp = distribution.log_prob(raw).sum(-1)
                value = policy.value(obs,empty)
                before = quaternion_error(state[:,3:7],goal)
                state,dropped = advance(raw.tanh())
                after = quaternion_error(state[:,3:7],goal)
                streak = torch.where((after<=8)&~dropped,streak+1,0)
                reached = (streak>=3)&~verified_once
                verified_once |= reached
                count += 1
                done = dropped|(count>=deadline)
                if not a.retention:
                    done |= reached
                score = reward(before,after,reached,dropped)
                if a.retention:
                    score += .35*((after<=5)&~dropped)
                totals += torch.stack((score.sum(),reached.sum(),dropped.sum(),done.sum()))
                for column,x in zip(history,(obs,empty,raw,logp,value,score,done)):
                    column.append(x)
                restart = done.nonzero().flatten()
                if len(restart):
                    state = reset(restart)
            obs = observe(state,goal)
            tail = policy.value(obs,obs[:,:0])
        demos = None
        if not (a.retention or a.handoffs) and preserve is not None and len(preserve['obs']):
            obs90,act90 = preserve['obs'],preserve['commands']
            demos = (obs90,act90,torch.ones(len(obs90),device=dev))
        loss = ppo_update(policy,opt,[torch.stack(v) for v in history],tail,4,a.minibatch,
                          demos=demos,anchor=.5,target_kl=.02)
        if not all(map(math.isfinite,loss)):
            raise ValueError('Nonfinite PPO update')
        if iteration == completed+1:
            verify()
        if workers>1:
            dist.all_reduce(totals)
        if iteration==completed+1 or iteration%5==0:
            log('training',iteration=iteration,frontier=STAGES[stage],reward=float(totals[0])/(a.envs*workers*a.rollout),
                reached=int(totals[1]),drops=int(totals[2]),episodes=int(totals[3]),loss=loss,
                decisions=(iteration-completed)*a.envs*workers*a.rollout)
        if iteration%a.evaluate_every != 0 and iteration != a.iterations:
            continue
        promoted = torch.zeros(1,device=dev,dtype=torch.int64)
        if primary:
            passed,worst,pooled = evaluate(iteration)
            if (worst,pooled)>best_score:
                best_score = (worst,pooled)
                save('best.pt',iteration)
            if preserve is not None and not (a.retention or a.handoffs):
                evaluate(iteration,hierarchy=True)
            if passed and stage+1<len(STAGES) and not (a.retention or a.handoffs):
                save(f'qualified-{STAGES[stage]}.pt',iteration)
                harvest(STAGES[stage])
                promoted.fill_(1)
        if workers>1:
            dist.broadcast(promoted,src=0)
        if promoted.item():
            stage += 1
            best_score = (-1.,-1)
            activate_cache(a.output/'stable-rotation-bank.pt')
            preserve = load_payload(archive) if archive.exists() else None
            log('training',phase='promoted',iteration=iteration,frontier=STAGES[stage],verified_restarts=cache_count)
        save('latest.pt',iteration)
        sync()
        state = reset(lanes,settle=True)
    if primary:
        (a.output/'completion.json').write_text(json.dumps(dict(iteration=a.iterations,frontier=STAGES[stage],
            skill90=archive.exists()),indent=2))
    if workers>1:
        dist.destroy_process_group()


if __name__ == '__main__':
    args = arguments()
    if int(os.environ.get('RANK',0)) == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output/'settings.json').write_text(json.dumps(vars(args),default=str,indent=2))
        for source in (Path(__file__),ROOT/'jepa_tactile/reorientation/rotation_skill.py'):
            (args.output/source.name).write_bytes(source.read_bytes())
    from isaacsim import SimulationApp
    app = SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},
                        experience=str(ROOT/'configs/physics-headless.kit'))
    try:
        train(args)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)
