"""DAgger with a frozen R87 teacher and common learner-driven Allegro trajectories."""
import argparse
from collections import deque
import json
import math
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/tactile_motion_tracking'))
from common_motion import R87, atomic, launch, multiply, sim
from dagger import actor_input
from models import load_student
from sensor import Contact
from scripts.relative_touch.policy import distill_loss, load_policy, reconfigure, rotation_columns


def new_requests(n, rng, device, wide=False):
    # Uniform solid angle in the training belt. Goals are generated without a sensor reading.
    azimuth, vertical, magnitude, kind = torch.rand(4, n, generator=rng, device=device)
    z = (2 * vertical - 1) if wide else (1.6 * vertical - .8)
    radius = (1-z.square()).sqrt()
    axis = torch.stack((radius*(2*math.pi*azimuth).cos(), radius*(2*math.pi*azimuth).sin(), z), -1)
    angle = math.radians(175) * magnitude
    # Include short endpoints and the stationary command in addition to the broad sweep.
    angle = torch.where(kind < .04, 0., torch.where(kind < .24, angle/8, angle))
    if wide:
        angle = torch.where(kind>.85, torch.pi, angle*(180/175))
    half = angle[:, None]/2
    return torch.cat((half.cos(), axis*half.sin()), -1)


def masked_sequence(net, x, h, resets, extra=None):
    # Run recurrently across valid intervals, resetting only affected lanes at boundaries.
    breaks = torch.where(resets.any(-1))[0].tolist()
    begin = 0
    parts = []
    for end in [*breaks, len(resets)]:
        if begin < end:
            state, h = net.latent(*(v[begin:end] for v in x), h,
                                  extra=None if extra is None else extra[begin:end])
            parts.append(state)
        if end < len(resets):
            h = h.masked_fill(resets[end][None, :, None], 0.)
        begin = end
    return torch.cat(parts)


def run(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed+66291)
    matrix = json.loads(args.models.read_text()) if args.models else None
    names = list(matrix) if matrix else args.arms
    directory = args.output/f'seed-{args.seed}'
    directory.mkdir(parents=True, exist_ok=True)
    if (directory/'complete.json').exists() or (directory/'training.jsonl').exists():
        raise FileExistsError(f'Choose an unused output directory: {directory}')
    teacher, _ = load_student(R87, 'cuda:0')
    teacher.requires_grad_(False)
    env, vec = sim(args.envs, 713002+args.seed, True, 600)
    env.excursion_limit = .1
    physical_grasps=None
    if args.grasp_bank:
        from scripts.tactile_goal_control.remaining.grasp import HOLD, install_bank, ready
        physical_grasps=install_bank(env,args.grasp_bank,args.seed)
    sensors = Contact(env, {'F1', 'F6'})
    device, n = env.device, args.envs
    rng = torch.Generator(device=device).manual_seed(args.seed+41897)
    models, opts, sources = {}, {}, {}
    for name in names:
        spec = matrix[name] if matrix else None
        path = args.initialize/f'seed-{args.seed}'/f'{name}.pt'
        if spec:
            path = Path(spec["checkpoint"])
        model = (reconfigure(path,spec["interface"],device,args.seed+801)
                 if spec and "interface" in spec else load_policy(path, device)).train()
        if model.interface in ('frozen','adapter-only','adapter-encoder','res05','res10','res20'):
            for student_w,teacher_w in zip(model.motor.parameters(),teacher.motor.parameters(),strict=True):
                torch.testing.assert_close(student_w,teacher_w,rtol=0,atol=0)
                assert not student_w.requires_grad
        models[name] = model
        if args.models:
            parameters = [{"params":[p for key,p in model.named_parameters() if p.requires_grad
                                      and not key.startswith("motor.")],"lr":args.lr},
                          {"params":[p for p in model.motor.parameters() if p.requires_grad],"lr":args.motor_lr}]
            opts[name] = torch.optim.AdamW(parameters,weight_decay=1e-5)
        else:
            opts[name] = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.lr)
        sources[name] = str(path)
    manifest = dict(seed=args.seed,envs=n,chunk=args.chunk,rounds=args.rounds,learning_rate=args.lr,
                    minibatch_lanes=args.batch, current_passes=2, replay_passes=1, replay_depth=3,
                    arms=names,sources=sources,teacher=str(R87),ticks=600,excursion_m=.1,
                    train_max_abs_axis_z=1. if args.wide else .8,train_max_angle_deg=180 if args.wide else 175,
                    teacher_schedule=bool(args.teacher_schedule),objective=args.objective,
                    independent=args.independent,grasp_bank=str(args.grasp_bank),
                    driver=('all commands from assigned learner' if args.independent else
                            'round-dependent teacher mixture' if args.teacher_schedule else
                            'uniform arm per reset and stochastic teacher prefix'),
                    grasp_reconstruction_ticks=HOLD if physical_grasps is not None else 0,
                    sensors='local F6, previous issued command, public relative quaternion, elapsed time')
    atomic(directory/'manifest.json',manifest)
    for name,model in models.items():
        checkpoint = directory/f"{name}-round-0.pt"
        temporary = checkpoint.with_suffix(".pending")
        torch.save(dict(model=model.state_dict(),model_config=model.config(),arm=name,seed=args.seed),temporary)
        temporary.replace(checkpoint)
    vec.reset()
    reset = torch.ones(n,device=device,dtype=torch.bool)
    elapsed = torch.zeros(n,1,device=device)
    previous = torch.zeros(n,16,device=device)
    q = new_requests(n,rng,device,args.wide)
    teacher_h = teacher.initial(n,device)
    h = {name:torch.zeros((1,n,model.memory.hidden_size),device=device) for name,model in models.items()}
    driver = torch.zeros(n,device=device,dtype=torch.long)
    teacher_prefix = torch.zeros(n,device=device,dtype=torch.long)
    steps = torch.zeros_like(driver)
    replay = deque(maxlen=3)
    started = time.monotonic()
    queries = teacher_steps = learner_steps = resets = 0
    held_steps=validated_resets=0
    hold_target=previous.clone()

    needs_extra=any(model.information is not None for model in models.values())

    def collect(iteration):
        nonlocal q, previous, reset, steps, teacher_h, h, elapsed, resets, teacher_steps, learner_steps, queries
        nonlocal held_steps, validated_resets
        initial = {k:v.detach().clone() for k,v in h.items()}
        rows = []
        for _ in range(args.chunk):
            ids = torch.where(reset)[0]
            if len(ids):
                resets += len(ids)
                q[ids] = new_requests(len(ids),rng,device,args.wide)
                # Privileged reset orientation is used only to configure the environment goal.
                env.goal_rot[ids] = multiply(q[ids], env.calibrated[ids])
                env.fixed[ids] = True
                steps[ids] = 0
                previous[ids] = (env.restored_command[ids] if physical_grasps is not None else 0)
                if physical_grasps is not None:
                    lo,hi=env.hand_dof_lower_limits[ids],env.hand_dof_upper_limits[ids]
                    hold_target[ids]=(2*(env.cur_targets[ids]-lo)/(hi-lo)-1).clamp(-1,1)
                teacher_h[:,ids] = 0
                for value in h.values():
                    value[:,ids] = 0
                driver[ids] = torch.randint(len(names),(len(ids),),generator=rng,device=device)
                draw = torch.rand(len(ids),generator=rng,device=device)
                prefix = torch.randint(1,121,(len(ids),),generator=rng,device=device)
                teacher_prefix[ids] = torch.where(draw<.5,0,torch.where(draw<.85,prefix,600))
            elapsed = steps[:,None].float()/600
            contact = sensors.sample()
            settling=torch.zeros(n,device=device,dtype=torch.bool)
            if physical_grasps is not None:
                settling=steps<HOLD
                elapsed=(steps-HOLD).clamp_min(0)[:,None].float()/600
                release=steps==HOLD
                if release.any():
                    strict=physical_grasps["strict"][env.restored_index] if "strict" in physical_grasps else torch.ones_like(release)
                    validated=torch.where(strict,ready(env,contact["F6"]),ready(env,contact["F6"],2,.3,.012))
                    validated_resets+=int((release&validated).sum())
                    env.calibrated[release]=env.object_rot[release]
                    env.goal_rot[release]=multiply(q[release],env.calibrated[release])
                    teacher_h[:,release]=0
                    for value in h.values():
                        value[:,release]=0
            for key in ('F1','F6'):
                if args.grasp_bank is None:
                    contact[key][reset] = 0
            priv = vec.get_observations()['policy']
            teacher_x = actor_input(priv,env.calibrated,contact,'F1','O2')
            outputs,teacher_h = teacher.sequence(teacher_x[None],teacher_h)
            target,_,teacher_state = outputs
            x = (contact['F6'][None],previous[None],q[None],elapsed[None])
            diagnostic = torch.cat((priv[:,:32],rotation_columns(priv[:,52:56])),dim=-1) if needs_extra else None
            actions = []
            for name,model in models.items():
                action,h[name] = model(*x,h[name],extra=diagnostic[None] if diagnostic is not None else None)
                actions.append(action[0])
            if args.independent:
                use_teacher = torch.zeros(n,device=device,dtype=torch.bool)
            elif args.teacher_schedule:
                progress = (iteration-1)/args.rounds
                probability = .5 if progress<.25 else .25 if progress<.5 else .1 if progress<.75 else 0.
                use_teacher = torch.rand(n,device=device,generator=rng)<probability
            else:
                use_teacher = steps < teacher_prefix
            action = torch.stack(actions)[driver,torch.arange(n,device=device)]
            action = torch.where(use_teacher[:,None],target[0], action).clamp(-1,1)
            action=torch.where(settling[:,None],hold_target,action)
            held_steps+=int(settling.sum())
            row = (x[0][0],previous.clone(),q.clone(),elapsed,reset,teacher_state[0],target[0])
            rows.append((*row,diagnostic) if needs_extra else row)
            count = int((use_teacher&~settling).sum())
            teacher_steps += count
            learner_steps += n-count-int(settling.sum())
            queries += n
            _,_,done,_ = vec.step(action)
            reset = done.bool()
            previous = action.detach()
            steps = steps + 1
        return tuple(map(torch.stack,zip(*rows))),initial

    def update(block, lane_sets):
        values, init = block
        stats = {name:[] for name in names}
        for lanes in lane_sets:
            sliced = tuple(v[:,lanes] for v in values)
            x,reset_steps,label,target = sliced[:4],*sliced[4:7]
            extra = sliced[7] if needs_extra else None
            scale = (env.hand_dof_upper_limits[lanes]-env.hand_dof_lower_limits[lanes])*.5
            for name, model in models.items():
                pred = masked_sequence(model, x, init[name][:,lanes], reset_steps,extra)
                if args.objective == 'historical':
                    loss = distill_loss(model, pred, label)
                else:
                    loss = ((model.readout(pred)-target)*scale).square().mean()
                    if args.objective == 'action-hidden':
                        loss = loss+(pred-label).square().mean()
                opt = opts[name]
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                stats[name].append(loss.detach())
        return {name:float(torch.stack(nums).mean()) for name,nums in stats.items()}

    def permutation():
        return torch.randperm(n,device=device,generator=rng).split(args.batch)

    for iteration in range(1,args.rounds+1):
        with torch.no_grad():
            current = collect(iteration)
        for _ in range(2):
            losses = update(current,permutation())
        if replay and (not args.models or args.independent):
            update(replay[(iteration-2)%len(replay)],permutation())
        replay.append(current)
        record = dict(iteration=iteration, shared_expert_queries=queries,teacher_executed=teacher_steps,
                      learner_executed=learner_steps,grasp_hold_executed=held_steps,
                      grasp_validated_releases=validated_resets,resets=resets,loss=losses,seconds=time.monotonic()-started)
        with (directory/'training.jsonl').open('a') as log:
            log.write(json.dumps(record,allow_nan=False)+'\n')
        if iteration in (16,32,64,args.rounds//2,args.rounds,*args.milestones):
            for name,model in models.items():
                destination = directory/(f'{name}.pt' if iteration==args.rounds else f'{name}-round-{iteration}.pt')
                temporary = destination.with_suffix('.pending')
                torch.save(dict(model=model.state_dict(),arm=name,seed=args.seed,source=sources[name],
                                training=record,model_config=model.config()),temporary)
                load_policy(temporary,'cpu')
                temporary.replace(destination)
    atomic(directory/'complete.json',dict(**record,checkpoints={k:str(directory/f'{k}.pt') for k in names}))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initialize',type=Path,default=Path('runs/relative-touch-so3/fit'))
    parser.add_argument('--output',type=Path,default=Path('runs/relative-touch-so3/online'))
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--arms',nargs='+',default=['acted','masked'])
    parser.add_argument('--envs',type=int,default=512)
    parser.add_argument('--batch',type=int,default=128)
    parser.add_argument('--chunk',type=int,default=32)
    parser.add_argument('--rounds',type=int,default=96)
    parser.add_argument('--lr',type=float,default=.0003)
    parser.add_argument('--motor-lr',type=float,default=3e-5)
    parser.add_argument('--models',type=Path)
    parser.add_argument('--independent',action='store_true')
    parser.add_argument('--grasp-bank',type=Path)
    parser.add_argument('--wide',action='store_true')
    parser.add_argument('--teacher-schedule',action='store_true')
    parser.add_argument('--milestones',nargs='*',type=int,default=[])
    parser.add_argument('--objective',choices=('historical','action','action-hidden'),default='historical')
    launch(run,parser.parse_args())
