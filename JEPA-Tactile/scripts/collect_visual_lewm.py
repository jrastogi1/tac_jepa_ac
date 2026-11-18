"""Collect synchronized multiview RGB, tactile and commands for two LeWM runs."""
import argparse
import json
from pathlib import Path

from isaacgym import gymapi
import numpy as np
import torch

from jepa_tactile.reorientation.lewm_control import sample_goals
from jepa_tactile.reorientation.lewm_vision_task import VisionTask
from jepa_tactile.reorientation.progress import restore_causal
from jepa_tactile.reorientation.tactile_ppo import goal_quaternion, quaternion_error


def collect(task, rng, split, search, batch, mpc_labels=False):
    env = task.env
    repeats = 24 if search else 1
    count = env.n//repeats
    selection = rng.choice(task.groups[split], count)
    initial = task.restore(np.repeat(selection,repeats))[::repeats].clone()
    goal = sample_goals(rng,count,min(1.,batch/35.))
    if search and batch % 4 < 2:
        goal[:] = 0.
        goal[:,1] = rng.choice([-30.,-15.,15.,30.],count)
    target = goal_quaternion(initial[:,3:7],torch.from_numpy(goal)/30.)
    canonical = torch.arange(count)*repeats
    indices = np.repeat(np.arange(count),repeats)
    rows = torch.arange(count)
    position = initial[:, :3].repeat_interleave(repeats,0)
    target_all = target.repeat_interleave(repeats,0)
    held = torch.zeros(count,task.actions)
    dropped = torch.zeros(count,dtype=torch.bool)
    init_error = quaternion_error(initial[:,3:7],target)
    images, tactile, actions, anchors = [], [], [], []
    states, retention = [], []
    goal_rgb = task.rgb.goal(initial.to(task.device),target.to(task.device)).cpu()
    for decision in range(task.decisions+1):
        image, force = task.frames(canonical)
        images.append(image.cpu())
        tactile.append(force.cpu())
        if mpc_labels:
            states.append(task.state()[canonical])
            retention.append((~dropped).clone())
        if decision == task.decisions:
            break
        before = quaternion_error(task.state()[canonical,3:7],target)
        population = rng.uniform(-1,1,(count,repeats,task.actions)).astype('float32')
        if search:
            snapshot = {key:value[canonical].clone() for key,value in env.snapshot().items()}
            restore_causal(env,snapshot,indices)
            population[:,:8,4:] = 0
            population[:,8:,:] = np.clip(held.numpy()[:,None,:] + .35*population[:,8:,:],-1.,1.)
            population[:,0,:] = held.numpy()
            population[:,1,:] = 0
        else:
            # Persistent action bursts at varied amplitudes.
            amplitude = rng.uniform(.15,1.,(count,1,1))
            population = (population*amplitude).astype('float32')
            if decision % 3 != 0:
                population[:,0] = held.numpy()
        action = torch.from_numpy(population.reshape(-1,task.actions))
        state, lost = task.step(action,position)
        errors = quaternion_error(state[:,3:7],target_all).reshape(count,repeats)
        cost = errors + 200.*lost.reshape(count,repeats)
        best = cost.argmin(1)
        canonical = rows*repeats+best
        after = errors[rows,best]
        dropped |= lost[canonical]
        held = action[canonical]
        actions.append(held)
        anchors.append((~dropped)&(after < before-.5) if search else torch.zeros_like(dropped))
    success = (after <= 5)&~dropped
    anchor = torch.stack(anchors,1)
    if search:
        anchor |= success[:,None]
    info = dict(split=split, search=search, episodes=count, success=int(success.sum()),
                anchor_steps=int(anchor.sum()), mean_final_error=float(after.mean()),
                mean_initial_error=float(init_error.mean()))
    result = dict(rgb=torch.stack(images,1), tactile=torch.stack(tactile,1), actions=torch.stack(actions,1),
                  goal=goal_rgb, anchor=anchor, grasp_id=selection.tolist(), info=info)
    if mpc_labels:
        result.update(state=torch.stack(states,1), retained=torch.stack(retention,1))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',type=Path,default=Path('runs/gym-equivalent-v1'))
    p.add_argument('--random-batches',type=int,default=24)
    p.add_argument('--search-batches',type=int,default=60)
    p.add_argument('--validation-batches',type=int,default=3)
    p.add_argument('--mpc-labels',action='store_true')
    a = p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    task = VisionTask(120,a.source)
    entries = []
    try:
        for split,search,batches,seed in [('train',False,a.random_batches,1934),
                                         ('train',True,a.search_batches,3591),
                                         ('validation',False,a.validation_batches,7283)]:
            rng = np.random.default_rng(seed)
            for batch in range(batches):
                rows = collect(task,rng,split,search,batch,a.mpc_labels)
                path = a.out/f'{split}-{"search" if search else "random"}-{batch:03d}.pt'
                torch.save(rows,path)
                entries.append(dict(path=path.name,**rows['info']))
                print(json.dumps(entries[-1]),flush=True)
    finally:
        task.close()
    (a.out/'manifest.json').write_text(json.dumps(dict(entries=entries,bank_sha256=task.bank_hash,
        decisions=task.decisions,hold=task.hold,actions=task.actions,mpc_labels=a.mpc_labels),indent=2))


if __name__ == '__main__':
    main()
