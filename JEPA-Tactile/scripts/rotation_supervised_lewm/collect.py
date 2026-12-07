"""Stock Isaac collection for independent R-LeWM replay episodes."""
import argparse
from pathlib import Path

import numpy as np
import torch

from scripts.progressive_masking_lewm.offline import atomic, read, sha
from scripts.progressive_masking_lewm.online import Simulation, save_episode
from scripts.active_tactile_stage1.stage1_paths import TEACHER
from scripts.tactile_gawm.sim import FrozenTeacher, goal_bank, launch, reset_scene


def observations(sim, previous, origin, previous_q, tick, lanes=None):
    env = sim.env
    palm = sim.palm
    quat = env.object_rot.clone()
    palm_q = env.hand.data.body_link_quat_w[:, palm]
    palm_x = env.hand.data.body_link_pos_w[:, palm] - env.scene.env_origins
    touch = sim.sensor.sample()["F6"]
    if tick == 0:
        touch = torch.zeros_like(touch)
    return dict(rgb=sim.renderer.sample(lanes), f6=touch.half(), joint_pos=env.hand_dof_pos.clone(),
                joint_vel=env.hand_dof_vel.clone(), previous=previous, world=quat, accum=sim.multiply(quat, sim.conj(origin)),
                increment=sim.multiply(quat, sim.conj(previous_q)),
                position=sim.quat_apply_inverse(palm_q, env.object_pos-palm_x),
                excursion=(env.object_pos-env.start_pos).norm(dim=-1))


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    out = args.output / "diverse"
    out.mkdir(parents=True, exist_ok=True)
    teacher = FrozenTeacher(TEACHER, require_original=False).cuda().eval()
    assert teacher.metadata["completed"] == 20250
    sim = Simulation(16, 832614100)
    env, vec = sim.env, sim.vec
    rows = []
    for group in range(args.shard, 32, 2):
        marker = out / f"group-{group:02}.json"
        if marker.exists():
            rows.extend(read(marker))
            continue
        seed = 832614100 + group
        rng = np.random.default_rng(seed)
        policy_rng = torch.Generator(device=env.device).manual_seed(seed)
        axes, angles = goal_bank(rng, 16, "mixed")
        origin, _ = reset_scene(env, vec, axes, angles, seed)
        env.scene.write_data_to_sim()
        env.sim.forward()
        previous = sim.unscale(env.cur_targets, env.hand_dof_lower_limits, env.hand_dof_upper_limits)
        previous_q = origin
        active = torch.ones(16, dtype=torch.bool, device=env.device)
        records = [dict() for _ in range(16)]
        amplitude = torch.tensor(np.resize([.05,.10,.20], (16,1)), device=env.device, dtype=torch.float32)
        noise = torch.zeros_like(previous)
        explore = previous.clone()
        hold = previous.clone()
        for tick in range(600):
            frame = observations(sim, previous, origin, previous_q, tick)
            expert = teacher(vec.get_observations()["policy"]).float().clamp(-1,1)
            sample = torch.randn(previous.shape, generator=policy_rng, device=env.device)
            noise = .85*noise + .527*sample
            explore = (.98*explore + .02*hold + .055*sample).clamp(-1,1)
            if group % 4 == 3:
                action = explore
            elif group % 4 == 2:
                action = expert if (tick // 16) % 2 == 0 else explore
            else:
                action = expert + amplitude * (sample if tick % 19 == 0 else noise)
            action = action.clamp(-1,1)
            previous_q = frame["world"]
            keep = active.cpu().numpy()
            _, _, done, _ = vec.step(action)
            frame.update(action=action, terminal=done.bool(), drop=env.reset_terminated.clone(),
                         reset=torch.full_like(active,tick==0))
            for key, data in frame.items():
                items = data.cpu().numpy()
                for lane in np.flatnonzero(keep):
                    records[lane].setdefault(key, []).append(items[lane].copy())
            active &= ~done.bool()
            previous = action
            if not active.any():
                break
        batch = []
        for lane,row in enumerate(records):
            destination = out / f"episode-{group:02}-{lane:02}.npz"
            size = save_episode(destination,row)
            split = "train" if group // 4 < 6 else ("validation" if group // 4 == 6 else "test")
            batch.append(dict(path=str(destination), frames=len(row["action"]), bytes=size,
                              sha256=sha(destination), reset_seed=seed, episode=group*16+lane, split=split,
                              group=("perturbed","perturbed","alternating","exploratory")[group%4],
                              drop=bool(row["drop"][-1])))
        atomic(marker,batch)
        rows.extend(batch)
        print(f"shard={args.shard} group={group} drops={sum(r['drop'] for r in batch)}",flush=True)
    atomic(out/f"shard-{args.shard}-complete.json",rows)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--shard",type=int,choices=(0,1),required=True)
    args=parser.parse_args()
    launch(run,args)
