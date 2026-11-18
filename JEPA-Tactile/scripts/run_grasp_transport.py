"""Run the development task and save synchronized force/proprioception data.

Run after allocating a GPU using scripts/sim_python.sh. Random actions are an
environment/data smoke test, not a trained grasping policy.
"""
import argparse
import json
from pathlib import Path
import sys
from dataclasses import asdict
import hashlib
root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", type=Path, default=root / "configs/grasp-transport.json")
parser.add_argument("--steps", type=int, default=30)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--policy", choices=["hold", "zero", "random"], default="hold")
parser.add_argument("--output", type=Path, default=root / "logs/grasp-transport-rollout.npz")
args = parser.parse_args()
if args.steps < 1: parser.error("--steps must be positive")
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "fast_shutdown": False, "limit_cpu_threads": 4},
                    experience=str(root / "configs/physics-headless.kit"))
try:
    import numpy as np
    from jepa_tactile.grasp_transport_env import GraspTransportEnv
    from jepa_tactile.manipulation import GraspTransportConfig, JOINT_NAMES
    env = GraspTransportEnv(GraspTransportConfig.load(args.config))
    obs, _ = env.reset(seed=args.seed)
    rng = np.random.default_rng(args.seed)
    recorded = []
    # Capture each 100 Hz tactile sample with matching measured joint state and
    # held position target. The object pose is a separate diagnostic-only field.
    original_step = env._physics_step
    def record_step():
        before = env.tactile_samples
        original_step()
        if env.tactile_samples != before:
            recorded.append((env.sample_time,
                env.force[0].cpu().numpy().copy(),
                env.sample_q.cpu().numpy().copy(),
                env.sample_dq.cpu().numpy().copy(),
                env.targets[0, env.q_indices].cpu().numpy().copy(),
                env.object.data.root_state_w[0].cpu().numpy().copy(), episode,
                env.physics_steps*env.cfg.physics_dt))
    env._physics_step = record_step
    actions = []
    summaries = []
    episode = 0
    for i in range(args.steps):
        action = env.hold_action()
        if args.policy == "zero": action = np.zeros(22,dtype=np.float32)
        elif args.policy == "random": action = np.clip(action+rng.uniform(-.02,.02,22),-1,1).astype(np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        actions.append(action)
        if terminated or truncated:
            summaries.append({"episode": episode, "success": info["success"], "steps": env.elapsed_steps})
            episode += 1
            env.reset()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    time, forces, q, dq, targets, object_state, episode_ids, diagnostic_times = zip(*recorded)
    np.savez_compressed(args.output, time_s=time, force_xyz=forces, q=q, dq=dq,
        joint_position_targets=targets, episode_id=episode_ids, actions=actions,
        diagnostic_object_state_world=object_state, joint_names=JOINT_NAMES,
        diagnostic_object_state_time_s=diagnostic_times,
        magnetic_calibration_available=False, force_frame="taxel-local XYZ; +Z outward",
        sample_hz=1/env.cfg.tactile_dt, action_hz=1/env.cfg.control_dt)
    env.export_snapshot(root / "assets/generated/grasp-transport-scene.usd")
    report = {"control_steps": args.steps, "tactile_samples": len(recorded),
              "policy": args.policy, "seed": args.seed, "completed_episodes": summaries,
              "data": str(args.output), "trained_policy": False,
              "config": asdict(env.cfg),
              "protocol_profile": "DexTouch-inspired reference reconstruction; exact author assets unavailable",
              "tactile_resampling": "120 Hz measurements bracket-interpolated to timestamped 100 Hz force/q/dq",
              "contact_surface_manifest_sha256": hashlib.sha256((root / "configs/xela-contact-surfaces.json").read_bytes()).hexdigest(),
              "robot_manifest_sha256": hashlib.sha256((root / "configs/manipulation-robot.json").read_bytes()).hexdigest(),
              "asset_manifest_sha256": hashlib.sha256((root / "configs/manipulation-assets.json").read_bytes()).hexdigest()}
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2), flush=True)
finally:
    if sys.exc_info()[0] is not None:
        import os
        import traceback
        traceback.print_exc()
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(1)
    if "env" in locals(): env.close()
    app.set_setting("/app/fastShutdown", True)
    app.close(wait_for_replicator=False)
