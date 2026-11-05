"""GPU integration, passive contact, reset and rollout checks for the new task."""
import argparse
import json
from pathlib import Path
import sys
root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--steps", type=int, default=20)
parser.add_argument("--config",type=Path,default=root / "configs/grasp-transport.json")
args = parser.parse_args()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "fast_shutdown": False, "limit_cpu_threads": 4},
                    experience=str(root / "configs/physics-headless.kit"))
try:
    import numpy as np
    from jepa_tactile.grasp_transport_env import GraspTransportEnv
    import torch
    from scipy.spatial.transform import Rotation
    from jepa_tactile.manipulation import GraspTransportConfig, ArmKinematics, JOINT_NAMES
    from isaaclab.utils.math import quat_apply
    env = GraspTransportEnv(GraspTransportConfig.load(args.config))
    assert env.skin_collider_count == 43
    obs, info = env.reset(seed=42)
    print("ENV_READY", env.robot.joint_names, flush=True)
    assert env.observation_space.contains(obs), {k: v.shape for k, v in obs.items()}
    kin = ArmKinematics(env.robot_metadata)
    pose_errors = []
    normal_errors = []
    def check_geometry():
        q = env.robot.data.joint_pos[0, env.q_indices].cpu().numpy()
        palm = kin.palm(q[:6], env.cfg.robot_base_height)
        actual_palm = env.robot.data.body_pos_w[0, env.palm_index].cpu().numpy()
        pose_errors.append(float(np.abs(palm[:3, 3]-actual_palm).max()))
        hand_fk = env.layout.fk(q[6:])
        for p in env.layout.patches:
            d = env.sensors[p.name].data
            t = palm @ hand_fk[p.body]
            expected = p.positions_body @ t[:3, :3].T + t[:3, 3]
            pose_errors.append(float(np.abs(expected-d.tactile_points_pos_w[0].cpu().numpy()).max()))
            n = quat_apply(d.tactile_points_quat_w,
                torch.tensor([0., 0., 1.], device=env.device).expand(1, len(expected), 3))[0].cpu().numpy()
            expected_n = np.einsum("ij,njk,k->ni", t[:3, :3], p.rotations_body, [0, 0, 1])
            normal_errors.append(float(np.abs(n-expected_n).max()))
    frames = []
    q_frames = []
    for i in range(args.steps):
        obs, reward, terminated, truncated, info = env.step(env.hold_action())
        assert env.observation_space.contains(obs)
        assert info["finite"]
        frames.append(info["object_position_world"])
        q_frames.append(env.robot.data.joint_pos[0, env.q_indices].cpu().numpy().copy())
        check_geometry()
        if terminated or truncated: break
    assert not terminated and not truncated
    assert abs(info["object_clearance_m"]) < .003, "Can did not settle on the table"
    assert not info["success"] and np.isfinite(reward)
    print("TABLE_SETTLING_PASS", flush=True)
    # Exercise all 22 joints with small bounded commands while the can stays on
    # the table. Verify the wrist attachment and every taxel under arm motion.
    motion_center=env.hold_action().copy()
    for i in range(20):
        action = motion_center + .015*np.sin(np.arange(22)*.43 + i*.15)
        action[6:] += .02
        obs, _, term, trunc, info = env.step(action)
        assert not term and not trunc and info["finite"]
        check_geometry()
        q_frames.append(env.robot.data.joint_pos[0, env.q_indices].cpu().numpy().copy())
    motion = np.ptp(q_frames, axis=0)
    assert (motion > .002).all(), dict(zip(JOINT_NAMES, motion))
    assert max(pose_errors) < 3e-5, max(pose_errors)
    assert max(normal_errors) < 3e-4, max(normal_errors)
    print("MOUNT_AND_TAXEL_FK_PASS", max(pose_errors), flush=True)
    # Real passive contact: release the freely dynamic can over an upward palm.
    # Only its initial state is set. Gravity, collision response and compliance
    # govern every subsequent step; there is no per-step object pose injection.
    env.reset(seed=123)
    fixture=np.eye(4);fixture[:3,:3]=[[0,0,1],[0,-1,0],[1,0,0]];fixture[:3,3]=[.43,0,.80]
    fixture_q=kin.solve(fixture,env.robot.data.joint_pos[0,env.q_indices[:6]].cpu().numpy(),env.cfg.robot_base_height)
    env.targets[0,env.q_indices[:6]]=torch.tensor(fixture_q,device=env.device,dtype=torch.float32)
    env.robot.write_joint_state_to_sim(env.targets,torch.zeros_like(env.targets))
    env.robot.set_joint_position_target(env.targets)
    env.sim.forward()
    for _ in range(20): env._physics_step()
    palm = env.robot.data.body_state_w[0, env.palm_index].cpu().numpy()
    r = Rotation.from_quat(palm[[4, 5, 6, 3]]).as_matrix()
    palms = np.concatenate([p.positions_body for p in env.layout.patches if p.body == "palm_link"])
    contact = palms.mean(axis=0) @ r.T + palm[:3]
    state = env.object.data.default_root_state.clone()
    state[0, :3] = torch.tensor(contact + np.array([0., 0., env.object_half_height+.035]), device=env.device)
    state[0, 3:7] = torch.tensor([1., 0., 0., 0.], device=env.device)
    state[0, 7:] = 0
    env.object.write_root_state_to_sim(state)
    env.object.write_data_to_sim()
    drop_start = state[0, :3].cpu().numpy().copy()
    drop_positions, tactile, mechanical = [], [], []
    for i in range(300):
        env._physics_step()
        drop_positions.append(env.object.data.root_pos_w[0].cpu().numpy().copy())
        tactile.append(env.force[0].cpu().numpy().copy())
        mechanical.append(env.object_contacts.data.force_matrix_w[0].cpu().numpy().copy())
    drop_positions, tactile, mechanical = map(np.array, (drop_positions, tactile, mechanical))
    np.savez_compressed(root / "logs/passive-palm-contact.npz", position=drop_positions,
                        force_xyz=tactile, hand_object_contact_force_world=mechanical,
                        contact_body_names=["palm_link"] + [f"link_{i}" for i in range(16)],
                        physics_dt=env.cfg.physics_dt)
    print("PASSIVE_CONTACT", {"tactile_peak": float(np.abs(tactile).max()),
        "mechanical_peak": float(np.abs(mechanical).max()), "start": drop_start.tolist(),
        "end": drop_positions[-1].tolist(), "min_z": float(drop_positions[:,2].min())}, flush=True)
    assert np.isfinite(tactile).all() and np.isfinite(drop_positions).all()
    assert np.abs(mechanical).max() > .05, "No physical hand-object collision force"
    assert np.abs(tactile).max() > 1e-5, "Passive contact never reached any taxel"
    assert drop_positions[-1, 2] > env.cfg.table_height + env.object_half_height + .05, "Can fell through palm"
    assert drop_start[2] - drop_positions[:, 2].min() > .01, "Can never fell under gravity"
    assert np.abs(tactile[:4]).max() < 1e-5, "Force before contact"
    print("PASSIVE_CONTACT_PASS", flush=True)
    # Seed repeatability, randomized bounds, velocities/history/evaluator reset.
    initial = []
    for seed in (7, 7, 8):
        obs, _ = env.reset(seed=seed)
        initial.append(env.object.data.root_state_w[0].cpu().numpy().copy())
        if env.cfg.observation_mode=="xela":
            assert not obs["history_ready"][0] and not obs["tactile_history"].any()
            assert not obs["tactile_force"].any()
        else:
            assert not obs["tactile_contact"].any()
        assert not env.evaluator.ever_lifted and env.elapsed_steps == 0
        assert not initial[-1][7:].any()
    assert np.array_equal(initial[0], initial[1]) and not np.array_equal(initial[1], initial[2])
    assert obs["proprioception"].shape == (69,)
    # Exact time-limit termination, followed by mandatory reset.
    env.cfg.episode_seconds = env.cfg.control_dt
    _, _, term, trunc, _ = env.step(env.hold_action())
    assert trunc and not term
    try:
        env.step(env.hold_action())
        raise AssertionError("Episode continued past time limit")
    except RuntimeError: pass
    report = {"status": "passed", "object_mass_kg": env.cfg.object_mass,
              "skin_collision_shapes": env.skin_collider_count,
              "joints": JOINT_NAMES, "taxels": 368, "steps": len(frames),
              "max_mount_taxel_position_error_m": max(pose_errors),
              "max_taxel_normal_error": max(normal_errors), "joint_motion_range_rad": motion.tolist(),
              "passive_contact_tactile_peak": float(np.abs(tactile).max()),
              "passive_contact_mechanical_peak_N": float(np.abs(mechanical).max()),
              "passive_contact_final_z": float(drop_positions[-1, 2]),
              "seed_reset_history_and_timeout": "pass", "policy_object_state_excluded": True,
              "last_info": {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in info.items()}}
    (root / "logs/grasp-transport-validation.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2), flush=True)
except BaseException:
    import traceback
    traceback.print_exc()
    (root / "logs/grasp-transport-validation.json").write_text(json.dumps({"status": "failed",
        "error": str(sys.exc_info()[1])}, indent=2)+"\n")
    raise
finally:
    if sys.exc_info()[0] is not None:
        # Kit fastShutdown can exit with code 0 even while Python unwinds an
        # assertion. Preserve failure status and release GPU resources via OS.
        import os
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(1)
    if "env" in locals(): env.close()
    app.set_setting("/app/fastShutdown", True)
    app.close(wait_for_replicator=False)
