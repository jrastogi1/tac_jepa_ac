"""Restore the measured pregrasp snapshot, or its canonical warmup recipe.

Call only after starting Isaac SimulationApp and creating the matching env.
"""
import json
from pathlib import Path
import numpy as np


def restore_pregrasp(env, path, mode="snapshot"):
    import torch
    from dataclasses import asdict
    path=Path(path)
    cfg=path.parent.parent/'collection-config.json'
    if not cfg.exists():
        raise FileNotFoundError('Keep the accepted NPZ with its collection-config.json')
    source=json.loads(cfg.read_text())['environment']
    actual=json.loads(json.dumps(asdict(env.cfg)))
    if source!=actual:raise ValueError('Pregrasp environment configuration differs')
    with np.load(path,allow_pickle=False)as z:
        data={k:z[k].copy()for k in z.files}
    metadata=json.loads(str(data['metadata']))
    if not metadata['valid']:raise ValueError('Cannot restore a rejected grasp')
    env.reset(seed=metadata['seed'])
    for _ in range(metadata.get('reset_flush_steps',0)):
        _,_,terminated,truncated,_=env.step(env.hold_action())
        if terminated or truncated:raise RuntimeError('Reset flush terminated')
    if mode not in ('snapshot','canonical'):raise ValueError(mode)
    prefix='pregrasp_'if mode=='snapshot'else'reset_'
    def tensor(x):return torch.as_tensor(x,device=env.device,dtype=torch.float32).unsqueeze(0)
    env.robot.write_root_state_to_sim(tensor(data[prefix+'robot_root_state']))
    env.robot.write_joint_state_to_sim(tensor(data[prefix+'robot_joint_pos']),tensor(data[prefix+'robot_joint_vel']))
    env.object.write_root_state_to_sim(tensor(data[prefix+'object_root_state']))
    env.table.write_root_state_to_sim(tensor(data[prefix+'table_root_state']))
    env.targets=tensor(data[prefix+'joint_targets']);env.robot.set_joint_position_target(env.targets)
    env.robot.reset();env.object.reset();env.robot.write_data_to_sim();env._write_target_data()
    env.sim.forward();env.robot.update(0.);env._update_target_data(0.)
    if mode=='snapshot':
        # Restore the measured instantaneous force cache, not invented history.
        # The baseline actor consumes this frame; subsequent steps recompute it.
        env.history.reset([0]);env.ready=False
        env.force=torch.as_tensor(data['forces'][0],device=env.device,dtype=torch.float32).unsqueeze(0).clone()
        env._previous_force=env.force.clone()
        env._previous_q=env.robot.data.joint_pos[0,env.q_indices].clone()
        env._previous_dq=env.robot.data.joint_vel[0,env.q_indices].clone()
        env.sample_q=env._previous_q.clone();env.sample_dq=env._previous_dq.clone()
        env._reset_task()
        return env._observation(),metadata
    observation=env._observation()
    for action in data['warmup_actions']:
        observation,_,terminated,truncated,_=env.step(action)
        if terminated or truncated:raise RuntimeError('Pregrasp reset terminated during warmup')
    return observation,metadata
