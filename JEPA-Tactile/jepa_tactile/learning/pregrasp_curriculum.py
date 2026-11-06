"""Privileged reset generation; returned actor observations contain no object state."""
import numpy as np

RETREATS=(0.,.01,.025,.05,.10,.20,None)


def curriculum_reset(env,sample,level):
    import torch
    from ..pregrasp_reset import restore_pregrasp
    from ..pregrasp import solve_bounded
    from ..manipulation import ArmKinematics
    observation,meta=restore_pregrasp(env,sample)
    if level==0:return observation,meta,0
    if RETREATS[level]is None:
        observation,_=env.reset(seed=meta['seed']);return observation,meta,level
    initial=env.object.data.root_pos_w[0].cpu().numpy().copy()
    with np.load(sample,allow_pickle=False)as data:target=data['palm_target'].copy()
    d=RETREATS[level];target[:3,3]+=np.array([-d,0,d])
    bounds=env.robot.data.soft_joint_pos_limits[0,env.q_indices].cpu().numpy()
    q=env.robot.data.joint_pos[0,env.q_indices].cpu().numpy().copy()
    try:
        q[:6]=solve_bounded(ArmKinematics(env.robot_metadata),target,q[:6],bounds[:6],env.cfg.robot_base_height)
        full=env.robot.data.joint_pos.clone();full[0,env.q_indices]=torch.as_tensor(q,device=env.device)
        env.robot.write_joint_state_to_sim(full,torch.zeros_like(full));env.targets=full.clone();env.robot.set_joint_position_target(full)
        env.robot.reset();env.robot.write_data_to_sim();env.sim.forward();env.robot.update(0.)
        for _ in range(8):
            observation,_,term,trunc,_=env.step(env.hold_action())
            if term or trunc:raise ValueError('Retreated reset terminated')
        if np.linalg.norm(env.object.data.root_pos_w[0].cpu().numpy()-initial)>.015:raise ValueError('Retreated reset displaced object')
        env.elapsed_steps=0;env._needs_reset=False;env._reset_task()
        return observation,meta,level
    except (ValueError,RuntimeError):
        observation,meta=restore_pregrasp(env,sample)
        return observation,meta,0
