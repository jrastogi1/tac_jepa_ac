"""Run the physical reset, action, dwell and finite-horizon checks on stock physics."""
import argparse
import math
from pathlib import Path
import json

from runtime import configs, launch, vector_env


def main(args):
    import torch
    from task_math import angle, relative_goal
    cfg, agent = configs(32,2501)
    vec = vector_env(cfg,agent)
    env = vec.unwrapped
    env.reset(seed=2501)
    assert env.fixed.any() and (~env.fixed).any()
    lo,hi = env.hand_dof_lower_limits,env.hand_dof_upper_limits
    applied = lambda: env.hand.data.joint_pos_target[:,env.actuated_dof_indices]
    x = torch.linspace(-2,2,16,device=env.device).expand(32,-1)
    env._pre_physics_step(x)
    env._apply_action()
    expected = lo + (hi-lo)*(x.clamp(-1,1)+1)/2
    torch.testing.assert_close(applied(),expected)
    env._apply_action()
    torch.testing.assert_close(applied(),expected)
    env._pre_physics_step(torch.zeros_like(x))
    env._apply_action()
    torch.testing.assert_close(applied(),(lo+hi)/2)
    assert not torch.allclose(applied(),expected)

    with torch.inference_mode():
        env.reset(seed=2501)
        env.fixed[:2] = torch.tensor([True,False],device=env.device)
        env.required = 3
        initial_q = env.object_rot[:2].clone()
        initial_joints = env.hand.data.joint_pos[:2].clone()
        initial_targets = env.cur_targets[:2].clone()
        initial_time = env.episode_length_buf[:2].clone()
        env.goal_rot[:2] = initial_q
        env.reset_buf.zero_()
        env.reset_terminated.zero_()
        for k in range(1,4):
            env._get_rewards()
            assert env.verified[0].item() == (k==3)
        torch.testing.assert_close(env.goal_rot[0],initial_q[0])
        assert angle(env.goal_rot[1],initial_q[1]) > env.tolerance
        torch.testing.assert_close(env.object_rot[:2],initial_q)
        torch.testing.assert_close(env.hand.data.joint_pos[:2],initial_joints)
        torch.testing.assert_close(env.cur_targets[:2],initial_targets)
        torch.testing.assert_close(env.episode_length_buf[:2],initial_time)
        env.set_curriculum(7500)
        assert env.verified[0] and not env.dwell.any() and env.required==30
        axis = env.y_unit_tensor
        goals = torch.full((32,),math.pi,device=env.device)
        env.evaluation = (axis,goals)
        env.reset(seed=2501)
        original = env.goal_rot.clone()
        torch.testing.assert_close(original,relative_goal(env.object_rot,axis,goals))
        assert env.fixed.all()
        obs = vec.get_observations()['policy']
        assert obs.shape==(32,146) and (obs[:,-6]==1).all() and (obs[:,-5]==1).all()
        holding = obs[:,124:140]
        for k in range(320):
            obs,reward,done,extras = vec.step(holding)
            assert torch.isfinite(reward).all() and torch.isfinite(obs['policy']).all()
            assert 'time_outs' not in extras
            if k == 0:
                torch.testing.assert_close(env.goal_rot[~done.bool()],original[~done.bool()])
                torch.testing.assert_close(obs['policy'][~done.bool(),-5],
                                           torch.full_like(obs['policy'][~done.bool(),-5],1-1/300))
            holding = obs['policy'][:,124:140]
        assert torch.isfinite(holding).all()
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'complete.json').write_text(json.dumps(dict(environments=32,decisions_per_environment=320,
        checks=['action mapping','command hold','mode observations','remaining time','fixed and successive goals',
                'dwell stage reset','finite-horizon termination','finite physics']))+'\n')
    print('Physical smoke passed',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    launch(main,p.parse_args())
