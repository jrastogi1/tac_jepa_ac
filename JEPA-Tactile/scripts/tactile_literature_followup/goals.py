"""External goal scheduling independent of physical success."""
import math
import torch
from torch.nn import functional as F


def scheduled(env,interval,fraction):
    from task_math import relative_goal
    base_reset=env._reset_idx
    base_reward=env._get_rewards
    active=torch.zeros_like(env.fixed)
    env.goal_events=torch.zeros((),device=env.device,dtype=torch.long)

    def reset(ids):
        base_reset(ids)
        indices=env.hand._ALL_INDICES if ids is None else ids
        active[indices]=torch.rand(len(indices),device=env.device)<fraction
        env.fixed[indices]=True

    def reward():
        value=base_reward()
        if interval:
            due=active&(env.episode_length_buf%interval==0)&~env.reset_buf
            ids=due.nonzero().flatten()
            if len(ids):
                axis=F.normalize(torch.randn(len(ids),3,device=env.device),dim=-1)
                rand=torch.rand(len(ids),device=env.device)
                angles=torch.where(rand<.15,math.pi,math.pi*torch.rand_like(rand))
                haar=F.normalize(torch.randn(len(ids),4,device=env.device),dim=-1)
                target=relative_goal(env.goal_rot[ids],axis,angles)
                env.goal_rot[ids]=torch.where((rand>.6)[:,None],haar,target)
                env.dwell[ids]=0
                env.verified[ids]=False
                env.goal_events+=len(ids)
        return value

    env._reset_idx=reset
    env._get_rewards=reward
