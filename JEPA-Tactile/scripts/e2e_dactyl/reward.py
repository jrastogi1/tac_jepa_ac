"""Dactyl three-component transition reward on strict physical SO(3)."""
import torch
from torch.nn.functional import normalize


def angle(x,y):
    # Quaternion chord is well-conditioned at identity and invariant to sign.
    x,y=normalize(x.float(),dim=-1),normalize(y.float(),dim=-1)
    chord=torch.minimum((x-y).norm(dim=-1),(x+y).norm(dim=-1))
    return 4*torch.asin((chord*.5).clamp(0,2**-.5))


def components(before,after,seen,dropped):
    acquired=(after<.4)&~seen&~dropped
    parts=torch.stack((before-after,acquired.float()*5,dropped.float()*-20),-1)
    return parts,acquired


class Reward:
    def __init__(self,env):
        self.env=env
        self.seen=torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)
        self.before=None

    def prepare(self,reset):
        self.before=angle(self.env.object_rot,self.env.goal_rot)
        # Fixed goals initially inside tolerance count as already acquired.
        self.seen=torch.where(reset,self.env.fixed&(self.before<.4),self.seen)
        self.old_goal=self.env.goal_rot.clone()

    def step(self):
        from task_math import dwell_update
        env=self.env
        after=angle(env.object_rot,self.old_goal)
        dropped=env.reset_terminated.bool()
        self.parts,acquired=components(self.before,after,self.seen,dropped)
        self.seen |= acquired
        dwell,verified=dwell_update(after,~env.reset_buf,env.dwell,env.verified,env.tolerance,env.required)
        env.dwell.copy_(dwell)
        env.verified |= verified
        env.successes += verified
        self.after,self.acquired,self.dropped=after,acquired,dropped.clone()
        if env.capture is not None:
            env.capture(after,verified,torch.zeros_like(after),torch.zeros_like(after))
        ids=(acquired&~env.fixed&~env.reset_buf).nonzero().flatten()
        if len(ids):
            env._sample(ids)
            self.seen[ids]=False
            env.verified[ids]=False
            env.dwell[ids]=0
        return self.parts.sum(-1)
