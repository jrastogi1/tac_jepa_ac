"""Residual joint-target actor with the same tactile/proprioceptive input contract."""
import torch
from torch.distributions import Normal
from .ppo import Policy,ACTOR_DIM


class ResidualJointPolicy(Policy):
    def __init__(self,bounds):
        super().__init__(privileged=True)
        bounds=torch.as_tensor(bounds,dtype=torch.float32)
        if bounds.shape!=(22,2) or not (bounds[:,1]>bounds[:,0]).all():raise ValueError('Invalid joint bounds')
        self.register_buffer('joint_bounds',bounds)
        scale=torch.ones(ACTOR_DIM)
        scale[1104:1126]=torch.pi;scale[1126:1148]=2.
        scale[1155:1161]=2. # Palm linear/angular velocity.
        self.register_buffer('input_scale',scale)
        with torch.no_grad():self.log_std[:6].fill_(-7.);self.log_std[6:].fill_(-5.5)

    def raw_mean(self,observations):
        q=observations[...,1104:1126]
        normalized=2*(q-self.joint_bounds[:,0])/(self.joint_bounds[:,1]-self.joint_bounds[:,0])-1
        baseline=torch.atanh(normalized.clamp(-.999,.999))
        return baseline+self.actor(observations/self.input_scale)

    def distribution(self,observations):
        return Normal(self.raw_mean(observations),self.log_std.clamp(-8.,-1.).exp())

    def value(self,observations,privileged=None):
        return super().value(observations/self.input_scale,privileged)


def load_policy(checkpoint,device='cpu'):
    if checkpoint.get('policy_class')!='ResidualJointPolicy':raise ValueError('Expected residual BC/PPO policy')
    policy=ResidualJointPolicy(checkpoint['policy']['joint_bounds']).to(device)
    policy.load_state_dict(checkpoint['policy'],strict=True)
    return policy


def imitation_loss(policy,observations,actions):
    raw=policy.raw_mean(observations)
    error=(raw.tanh()-actions).square()
    # Equal arm/hand group weights prevent sixteen fingers dominating the arm.
    action_loss=.5*(error[...,:6].mean()+error[...,6:].mean())
    raw_loss=(raw-torch.atanh(actions.clamp(-.999,.999))).square().mean()
    return action_loss+.01*raw_loss
