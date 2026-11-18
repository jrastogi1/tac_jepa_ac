"""Privileged RGB/tactile PPO expert for the native 20-command reorientation task."""
import torch
from torch import nn

from .lewm_rgb import rotation_matrix
from .tactile_ppo import relative_rotvec


# Current and target rotations (6D each), error vector/direction/magnitude,
# displacement, object velocities, joint position/velocity/base offsets,
# fingertip offsets, previous command, and remaining time.
STATE_DIM = sum((6,6,3,3,1,3,6,16,16,16,12,20,1))


def observation(task, initial, target, previous, step):
    env = task.env
    device = task.device
    poses = task.rgb.observed_poses()
    image = task.rgb.render(poses)
    state = task.state().to(device)
    q = env.dofs[:,env.ids,0].to(device)
    error = relative_rotvec(state[:,3:7],target)
    magnitude = error.norm(dim=1,keepdim=True)
    # Pose columns are object, palm, and four links for each finger.
    tips = poses[:,5::4,:3] - state[:,None,:3]
    bounds = env.bounds.to(device)
    normalized_q = 2*(q-bounds[:,0])/(bounds[:,1]-bounds[:,0])-1
    features = torch.cat([
        rotation_matrix(state[:,3:7])[:,:,:2].flatten(1),rotation_matrix(target)[:,:,:2].flatten(1),
        error,error/magnitude.clamp_min(.08),magnitude,10*(state[:,:3]-initial[:,:3]),
        state[:,7:10]*3.,state[:,10:13]*.1,normalized_q,
        env.dofs[:,env.ids,1].to(device)*.1,(env.base.to(device)-q)*3.,tips.flatten(1)*15,
        previous,torch.full_like(magnitude,1.-step/task.decisions)],dim=1).clamp(-10.,10.)
    measured = env.history[:,-task.hold:].to(device)
    tactile = torch.cat([measured[:,-1].flatten(1),measured.mean(1).flatten(1)],dim=1)
    return image,tactile,features


class Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Sequential(nn.Conv2d(6,24,5,2,2),nn.GroupNorm(4,24),nn.SiLU(),
                                    nn.Conv2d(24,32,3,2,1),nn.GroupNorm(4,32),nn.SiLU(),
                                    nn.Conv2d(32,32,3,2,1),nn.SiLU(),nn.Flatten(),
                                    nn.Linear(512,64),nn.LayerNorm(64),nn.SiLU())
        self.tactile = nn.Sequential(nn.Linear(96,64),nn.LayerNorm(64),nn.SiLU())
        self.state = nn.Sequential(nn.Linear(STATE_DIM,192),nn.LayerNorm(192),nn.SiLU())
        self.actor = nn.Sequential(nn.Linear(320,256),nn.LayerNorm(256),nn.SiLU(),
                                   nn.Linear(256,192),nn.SiLU(),nn.Linear(192,20))
        nn.init.orthogonal_(self.actor[-1].weight,gain=.02)
        nn.init.zeros_(self.actor[-1].bias)
        self.log_std = nn.Parameter(torch.tensor([-.75]*4+[-1.25]*16))
        self.critic = nn.Sequential(nn.Linear(STATE_DIM,256),nn.LayerNorm(256),nn.SiLU(),
                                    nn.Linear(256,256),nn.SiLU(),nn.Linear(256,1))

    def distribution(self, image, tactile, state):
        visual = self.visual(image.float()/255.-.5)
        touch = self.tactile(tactile.sign()*tactile.abs().log1p())
        mean = self.actor(torch.cat([visual,touch,self.state(state)],dim=1))
        return torch.distributions.Normal(mean,self.log_std.clamp(-3.,-.1).exp())

    @torch.no_grad()
    def act(self,task,initial,target,previous,step):
        return self.distribution(*observation(task,initial,target,previous,step)).mean.tanh()

    @classmethod
    def load(cls,path,device):
        checkpoint = torch.load(path,map_location=device,weights_only=True)
        model = cls().to(device)
        model.load_state_dict(checkpoint['model'])
        return model.eval()
