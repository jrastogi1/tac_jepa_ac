"""Causal tactile/action belief and rotation forecasts with pose-supervised heads."""
import torch
from torch import nn


class RotationBelief(nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        self.memory = nn.GRU(dim+4, 128, batch_first=True)
        self.actions = nn.GRU(4, 32, batch_first=True)
        self.current = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 3))
        self.future = nn.Sequential(nn.Linear(161, 256), nn.GELU(), nn.Linear(256, 128), nn.GELU())
        self.rotation = nn.Linear(128, 3)
        self.contact = nn.Linear(128, 1)
        self.latent = nn.Linear(128, dim)

    def observe(self, features, previous_actions, hidden=None):
        return self.memory(torch.cat((features, previous_actions), -1), hidden)

    def predict(self, belief, actions, k):
        """Ordered, fixed-length action prefixes; output rotations in 30-degree units."""
        if actions.shape[1] != k or k not in (1,3,5):
            raise ValueError('Expected an executed action prefix of length 1, 3 or 5')
        _, action = self.actions(actions)
        duration = torch.full_like(belief[:, :1], k/5.)
        h = self.future(torch.cat((belief, action[0], duration), -1))
        return self.current(belief)+self.rotation(h), self.contact(h).squeeze(-1), self.latent(h)


def rotation_error(predicted, target):
    """Full SO(3) angular distance in degrees, for world-frame relative rotvecs."""
    def quaternion(v):
        v = v * (torch.pi/6.)  # 30-degree training units -> radians
        angle = v.norm(dim=-1, keepdim=True)
        xyz = .5 * torch.sinc(angle/(2*torch.pi)) * v
        return torch.cat((torch.cos(angle/2), xyz), -1)
    q, g = quaternion(predicted), quaternion(target)
    return 2*torch.acos((q*g).sum(-1).abs().clamp(0, 1)) * (180/torch.pi)
