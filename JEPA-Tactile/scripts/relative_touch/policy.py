"""Calibration-free relative-rotation policy using link-local tactile sites."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from scripts.spatial_tactile.models import mlp


ARMS = ('acted', 'masked', 'shuffled', 'scratch')
R87 = Path('runs/tactile-tracking-followup/relative-encoding/quat/step-000191.pt')
PRETRAIN = Path('runs/tactile-motion-tracking-and-control/representations')


def rotation_columns(q):
    """First two columns of the commanded rotation, invariant to quaternion sign."""
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y),
                        2*(x*y-w*z), 1-2*(x*x+z*z), 2*(y*z+w*x)), dim=-1)


class RelativeTouchPolicy(nn.Module):
    def __init__(self, interface="frozen", information=None):
        super().__init__()
        self.interface = interface
        self.information = information
        self.register_buffer('touch_mean', torch.zeros(576))
        self.register_buffer('touch_std', torch.ones(576))
        self.encoder = nn.Sequential(nn.Linear(576, 128), nn.ELU(), nn.Linear(128, 32), nn.LayerNorm(32))
        self.embedding = mlp([32 + 16 + 6 + 1 + (38 if information is not None else 0), 128, 128])
        self.memory = nn.GRU(128, 128)
        self.hidden_head = mlp([128, 256, 256])
        self.motor = mlp([256, 1024, 512, 256, 128, 16]).requires_grad_(False)

        self.adapter = None
        if interface.startswith("adapter"):
            self.adapter = mlp([256,128,128,256])
        if interface.startswith("res"):
            self.adapter = mlp([256,128,128,16])
        if self.adapter is not None:
            nn.init.zeros_(self.adapter[-1].weight)
            nn.init.zeros_(self.adapter[-1].bias)
        self.set_trainable()

    def config(self):
        return dict(interface=self.interface, information=self.information)

    def set_trainable(self):
        self.requires_grad_(self.interface!="adapter-only")
        self.motor.requires_grad_(self.interface in ("full","random"))
        if self.interface=="final":
            self.motor[-1].requires_grad_(True)
        if self.adapter is not None:
            self.adapter.requires_grad_(True)

    def readout(self, state):
        if self.interface.startswith("adapter"):
            state = state + self.adapter(state)
        action = self.motor(state).tanh()
        if self.interface.startswith("res"):
            bound = int(self.interface[3:])/100
            action = (action + bound*self.adapter(state).tanh()).clamp(-1,1)
        return action

    def latent(self, touch, previous_action, requested_q, elapsed, hidden=None, *, extra=None):
        code = self.encoder((touch - self.touch_mean) / self.touch_std)
        x = torch.cat((code,previous_action,rotation_columns(requested_q),elapsed), dim=-1)
        if self.information is not None:
            if self.information == "strict":
                permitted = x.new_zeros((*x.shape[:-1],38))
            else:
                if extra is None or extra.shape[-1]!=38:
                    raise ValueError("Expected joint and SO(3) diagnostic slots")
                joints = extra[..., :32]
                rotation = extra[..., 32:]
                if self.information == "r":
                    joints = torch.zeros_like(joints)
                elif self.information == "j":
                    rotation = torch.zeros_like(rotation)
                permitted = torch.cat((joints,rotation),dim=-1)
            x = torch.cat((x,permitted),dim=-1)
        state, hidden = self.memory(self.embedding(x), hidden)
        return self.hidden_head(state).tanh(), hidden

    def forward(self, touch, previous_action, requested_q, elapsed, hidden=None, *, extra=None):
        state, hidden = self.latent(touch, previous_action, requested_q, elapsed, hidden,extra=extra)
        return self.readout(state), hidden


def initialize(arm, seed, teacher, device, *, interface="frozen", information=None):
    torch.manual_seed(seed)
    model = RelativeTouchPolicy(interface,information).to(device)
    if interface!="random":
        model.motor.load_state_dict(teacher.motor.state_dict())
    checkpoint = torch.load(PRETRAIN / ('acted' if arm == 'scratch' else arm) / 'encoder.pt',
                            map_location=device, weights_only=True)
    model.touch_mean.copy_(checkpoint['mean'])
    model.touch_std.copy_(checkpoint['std'])
    if arm != 'scratch':
        model.encoder.load_state_dict(checkpoint['encoder'])
    return model


def distill_loss(net, predicted_hidden, teacher_hidden):
    # Soft logits keep gradients available when the motor saturates a joint.
    predicted_logits = net.motor(predicted_hidden)
    with torch.no_grad():
        teacher_logits = net.motor(teacher_hidden)
    return (F.mse_loss(predicted_hidden, teacher_hidden)
            + F.smooth_l1_loss((predicted_logits/3).tanh(), (teacher_logits/3).tanh())
            + .25*F.smooth_l1_loss(predicted_logits.tanh(), teacher_logits.tanh()))


def load_policy(path, device='cpu'):
    payload = torch.load(path, map_location=device, weights_only=True)
    model = RelativeTouchPolicy(**payload.get('model_config', {})).to(device)
    model.load_state_dict(payload['model'])
    return model.eval()


def reconfigure(path, interface, device, seed):
    """Fit an interface against the exact saved student representation."""
    source = load_policy(path,device)
    torch.manual_seed(seed)
    model = RelativeTouchPolicy(interface,source.information).to(device)
    weights = source.state_dict()
    if interface=="random":
        weights = {k:v for k,v in weights.items() if not k.startswith("motor.")}
    load = model.load_state_dict(weights,strict=False)
    if load.unexpected_keys or any(not k.startswith(("adapter.","motor.")) for k in load.missing_keys):
        raise ValueError(f"Incompatible inherited policy: {load}")
    return model
