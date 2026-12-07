"""Stock precision checkpoint, verified observation schema, and shared runtime wiring."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
for folder in ('precision_stock_ppo','precision_ppo_followup','tactile_precision_distillation'):
    sys.path.insert(0,str(SCRIPTS/folder))

import torch
from torch import nn

TEACHER = Path('runs/precision-ppo-followup-20261126/continuation/training/checkpoints/update-25000.pt')
OLD = Path('runs/tactile-precision-current-teacher-20261126')
OUT = Path('runs/tactile-control-diagnostics-20261127')
SCHEMA = (
    ('joint_position_normalized',0,16,'normalized joint limits'),
    ('joint_velocity',16,32,'rad/s multiplied by stock vel_obs_scale (0.2)'),
    ('object_position',32,35,'m, world axes relative to environment origin'),
    ('object_orientation',35,39,'world quaternion wxyz'),
    ('object_linear_velocity',39,42,'m/s in world axes'),
    ('object_angular_velocity',42,45,'rad/s in world axes multiplied by 0.2'),
    ('nominal_in_hand_position',45,48,'m, world axes relative to environment origin'),
    ('goal_orientation',48,52,'world quaternion wxyz'),
    ('relative_orientation',52,56,'object times conjugate(goal), wxyz'),
    ('fingertip_positions',56,68,'m, world axes relative to environment origin'),
    ('fingertip_orientations',68,84,'world quaternions wxyz'),
    ('fingertip_velocities',84,108,'world linear/angular velocities per fingertip'),
    ('previous_raw_action',108,124,'unbounded policy input to stock target scaling'),
    ('commanded_joint_targets',124,140,'physical target normalized by joint limits'),
    ('fixed_mode',140,141,'fixed goal flag'),
    ('remaining',141,142,'remaining fraction of configured horizon'),
    ('dwell',142,143,'actual dwell divided by requirement, capped at one'),
    ('verified',143,144,'actual one-time bonus flag'),
    ('tolerance',144,145,'radians'),
    ('dwell_requirement',145,146,'number of decisions divided by 30'),
)
assert [a for _,a,_,_ in SCHEMA]==[0,*[b for _,_,b,_ in SCHEMA[:-1]]]
assert SCHEMA[-1][2]==146


class FrozenTeacher(nn.Module):
    def __init__(self,path=TEACHER,require_original=True):
        super().__init__()
        state=torch.load(path,map_location='cpu',weights_only=False)
        layers=[]
        weights=state['model_state_dict']
        for i in (0,2,4,6,8):
            w=weights[f'actor.{i}.weight']
            layer=nn.Linear(w.shape[1],w.shape[0])
            layer.weight.data.copy_(w)
            layer.bias.data.copy_(weights[f'actor.{i}.bias'])
            layers.append(layer)
            if i<8:
                layers.append(nn.ELU())
        self.actor=nn.Sequential(*layers)
        self.register_buffer('mean',weights['actor_obs_normalizer._mean'])
        self.register_buffer('std',weights['actor_obs_normalizer._std'])
        self.metadata=state['infos']
        assert self.mean.shape==(1,146)
        if require_original:
            assert self.metadata['completed']==25000
        self.requires_grad_(False)

    def forward(self,x):
        return self.actor((x-self.mean)/(self.std+.01))


def quat_conj(q):
    return q*q.new_tensor([1,-1,-1,-1])


def physical_action(action,lo,hi):
    return lo+(hi-lo)*(action.clamp(-1,1)+1)*.5


def public(teacher_obs,calibration):
    # Match the legacy BC input exactly. True dwell and verification are excluded.
    return torch.cat((teacher_obs[...,:32],teacher_obs[...,108:140],
                      teacher_obs[...,140:142],calibration,teacher_obs[...,48:52]),-1)


def estimator_input(proprio,force):
    # Proprio stores previous action, current target, then task metadata and reset quaternion.
    return torch.cat((proprio[...,:64],proprio[...,66:70],force.flatten(-2)),-1)


def policy_input(teacher_obs,calibration,force=None):
    x=torch.cat((public(teacher_obs,calibration),teacher_obs[...,144:146]),-1)
    x[...,32:48]=x[...,32:48].clamp(-1,1)
    return x if force is None else torch.cat((x,force.flatten(-2)/20.),-1)


def state_labels(obs):
    return torch.cat((obs[...,35:39],obs[...,32:35],obs[...,39:42],obs[...,42:45]/.2),-1)
