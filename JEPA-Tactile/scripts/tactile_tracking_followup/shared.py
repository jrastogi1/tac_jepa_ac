"""Pinned paths and simulation helpers for the follow-up experiment."""
from pathlib import Path
import sys
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/spatial_tactile'))
from base import FrozenTeacher, OLD, TEACHER, atomic, launch, physical_action, sim as stock_sim
from common import state_labels, quat_conj
from task_math import angle,multiply,relative_goal

RUN=Path('runs/tactile-tracking-followup')
PRIOR=Path('runs/spatial-tactile-online-distillation')
DIAG=Path('runs/tactile-control-diagnostics-20261127')
P0=DIAG/'clones/P1-raw-raw/best.pt'
O2=PRIOR/'online/O2/iter-00400.pt'


def sim(n,seed,tactile,ticks=None,tolerance=5.,geometry='stock'):
    if geometry=='stock':
        return stock_sim(n,seed,tactile,ticks,tolerance)
    from scripts.geometry_precision_ppo import geometry as asset
    original=asset.configure
    def configure(cfg,name):
        size=asset.VARIANTS[name]
        # The measured 72 mm stock collider uses 1.2 stage scale.
        scale=tuple(x/.06 for x in size)
        cfg.object_cfg.spawn=cfg.object_cfg.spawn.replace(scale=scale)
        cfg.goal_object_cfg.markers['goal']=cfg.goal_object_cfg.markers['goal'].replace(scale=scale)
    asset.configure=configure
    try:
        return stock_sim(n,seed,tactile,ticks,tolerance,geometry)
    finally:
        asset.configure=original

ORIENTATION_WIDTH={'quat':4,'vector':3,'sixd':6,'matrix':9,'absolute':8}


def encode_orientation(relative,goal,representation):
    if representation=='quat':
        return relative
    if representation=='absolute':
        return torch.cat((multiply(relative,goal),goal),dim=-1)
    xyz=relative[...,1:]
    if representation=='vector':
        sign=torch.where(relative[...,:1]<0,-1.,1.)
        xyz=xyz*sign
        norm=xyz.norm(dim=-1,keepdim=True)
        return 2*torch.atan2(norm,relative[...,:1]*sign)*xyz/norm.clamp_min(1e-8)
    basis=torch.eye(3,device=relative.device,dtype=relative.dtype).expand(*relative.shape[:-1],3,3)
    q=xyz[...,None,:].expand_as(basis)
    first=2*torch.linalg.cross(q,basis)
    matrix=basis+relative[...,:1,None]*first+torch.linalg.cross(q,first)
    return (matrix[...,:2,:] if representation=='sixd' else matrix).flatten(-2)
