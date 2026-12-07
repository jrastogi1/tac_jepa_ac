"""Shared simulator adapters for the GAWM single-GPU campaign."""
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"scripts/tactile_motion_tracking"))
from common_motion import atomic, launch, sim, FrozenTeacher, multiply, quat_conj
from sensor import Contact

from jepa_tactile.tactile_gawm.model import columns, relative, quaternion_matrix

TEACHER=Path("runs/four-workstreams-v2/B/training/B2-native/checkpoints/update-20250.pt")
TICKS=600


def goal_bank(rng,count,kind):
    axes=rng.normal(size=(count,3))
    axes/=np.linalg.norm(axes,axis=-1,keepdims=True)
    haar=rng.normal(size=(count,4))
    haar/=np.linalg.norm(haar,axis=-1,keepdims=True)
    angle=2*np.arccos(np.abs(haar[:,0]))
    if kind in ("general","mixed","perturbed","successive","probe"):
        mix=rng.random(count)<.5
        angle[mix]=rng.uniform(0,np.pi,size=mix.sum())
    elif kind in ("large","half-turn"):
        angle=rng.uniform(np.deg2rad(120),np.pi,size=count)
        angle[:count if kind=="half-turn" else (count+1)//2]=np.pi
    elif kind in ("small","hold"):
        angle=rng.uniform(np.deg2rad(1),np.deg2rad(15),size=count)
        angle[:count if kind=="hold" else count//2]=0
    elif kind=="polar":
        signs=np.where(axes[:,2]>=0,1,-1)
        axes[:,2]=rng.uniform(.8,1.,count)*signs
        axes[:,:2]*=np.sqrt(1-axes[:,2,None]**2)/np.linalg.norm(axes[:,:2],axis=-1,keepdims=True)
    elif kind!="haar":
        raise ValueError(kind)
    return axes,np.rad2deg(angle)


def requests(axes,angles,device):
    axis=torch.as_tensor(axes,device=device,dtype=torch.float32)
    half=torch.as_tensor(np.deg2rad(angles)/2,device=device,dtype=torch.float32)[:,None]
    return torch.cat((half.cos(),axis*half.sin()),-1)


@torch.inference_mode()
def reset_scene(env,vec,axes,angles,seed,successive=False):
    axis=torch.as_tensor(axes,device=env.device,dtype=torch.float32)
    rad=torch.as_tensor(np.deg2rad(angles),device=env.device,dtype=torch.float32)
    env.evaluation=(axis,rad)
    env.excursion_limit=.1
    env.tolerance=np.deg2rad(5.)
    env.required=30
    vec.seed(seed)
    vec.reset()
    if successive:
        env.fixed.fill_(False)
        env.evaluation=None
    return env.object_rot.clone(),env.object_pos.clone()


def labels(env,origin,position):
    orientation=columns(relative(env.object_rot,origin))
    # Joint labels remain in physical units. The diagnostic path standardizes separately.
    vector=torch.cat((orientation,env.object_pos-position,env.object_angvel,env.object_linvel,
                      env.hand_dof_pos,env.hand_dof_vel),-1)
    return vector


def permitted_diagnostics(env,origin):
    return torch.cat((env.hand_dof_pos,env.hand_dof_vel,columns(relative(env.object_rot,origin))),-1)
