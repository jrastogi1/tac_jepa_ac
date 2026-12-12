"""Reset-disjoint selections and persistent episode lanes."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from scripts.progressive_masking_lewm.offline import DATA, read
from scripts.active_tactile_stage1.data import load
from scripts.active_tactile_stage1.model import rotation
from scripts.reorientation_diagnostics.probe import DIVERSE

COHORTS=("expert","exploratory","active_rotation","action_diverse")
AP=Path("/fs/nexus-scratch/shane10j/ap-teacher-qualification")
FIELDS=("rgb","f6","joint_pos","joint_vel","previous","world","geometric","position","increment",
        "accum","angular","linear")


def pools(split):
    rows=read(DATA/f"{split}-split.json")
    return ([r for r in rows if r["group"]=="broad" and r["angle"]<120],
            [r for r in rows if r["group"]=="explore"],
            [r for r in rows if r["group"]=="broad" and r["angle"]>=120],
            read(DIVERSE)[split])


@lru_cache(maxsize=64)
def episode(path):
    raw=load(path)
    if "geometric" not in raw:
        # Diverse trajectories share the calibrated fixed hand frame with Stage 1.
        w,g=reference_palm()
        raw["geometric"]=matrix_quaternion(g @ w.T @ rotation(torch.from_numpy(raw["world"])))
    if "angular" not in raw:
        from scipy.spatial.transform import Rotation
        raw["angular"]=(Rotation.from_quat(raw["increment"],scalar_first=True).as_rotvec()*30).astype("float32")
    if "linear" not in raw:
        world,palm_object=reference_palm()
        palm=world @ palm_object.T
        raw["linear"]=(np.diff(raw["position"],axis=0,prepend=raw["position"][:1])@palm.numpy().T)*30
    return {k:torch.as_tensor(raw[k]) for k in FIELDS}


@lru_cache(maxsize=1)
def reference_palm():
    raw=load(pools("train")[0][0]["path"])
    return tuple(rotation(torch.from_numpy(raw[k][0])) for k in ("world","geometric"))


def matrix_quaternion(value):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(value.numpy()).as_quat(scalar_first=True).astype("float32")


def labels(batch):
    return {name:rotation(batch[key]) if name in ("absolute","geometry","incremental") else batch[key].float()
            for name,key in (("absolute","world"),("geometry","geometric"),("incremental","increment"),
                             ("position","position"),("angular","angular"),("linear","linear"))}


def tensor_batch(items, offsets, steps, device):
    ids=[torch.arange(start,start+steps) for start in offsets]
    valid=torch.stack([i<len(x["world"]) for x,i in zip(items,ids)]).to(device)
    vals={k:torch.stack([x[k][i.clamp_max(len(x[k])-1)] for x,i in zip(items,ids)]).to(device)
          for k in FIELDS}
    return vals,valid


class Lanes:
    def __init__(self):
        self.rng=np.random.default_rng(31465)
        self.pools=pools("train")
        self.offset=[0]*16
        self.items=[None]*16

    def next(self):
        new=[]
        for i,item in enumerate(self.items):
            restart=item is None or self.offset[i]>=len(item["world"])
            if restart:
                candidates=self.pools[i%4]
                row=candidates[int(self.rng.integers(len(candidates)))]
                raw=episode(row["path"])
                # Keep causal prefixes. Limit stationary post-goal tails.
                moving=raw["increment"][:,0].abs()<.99996
                last=int(moving.nonzero()[-1])+1 if moving.any() else 0
                end=min(len(moving),max(96,last+32))
                self.items[i]={k:v[:end] for k,v in raw.items()}
                self.offset[i]=0
                if not hasattr(self,"masks"):
                    self.masks=[None]*16
                self.masks[i]=(int(self.rng.integers(2**31)),int(self.rng.integers(5)))
            new.append(restart)
        offsets=self.offset.copy()
        self.offset=[v+64 for v in self.offset]
        return self.items,offsets,new,self.masks


def banks():
    rng=np.random.default_rng(66831)
    probe=[(COHORTS[i],r["path"],None) for i,p in enumerate(pools("train")) for r in rng.choice(p,12,replace=False)]
    test=[]
    for i,c in enumerate(COHORTS):
        meta=read(AP/"offline"/f"{i}-00.json")
        for lane,path in enumerate(meta["paths"]):
            test.append((c,path,(i,lane)))
    return probe,test


@lru_cache(maxsize=64)
def held_episode(path):
    raw=load(path)
    raw["geometric"]=matrix_quaternion(rotation(torch.from_numpy(raw["palm_q"])).transpose(-1,-2) @
                                       rotation(torch.from_numpy(raw["world"])))
    from scipy.spatial.transform import Rotation
    raw["angular"]=(Rotation.from_quat(raw["increment"],scalar_first=True).as_rotvec()*30).astype("float32")
    palm=rotation(torch.from_numpy(raw["palm_q"])).numpy()
    world=np.einsum("tij,tj->ti",palm,raw["position"])+raw["palm_p"]
    raw["linear"]=np.diff(world,axis=0,prepend=world[:1])*30
    return {k:torch.as_tensor(raw[k]) for k in (*FIELDS,"palm_q")}
