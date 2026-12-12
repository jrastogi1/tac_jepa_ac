"""Validate episode integrity and build train-only statistics."""
import argparse
import collections
from pathlib import Path

import numpy as np

from stage1_paths import MODALITIES,atomic,read,sha


def load(path):
    with np.load(path) as f:
        d={k:f[k] for k in f.files}
    for i in range(1,len(d["rgb"])):
        np.add(d["rgb"][i],d["rgb"][i-1],out=d["rgb"][i])
    return d


def split(root):
    m=read(root/"complete.json")
    groups=collections.defaultdict(list)
    for r in m["shards"]:
        groups[r["reset_seed"]].append(r)
    ids=sorted(groups)
    labels=sorted({(e["group"],e["angle"]>179.999) for rows in groups.values() for e in rows})
    counts=np.array([[sum((e["group"],e["angle"]>179.999)==label for e in groups[i])
                      for label in labels] for i in ids])
    total=counts.sum(0)
    n1=round(.8*len(ids)); n2=round(.9*len(ids))
    rng=np.random.default_rng(14042)
    best=None
    # Search grouped assignments so no reset batch crosses a split.
    for _ in range(512):
        candidate=rng.permutation(len(ids))
        parts=np.split(candidate,(n1,n2))
        error=sum(np.square((counts[part].sum(0)-total*len(part)/len(ids))
                            /np.sqrt(total.clip(1))).sum() for part in parts)
        if best is None or error<best[0]:best=(error,candidate)
    seeds=[ids[i] for i in best[1]]
    result={}
    for name,pool in zip(("train","validation","test"),(seeds[:n1],seeds[n1:n2],seeds[n2:])):
        result[name]=[e for seed in pool for e in groups[seed]]
        atomic(root/f"{name}-split.json",result[name])
    return result


def validate(root):
    from scipy.spatial.transform import Rotation
    manifest=read(root/"complete.json")
    splits=split(root)
    training={r["episode"] for r in splits["train"]}
    sums={}
    counts=collections.Counter()
    last_pose_success=collections.Counter()
    contact_variation=collections.defaultdict(list)
    visibility=[]
    seen=set()
    for row in manifest["shards"]:
        path=Path(row["path"])
        assert row["episode"] not in seen and sha(path)==row["sha256"]
        seen.add(row["episode"])
        d=load(path); n=row["frames"]
        assert d["rgb"].shape==(n,2,128,128,3) and d["rgb"].dtype==np.uint8
        assert d["valid"].all() and d["reset"].sum()==1
        assert np.array_equal(d["tick"],np.arange(n))
        assert np.array_equal(d.get("rgb_tick",d["tick"]),d["tick"])
        assert np.array_equal(d["previous"][1:],d["action"][:-1])
        assert not d["terminal"][:-1].any() and not d["drop"][:-1].any()
        assert all(np.isfinite(x).all() for k,x in d.items() if k!="rgb")
        q=Rotation.from_quat(d["world"],scalar_first=True)
        acc=Rotation.from_quat(d["accum"],scalar_first=True)
        delta=Rotation.from_quat(d["increment"],scalar_first=True)
        assert np.max((acc.inv()*(q*q[0].inv())).magnitude())<2e-5
        if n>1:
            assert np.max((delta[1:].inv()*(q[1:]*q[:-1].inv())).magnitude())<2e-5
        counts[row["group"]]+=1
        if not row["drop"] and (acc[-1].inv()*Rotation.from_quat(d["goal"][-1],scalar_first=True)).magnitude()<=np.deg2rad(5):
            last_pose_success[row["group"]]+=1
        mask=d["f6"].reshape(n,144,4)[...,3]>0
        contact_variation[row["group"]].append(int(np.any(mask[1:]!=mask[:-1],axis=1).sum()))
        visibility.append(d["rgb"][::32].std(axis=(2,3,4)).mean(0))
        if row["episode"] not in training:
            continue
        for k in (*MODALITIES,"position","angular","linear"):
            x=d[k].reshape(-1,3).astype(np.float32)/255 if k=="rgb" else d[k].astype(np.float64)
            a=x.sum(0,dtype=np.float64); b=np.square(x).sum(0,dtype=np.float64)
            if k not in sums: sums[k]=[a,b,len(x)]
            else:
                sums[k][0]+=a
                sums[k][1]+=b
                sums[k][2]+=len(x)
    stats={}
    for k,(a,b,n) in sums.items():
        mu=a/n
        sigma=np.sqrt(np.maximum(b/n-mu**2,1e-8)).clip(.008 if k!="rgb" else .01)
        stats[k]=dict(mean=mu.tolist(),std=sigma.tolist())
    atomic(root/"stats.json",stats)
    report=dict(verified=True,episodes=len(seen),transitions=manifest["transitions"],counts=dict(counts),
           split={k:dict(episodes=len(x),groups=dict(collections.Counter(e["group"] for e in x))) for k,x in splits.items()},
           contact_changes={k:float(np.median(x)) for k,x in contact_variation.items()},
           image_spatial_std=np.asarray(visibility).mean(0).tolist(),
           bytes=sum(r["bytes"] for r in manifest["shards"]),
           successes_at_last_recorded_pose={k:last_pose_success[k] for k in counts},
           drops={k:sum(r["drop"] for r in manifest["shards"] if r["group"]==k) for k in counts},
           projected_main_bytes=int(sum(r["bytes"] for r in manifest["shards"])*2048/len(seen)))
    atomic(root/"validation.json",report)
    print(report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    validate(p.parse_args().root)
