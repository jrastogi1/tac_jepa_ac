"""Calibrated RGB-only stock-cube pose audit with a training-only hue map."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial.transform import Rotation

from scripts.progressive_masking_lewm.offline import DATA, atomic, read
from scripts.active_tactile_stage1.data import load

SIDE=.036
PALETTE=np.array([[0.,1,0],[0.,0,1],[1.,0,0],[0.,1,1],[1.,1,0],[1.,1,1]])
NORMALS=np.concatenate((np.eye(3),-np.eye(3)))
EYES=np.array([[.30,-.42,.83],[-.33,-.43,.68]])
FOCUS=np.array([0.,-.16,.53])
FOCAL=128*28/21


def camera_rig(eyes):
    eyes=np.asarray(eyes)
    back=eyes-FOCUS
    back/=np.linalg.norm(back,axis=-1,keepdims=True)
    right=np.cross([0.,0.,1.],back)
    right/=np.linalg.norm(right,axis=-1,keepdims=True)
    return eyes,np.stack((right,-np.cross(back,right),-back),axis=-1)


DEFAULT_RIG=camera_rig(EYES)
EXTRA_EYES=((.01,.17,.89),(-.18,-.12,1.03))
FOUR_VIEW_RIG=camera_rig(np.concatenate((EYES,EXTRA_EYES)))


def hue(frames):
    x=frames.astype(np.float32)
    bright=x.max(-1)
    scaled=x/np.maximum(bright[...,None],1)
    cost=((scaled[...,None,:]-PALETTE)**2).sum(-1)
    best=cost.argmin(-1)
    # The stock cube texture is unlit in this renderer. The hand's green
    # fingertips are shaded and substantially dimmer than the cube faces.
    return np.where((bright>=245)&(cost.min(-1)<.10),best,-1)


def rays(yx,view,rig=DEFAULT_RIG):
    y,x=yx.T
    direction=np.stack(((x+.5-64)/FOCAL,(y+.5-64)/FOCAL,np.ones_like(x)),1)
    return direction @ rig[1][view].T


def center_guess(hues,rig=DEFAULT_RIG):
    vectors=[]
    planes=[]
    for view,image in enumerate(hues):
        yx=np.argwhere(image>=0)
        if len(yx)<10:
            continue
        direction=rays(yx.mean(0,keepdims=True),view,rig)[0]
        direction/=np.linalg.norm(direction)
        proj=np.eye(3)-direction[:,None]*direction
        planes.append(proj)
        vectors.append(proj@rig[0][view])
    if len(vectors)<2:
        return FOCUS.copy()
    return np.linalg.solve(sum(planes),sum(vectors))


def collect(hues,frames=None,rig=DEFAULT_RIG):
    out=[[],[],[],[],[],[]]
    for view,image in enumerate(hues):
        for color in range(6):
            coords=np.argwhere(image==color)
            if len(coords)<4:
                continue
            for yx in (coords[np.linspace(0,len(coords)-1,min(len(coords),32),dtype=int)],):
                out[0].append(rays(yx,view,rig))
                out[1].append(np.repeat(rig[0][view,None],len(yx),axis=0))
                out[2].append(np.full(len(yx),color))
                out[3].append(np.full(len(yx),-1))
                out[4].append(np.zeros(len(yx),bool))
                out[5].append(np.zeros(len(yx),bool))
        for shift in (0,1):
            a=np.take(image,np.arange(127),axis=shift)
            b=np.take(image,np.arange(1,128),axis=shift)
            for color in range(6):
                for other in range(color+1,6):
                    match=((a==color)&(b==other))|((a==other)&(b==color))
                    coords=np.argwhere(match).astype(float)
                    if len(coords)<2:
                        continue
                    coords=coords[np.linspace(0,len(coords)-1,min(len(coords),20),dtype=int)]
                    coords[:,shift]+=.5
                    out[0].append(rays(coords,view,rig))
                    out[1].append(np.repeat(rig[0][view,None],len(coords),axis=0))
                    out[2].append(np.full(len(coords),color))
                    out[3].append(np.full(len(coords),other))
                    out[4].append(np.ones(len(coords),bool))
                    out[5].append(np.zeros(len(coords),bool))
            if frames is not None:
                background=(frames[view]==[22,24,29]).all(-1)
                bg0=np.take(background,np.arange(127),axis=shift)
                bg1=np.take(background,np.arange(1,128),axis=shift)
                for color in range(6):
                    coords=np.argwhere(((a==color)&bg1)|((b==color)&bg0)).astype(float)
                    if len(coords)<2:
                        continue
                    coords=coords[np.linspace(0,len(coords)-1,min(len(coords),32),dtype=int)]
                    coords[:,shift]+=.5
                    out[0].append(rays(coords,view,rig))
                    out[1].append(np.repeat(rig[0][view,None],len(coords),axis=0))
                    out[2].append(np.full(len(coords),color))
                    out[3].append(np.full(len(coords),-1))
                    out[4].append(np.zeros(len(coords),bool))
                    out[5].append(np.ones(len(coords),bool))
    return [np.concatenate(x) for x in out] if out[0] else None


def fit_hue_map(rows):
    scores=np.zeros((6,6))
    for row in rows:
        data=load(row["path"])
        for index in range(0,row["frames"],55):
            hues=hue(data["rgb"][index])
            center=center_guess(hues)
            rot=Rotation.from_quat(data["world"][index],scalar_first=True).as_matrix()
            for view,view_hue in enumerate(hues):
                origin=(EYES[view]-center)@rot
                for color in range(6):
                    coords=np.argwhere(view_hue==color)
                    if len(coords)<10:
                        continue
                    mid=coords.mean(0,keepdims=True)
                    direction=(rays(mid,view)@rot)[0]
                    for i,normal in enumerate(NORMALS):
                        origin_cos=origin@normal
                        if origin_cos<=SIDE or direction@normal>=0:
                            continue
                        x=origin+((SIDE-origin_cos)/(direction@normal))*direction
                        exceed=np.maximum(abs(x)-SIDE,0)
                        leeway=.005+(np.linalg.norm(exceed))
                        scores[color,i]+=len(coords)**.5/(1+(leeway/.019)**2)
    color,face=linear_sum_assignment(scores,maximize=True)
    assert np.array_equal(color,np.arange(6))
    return NORMALS[face],scores


def solve(frame, face, previous=None, learned=None, silhouette=False, continuity=False, rig=DEFAULT_RIG):
    hues=hue(frame)
    inputs=collect(hues,frame if silhouette else None,rig)
    if inputs is None:
        return previous, None
    d,eye,color,other,edge,boundary=inputs
    normal=face[color]
    # Intersections on shared color boundaries constrain two known cube faces.
    shared=face[other[edge]]
    usable=abs((shared*normal[edge]).sum(1))<.1
    edge_ids=np.flatnonzero(edge)[usable]
    other_normal=shared[usable]
    center=center_guess(hues,rig)
    if not np.isfinite(center).all() or np.linalg.norm(center-FOCUS)>.25:
        center=FOCUS.copy()
    visual_center=center.copy()

    def residual(rotation,position,edge_weight=3.):
        origin=(eye-position)@rotation
        direction=d@rotation
        proj=(origin*normal).sum(1)
        slope=(direction*normal).sum(1)
        t=(SIDE-proj)/np.minimum(slope,-.03)
        local=origin+t[:,None]*direction
        outside=np.maximum(abs(local)-SIDE,0)
        edge_loss=(local[edge_ids]*other_normal).sum(1)-SIDE
        back=np.maximum(SIDE-proj,0)
        line_dist=np.where(abs(normal[boundary])>.1,np.inf,abs(abs(local[boundary])-SIDE))
        silhouette_loss=line_dist.min(-1) if len(line_dist) else np.empty(0)
        penalty=np.empty(0)
        if continuity and previous is not None:
            delta=Rotation.from_matrix(rotation@previous[0].T).as_rotvec()
            weights=np.sqrt(max(1.,len(d)/24))
            penalty=np.r_[.022*delta, .75*(position-previous[1])]*weights
        return np.r_[outside.ravel(),back*.7,edge_weight*edge_loss,2.5*silhouette_loss,
                     (position-visual_center)*.35,penalty]

    if previous is None and learned is None:
        pool=Rotation.random(96,random_state=np.random.default_rng(1123)).as_matrix()
        ranks=np.array([np.mean(residual(rot,center)**2) for rot in pool])
        candidates=[(pool[j],center) for j in ranks.argsort()[:5]]
    else:
        candidates=[]
        if learned is not None and (not continuity or previous is None or
                Rotation.from_matrix(learned@previous[0].T).magnitude()<.65):
            candidates.append((learned,center))
        if previous is not None:
            candidates.append(previous)
    result=None
    for rot,start in candidates:
        def objective(x):
            candidate=Rotation.from_rotvec(x[:3]).as_matrix()@rot
            return residual(candidate,start+x[3:])
        angle_limit=.35 if continuity and previous is not None else 1.35
        ls=least_squares(objective,np.zeros(6),
           bounds=([-angle_limit]*3+[-.065]*3,[angle_limit]*3+[.065]*3),
           loss="soft_l1",f_scale=.007,max_nfev=28)
        estimate=(Rotation.from_rotvec(ls.x[:3]).as_matrix()@rot,start+ls.x[3:])
        if result is None or ls.cost<result[0]:
            result=(ls.cost,estimate)
    return result[1],dict(residual=float(np.sqrt(2*result[0]/len(residual(*result[1])))),
                          pixels=len(d),interface_pixels=len(edge_ids))


def run(out,episodes,stride,ticks,prior=None,silhouette=False):
    out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(477812)
    train=list(rng.choice(read(DATA/"train-split.json"),36,replace=False))
    val=list(rng.choice(read(DATA/"validation-split.json"),episodes,replace=False))
    face,evidence=fit_hue_map(train)
    if prior is not None:
        from .probe import PoseProbe
        import torch
        torch.set_num_threads(2)
        sensor=PoseProbe(read(DATA/"stats.json"),False).eval()
        sensor.load_state_dict(torch.load(prior,map_location="cpu",weights_only=True)["model"])
    atomic(out/"palette.json",dict(rgb=PALETTE.tolist(),normals=face.tolist(),scores=evidence.tolist()))
    rows=[]
    for track,row in enumerate(val):
        path=out/f"track-{track:03}.json"
        if path.exists():
            rows.extend(read(path));continue
        truth=load(row["path"])
        estimate=None
        reset=None
        track_rows=[]
        for i in range(0,min(row["frames"],ticks),stride):
            initial=None
            if prior is not None:
                with torch.no_grad():
                    import torch
                    from scripts.active_tactile_stage1.model import matrix
                    kin=np.concatenate([truth[k][i] for k in ("joint_pos","joint_vel","previous")])
                    pose,_,_=sensor(dict(rgb=torch.from_numpy(truth["rgb"][[i,i]])[None],
                         touch=torch.from_numpy(truth["f6"][[i,i]])[None],
                         kin=torch.from_numpy(np.stack((kin,kin)))[None]))
                    initial=matrix(pose)[0,0].numpy()
            estimate,diagnostics=solve(truth["rgb"][i],face,estimate,initial,silhouette)
            if estimate is None or diagnostics is None:
                continue
            r,p=estimate
            if reset is None:
                reset=r
            actual=Rotation.from_quat(truth["world"][i],scalar_first=True).as_matrix()
            absolute=float(np.rad2deg(Rotation.from_matrix(r@actual.T).magnitude()))
            accum=Rotation.from_quat(truth["accum"][i],scalar_first=True).as_matrix()
            error=float(np.rad2deg(Rotation.from_matrix(r@reset.T@accum.T).magnitude()))
            moving=float(np.rad2deg(Rotation.from_matrix(accum).magnitude()))
            track_rows.append(dict(episode=row["episode"],tick=i,error=error,absolute_error=absolute,
                                   truth_motion=moving,**diagnostics))
        atomic(path,track_rows)
        rows.extend(track_rows)
        print(track,np.median([r["error"] for r in track_rows]) if track_rows else None,flush=True)
    x=np.array([r["error"] for r in rows if r["tick"]>0])
    large=np.array([r["error"] for r in rows if r["truth_motion"]>=20])
    report=dict(n=len(x),median=float(np.median(x)),mean=float(x.mean()),p90=float(np.quantile(x,.9)),
                within5=float((x<=5).mean()),large_n=len(large),
                large_median=float(np.median(large)) if len(large) else None)
    atomic(out/"complete.json",report)
    print(report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--episodes",type=int,default=24)
    p.add_argument("--stride",type=int,default=16)
    p.add_argument("--ticks",type=int,default=160)
    p.add_argument("--prior",type=Path)
    p.add_argument("--silhouette",action="store_true")
    a=p.parse_args()
    run(a.output,a.episodes,a.stride,a.ticks,a.prior,a.silhouette)
