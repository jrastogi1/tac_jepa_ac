"""PhysX contact records in synchronized link and environment frames."""
import argparse
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from shared import FrozenTeacher, atomic, launch, sim
from sensor import points_and_mask,surface_sites
from sensors import LINKS,attach
from scripts.geometry_precision_ppo.geometry import properties
from scripts.tactile_control_diagnostics.evaluate import evaluation_scenario


class ExactContacts:
    def __init__(self,env,palm=True,quantized=False):
        from isaacsim.core.simulation_manager import SimulationManager
        from isaaclab.sim import get_all_matching_child_prims
        from pxr import UsdPhysics
        self.env=env
        body=env.hand.body_names
        palm_names=[k for k in body if k not in LINKS and ('palm' in k or k in ('base_link','base','hand_base','allegro_hand'))]
        if palm and not palm_names:
            remaining=[k for k in body if k not in LINKS]
            if len(remaining)==1:
                palm_names=remaining
        self.names=tuple(LINKS)+tuple(palm_names if palm else ())
        self.ids=[body.index(k) for k in self.names]
        root='/World/envs/env_0/object'
        rigid=get_all_matching_child_prims(root,predicate=lambda x:x.HasAPI(UsdPhysics.RigidBodyAPI),traverse_instance_prims=False)
        if len(rigid)!=1:
            raise RuntimeError('Expected exactly one rigid cube body')
        collider='/World/envs/env_*/object'+rigid[0].GetPath().pathString[len(root):]
        physics=SimulationManager.get_physics_sim_view()
        self.views=[attach(env)[0]]
        if palm and palm_names:
            view=physics.create_rigid_contact_view(collider,
                filter_patterns=[f'/World/envs/env_*/Robot/{k}' for k in palm_names],max_contact_data_count=32*env.num_envs)
            if view.filter_count!=len(palm_names):
                raise RuntimeError('Palm contact filter count differs from the declared links')
            self.views.append(view)
        self.sites=torch.as_tensor(surface_sites(env.sim.stage,19),device=env.device,dtype=torch.float32) if quantized else None

    def read(self,slots=None):
        from isaaclab.utils.math import quat_apply, quat_apply_inverse
        env=self.env
        groups=[]
        matrix=self.views[0].get_contact_force_matrix(dt=env.physics_dt)
        for view in self.views:
            weight,point,normal,_,count,start=view.get_contact_data(dt=env.physics_dt)
            p,valid=points_and_mask(point,count,start)
            n,_=points_and_mask(normal,count,start)
            w,_=points_and_mask(weight.reshape(-1),count,start)
            groups.append((p,n,w,valid))
        maximum=max(row[-1].shape[2] for row in groups)
        def expand(x):
            if x.shape[2]==maximum:
                return x
            return torch.cat((x,x.new_zeros((*x.shape[:2],maximum-x.shape[2],*x.shape[3:]))),dim=2)
        p,n,w,mask=(torch.cat(tuple(expand(x) for x in column),dim=1) for column in zip(*groups))
        raw_negative=((w< -1e-6)&mask).sum()
        raw_pairs=mask.sum()
        signed=w
        w=w.abs()
        origin=env.scene.env_origins[:,None,:]
        link=env.hand.data.body_link_pos_w[:,self.ids]-origin
        q=env.hand.data.body_link_quat_w[:,self.ids]
        p=p-origin[:,:,None]
        qv=q[:,:,None].expand(*mask.shape,4)
        mask &= w>1e-6
        local=quat_apply_inverse(qv,(p-link[:,:,None]).contiguous())
        normal_local=quat_apply_inverse(qv,n.contiguous())
        local=torch.where(mask[...,None],local,0.)
        normal_local=torch.where(mask[...,None],normal_local,0.)
        roundtrip=(quat_apply(qv,local)+link[:,:,None]-p).abs().masked_fill(~mask[...,None],0.).amax()
        normal_rt=(quat_apply(qv,normal_local)-n).abs().masked_fill(~mask[...,None],0.).amax()
        distances=torch.zeros_like(w)
        if self.sites is not None:
            diff=(local[:,:16,:,None]-self.sites[None,:,None]).square().sum(-1)
            dist,idx=diff.min(-1)
            distances[:,:16]=dist.sqrt()
            sites=self.sites[torch.arange(16,device=q.device)[None,:,None],idx]
            quantized=torch.cat((sites,local[:,16:]),dim=1)
        else:
            quantized=local
        p=torch.where(mask[...,None],p,0.)
        n=torch.where(mask[...,None],n,0.)
        w=torch.where(mask,w,0.)
        signed=torch.where(mask,signed,0.)
        if slots:
            if mask.shape[-1]>slots:
                raise RuntimeError(f'Record needs {mask.shape[-1]} pairs per link, allocated {slots}')
            def pad(x):
                padding=x.new_zeros((*x.shape[:2],slots-x.shape[2],*x.shape[3:]))
                return torch.cat((x,padding),dim=2)
            p,n,w,mask,local,normal_local,quantized,distances,signed=(
                pad(x) for x in (p,n,w,mask,local,normal_local,quantized,distances,signed))
        snapped=quat_apply(q[:,:,None].expand(*mask.shape,4),quantized)+link[:,:,None]
        return p,n,w,mask,dict(local=local,normal_local=normal_local,snapped=snapped,distance=distances,
                               link=link,link_q=q,roundtrip=roundtrip,normal_roundtrip=normal_rt,
                               raw_negative=raw_negative,raw_pairs=raw_pairs,force_matrix_max=matrix.abs().amax(),
                               signed_weight=signed)


def dimensions(env):
    from pxr import UsdGeom,UsdPhysics
    measurement=properties(env)
    colliders=measurement['collision']
    if len(colliders)!=1:
        raise RuntimeError(f'Analytic cuboid needs one verified collider: {colliders}')
    prim=env.sim.stage.GetPrimAtPath(colliders[0]['prim'])
    if prim.IsA(UsdGeom.Mesh):
        pts=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),dtype=float)
    elif prim.IsA(UsdGeom.Cube):
        corners=np.meshgrid(*[[-1.,1.]]*3)
        pts=np.stack(corners,axis=-1).reshape(-1,3)*UsdGeom.Cube(prim).GetSizeAttr().Get()/2
    else:
        raise RuntimeError(f'Expected a cube or box mesh collider: {prim.GetTypeName()}')
    rigid=prim
    while rigid and not rigid.HasAPI(UsdPhysics.RigidBodyAPI):
        rigid=rigid.GetParent()
    if not rigid:
        raise RuntimeError('Collider has no rigid-body ancestor')
    cache=UsdGeom.XformCache()
    shape=np.array(cache.GetLocalToWorldTransform(prim))
    root=np.array(cache.GetLocalToWorldTransform(rigid))
    # Use authored vertices and apply each world transform once. Bounding boxes can
    # carry a separate transform that otherwise leads to counting asset scale twice.
    basis=root[:3,:3]/np.linalg.norm(root[:3,:3],axis=-1,keepdims=True)
    physical=(pts@shape[:3,:3]+shape[3,:3]-root[3,:3])@basis.T
    dims=np.ptp(physical,axis=0).tolist()
    measurement['measured_body_frame_dimensions_m']=dims
    measurement['measured_body_frame_center_m']=((physical.min(0)+physical.max(0))/2).tolist()
    if not all(.02<v<.09 for v in dims):
        raise RuntimeError(f'Unexpected collision dimensions: {dims}')
    return dims,measurement


def main(a):
    torch.set_num_threads(2)
    ix=a.index if a.index is not None else int(os.getenv('SLURM_ARRAY_TASK_ID','0'))
    if a.matrix:
        import json
        case=json.loads(a.matrix.read_text())[ix]
        a.geometry,a.mode,ix=case
    out=a.output/a.geometry/a.mode/f'shard-{ix:03d}'
    if (out/'complete.json').exists():
        return
    out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    seed,_,ax,deg,labels=evaluation_scenario(dict(panel='random-180' if a.mode=='half-turn' else 'distill',
               shard=ix,n=a.envs,ticks=a.ticks,seed_offset=115_000+300*(['teacher','half-turn','recovery','controlled'].index(a.mode))))
    env,vec=sim(len(deg),seed,True,a.ticks,geometry=a.geometry)
    device=env.device
    env.evaluation=(torch.as_tensor(ax,device=device,dtype=torch.float32),
                    torch.as_tensor(np.deg2rad(deg),device=device,dtype=torch.float32))
    model=FrozenTeacher().eval().to(device)
    contact=ExactContacts(env,palm=True,quantized=True)
    dims,collider=dimensions(env)
    vec.reset()
    initial_nominal=env.in_hand_pos.clone()
    obs=vec.get_observations()['policy']
    rng=torch.Generator(device=device).manual_seed(seed+22)
    n=len(deg)
    alive=torch.ones(n,device=device,dtype=torch.bool)
    started_reset=alive.clone()
    records={}
    rt=[]
    raw=[]
    ticks=[]
    def capture(error,award,sat,tracking):
        ticks.append(torch.stack((error,award,env.reset_terminated,alive),dim=-1).cpu().numpy())
    env.capture=capture
    with torch.inference_mode():
        for i in range(a.ticks):
            p,normal,w,mask,extra=contact.read(a.slots)
            mask &= ~started_reset[:,None,None]
            row=dict(point=p,normal=normal,weights=w,mask=mask,q=obs[:,35:39],position=obs[:,32:35],
                     angular_velocity=obs[:,42:45]/.2,active=alive.clone(),goal=obs[:,48:52],
                     common=obs[:,:32],previous_action=obs[:,108:124].clamp(-1,1),targets=obs[:,124:140],
                     **{k:extra[k] for k in ('local','normal_local','snapped','distance','link','link_q','signed_weight')})
            rt.append((float(extra['roundtrip']),float(extra['normal_roundtrip'])))
            raw.append((int(extra['raw_negative']),int(extra['raw_pairs']),float(extra['force_matrix_max'])))
            for k,v in row.items():
                value=v.cpu().numpy()
                if k in ('point','normal','local','normal_local','snapped','distance','weights','signed_weight'):
                    value=value.astype(np.float16)
                records.setdefault(k,[]).append(value.copy())
            action=model(obs)
            if (a.mode=='recovery' and 10<=i<25) or (a.mode=='controlled' and 40<=i<170):
                amplitude=.22 if a.mode=='recovery' else .06
                action=action.clamp(-1,1)+amplitude*torch.randn(action.shape,device=device,generator=rng)
            new,_,done,_=vec.step(action)
            alive &= ~done.bool()
            started_reset=done.bool()
            obs=new['policy']
    arrays={k:np.stack(v) for k,v in records.items()}
    mask=arrays['mask']&arrays['active'][...,None,None]
    from geometric import sdf,quat_rotate
    pos=torch.as_tensor(arrays['point'],dtype=torch.float32)
    q=torch.as_tensor(arrays['q'])
    xyz=torch.as_tensor(arrays['position'])
    b=torch.tensor(dims)/2
    center=quat_rotate(q[:,:,None,None],pos-xyz[:,:,None,None],inverse=True)
    d=sdf(center,b)[torch.as_tensor(mask)]
    face=(center.abs()-b).argmax(-1)
    near=(center.abs()-b).topk(2,dim=-1).values
    flat=mask&(near[...,0]-near[...,1]>.003).numpy()
    world_normal=quat_rotate(q[:,:,None,None],torch.nn.functional.one_hot(face,3)*torch.sign(center))
    cosine=(world_normal*torch.as_tensor(arrays['normal'],dtype=torch.float32)).sum(-1)[torch.as_tensor(flat)]
    palm=mask[:,:,16:].any(axis=(2,3)) if len(contact.names)>16 else np.zeros(mask.shape[:2],bool)
    trace=np.stack(ticks)
    active=arrays['active']
    held=trace[-1,:,3].astype(bool)&~trace[-1,:,2].astype(bool)
    numerics=dict(position_roundtrip_m=max(a[0] for a in rt),normal_roundtrip=max(a[1] for a in rt))
    info=dict(geometry=a.geometry,mode=a.mode,seed=seed,n=n,ticks=a.ticks,dimensions_m=dims,asset=collider,
              links=list(contact.names),palm_identified=len(contact.names)>16,palm_active_frames=int(palm.sum()),
              palm_episodes=int(palm.any(0).sum()),per_link_present=mask.any(3).sum((0,1)).tolist(),
              exact_observations=int(mask.sum()),active_frames=int(active.sum()),terminal=int((held&(trace[-1,:,0]<=math.radians(5))).sum()),
              drop=int(trace[...,2][active].sum()),contact_face_cosine_mean=float(cosine.mean()) if len(cosine) else None,
              fraction_negative_face_normals=float((cosine<0).float().mean()) if len(cosine) else None,
              truth_surface_abs_mean_m=float(d.abs().mean()) if len(d) else None,
              truth_surface_abs_p95_m=float(torch.quantile(d.abs(),.95)) if len(d) else None,
              assignment_mm_per_link=[float(1000*arrays['distance'][:,:,k][mask[:,:,k]].astype(np.float32).mean())
                                        if mask[:,:,k].any() else None for k in range(16)],
              negative_raw_normal_force_count=sum(z[0] for z in raw),all_raw_pairs=sum(z[1] for z in raw),
              force_matrix_max_N=max(z[2] for z in raw),
              elapsed_seconds=time.monotonic()-start,**numerics)
    if not mask.any() or numerics['position_roundtrip_m']>1e-4 or numerics['normal_roundtrip']>1e-4:
        raise RuntimeError(f'Contact audit numerics failed: {info}')
    np.savez_compressed(out/'contacts.npz',**arrays,trace=trace,nominal=initial_nominal.cpu().numpy(),
                       requested_deg=deg,categories=labels)
    atomic(out/'complete.json',info)
    print(info,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--geometry',default='stock')
    p.add_argument('--mode',choices=('teacher','half-turn','recovery','controlled'),default='teacher')
    p.add_argument('--matrix',type=Path)
    p.add_argument('--envs',type=int,default=64)
    p.add_argument('--ticks',type=int,default=300)
    p.add_argument('--slots',type=int,default=6)
    p.add_argument('--index',type=int)
    launch(main,p.parse_args())
