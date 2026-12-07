"""Idealized, object-filtered contact measurements for the unchanged stock hand."""
import numpy as np
import torch
from sensors import LINKS, attach, read

RECORD_WIDTHS = {'F0': 0, 'F1': 48, 'F2': 112, 'F3': 96, 'F4': 96,
          'F5': 16*3*4, 'F6': 16*9*4, 'F7': 16*19*4, 'F8': 16*9*4+160}
SELECTED = {'FS10': 10, 'FS50': 50, 'FU50': 50}
WIDTHS = {**RECORD_WIDTHS, **{k:v*4 for k,v in SELECTED.items()}}
SCALES = {'force_N':20.,'position_m':.05,'moment_Nm':1.}


def surface_sites(stage, count):
    from pxr import Usd, UsdGeom, UsdPhysics
    hand=stage.GetPrimAtPath('/World/envs/env_0/Robot')
    cache=UsdGeom.XformCache()
    result=[]
    for name in LINKS:
        link=next(p for p in Usd.PrimRange(hand,Usd.TraverseInstanceProxies()) if p.GetName()==name)
        inverse=np.array(cache.GetLocalToWorldTransform(link).GetInverse())
        pieces=[]
        for child in Usd.PrimRange(link,Usd.TraverseInstanceProxies()):
            if not child.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if child.IsA(UsdGeom.Mesh):
                points=np.asarray(UsdGeom.Mesh(child).GetPointsAttr().Get())
            elif child.IsA(UsdGeom.Cube):
                stations=np.linspace(-1,1,9)
                grid=np.stack(np.meshgrid(stations,stations,stations),-1).reshape(-1,3)
                points=grid[(np.abs(grid)==1).any(-1)]*UsdGeom.Cube(child).GetSizeAttr().Get()/2
            elif child.IsA(UsdGeom.Capsule) or child.IsA(UsdGeom.Sphere):
                capsule=child.IsA(UsdGeom.Capsule)
                shape=UsdGeom.Capsule(child) if capsule else UsdGeom.Sphere(child)
                radius=shape.GetRadiusAttr().Get()
                polar,azimuth=np.meshgrid(np.linspace(0,np.pi,13),np.linspace(0,2*np.pi,24,endpoint=False))
                points=radius*np.stack((np.sin(polar)*np.cos(azimuth),np.sin(polar)*np.sin(azimuth),np.cos(polar)),-1)
                if capsule:
                    points[...,2]+=np.sign(np.cos(polar))*shape.GetHeightAttr().Get()/2
                    points=np.roll(points,'XYZ'.index(shape.GetAxisAttr().Get())-2,axis=-1)
                points=points.reshape(-1,3)
            else:
                continue
            transform=np.array(cache.GetLocalToWorldTransform(child))@inverse
            pieces.append(points@transform[:3,:3]+transform[3,:3])
        if not pieces:
            raise RuntimeError(f'No supported collision surfaces for {name}')
        points=np.unique(np.concatenate(pieces),axis=0)
        if len(points)<count:
            raise RuntimeError(f'Only {len(points)} surface vertices for {name}')
        first=np.argmin(np.linalg.norm(points-points.mean(0),axis=-1))
        chosen=[first]
        distance=np.linalg.norm(points-points[first],axis=-1)
        for _ in range(count-1):
            index=int(np.argmax(distance))
            chosen.append(index)
            distance=np.minimum(distance,np.linalg.norm(points-points[index],axis=-1))
        result.append(points[chosen])
    return np.stack(result)


def points_and_mask(values, counts, starts, limit=0):
    cap=max(1,int(counts.max()))
    if limit and cap>limit:
        raise RuntimeError(f'Contact pair count {cap} exceeds validated limit {limit}')
    offsets=torch.arange(cap,device=counts.device)
    valid=offsets<counts[...,None]
    slots=(starts[...,None]+offsets).long().clamp(0,len(values)-1)
    if not len(values):
        shape=(*slots.shape,*values.shape[1:])
        return values.new_zeros(shape),valid
    return values[slots],valid


def bin_regions(points, forces, valid, sites):
    distance=(points.unsqueeze(-2)-sites[None,:,None]).square().sum(-1)
    indices=distance.argmin(-1)
    output=forces.new_zeros((*forces.shape[:2],sites.shape[1],4))
    values=torch.cat((forces,valid.unsqueeze(-1).to(forces.dtype)),-1)
    output.scatter_add_(2,indices.unsqueeze(-1).expand_as(values),values)
    output[...,3].clamp_max_(1)
    return output


class Contact:
    def __init__(self,env,variants,sites=None,selected=None,*,corrected_centroid=False):
        self.env=env
        self.variants=set(variants)-{'F0'}
        self.selection={}
        for key in self.variants&SELECTED.keys():
            if selected is None or len(selected[key])!=SELECTED[key]:
                raise ValueError(f'{key} requires a frozen site-selection manifest')
            self.selection[key]=torch.tensor(selected[key],device=env.device)
        if self.selection:
            self.variants.add('F7')
        self.sensor=attach(env) if self.variants else None
        self.indices=[env.hand.body_names.index(name) for name in LINKS]
        self.needs_detail=bool(self.variants-{'F1'})
        self.corrected_centroid=corrected_centroid
        spatial=self.variants&{'F5','F6','F7','F8'}
        self.site_layouts={}
        if spatial:
            layout=surface_sites(env.sim.stage,19) if sites is None else sites
            self.site_layouts={k:torch.as_tensor(layout[:,:n],device=env.device,dtype=torch.float32)
                               for k,n in (('F5',3),('F6',9),('F7',19)) if k in spatial or (k=='F6' and 'F8' in spatial)}
        self.diagnostics={}

    def sample(self):
        from isaaclab.utils.math import quat_apply_inverse
        entries={}
        if not self.sensor:
            return entries
        world=read(self.sensor)
        entries['F1']=world.flatten(1)/SCALES['force_N']
        if not self.needs_detail:
            return entries
        view,dt,n=self.sensor
        weights,points,normals,_,counts,starts=view.get_contact_data(dt=dt)
        # PhysX describes each pair as object versus a named link.
        point,mask=points_and_mask(points,counts,starts)
        normal,_=points_and_mask(normals,counts,starts)
        weight,_=points_and_mask(weights.reshape(-1),counts,starts)
        weight=torch.where(mask,weight,0)
        link_pos=self.env.hand.data.body_link_pos_w[:,self.indices]
        link_q=self.env.hand.data.body_link_quat_w[:,self.indices]
        rotation=link_q[:,:,None,:].expand(-1,-1,point.shape[2],-1)
        local=quat_apply_inverse(rotation,(point-link_pos[:,:,None]).contiguous())
        local=torch.where(mask[...,None],local,0.)
        forces=quat_apply_inverse(rotation,(normal*weight[...,None]).contiguous())
        forces=torch.where(mask[...,None],forces,0.)
        force_sum=forces.sum(2)
        # Opt in for new experiments. Legacy checkpoint reproduction uses the original features.
        center_weight=torch.where(weight < -1e-6,-weight,0.) if self.corrected_centroid else weight
        center_total=center_weight.sum(2)
        centroid=(local*center_weight[...,None]).sum(2)/center_total.clamp_min(1e-8)[...,None]
        present=(center_total>0).unsqueeze(-1)
        centroid=torch.where(present,centroid,0.)
        moment=torch.linalg.cross(local,forces).sum(2)
        result=entries['F1']
        center=torch.cat((present.to(world.dtype),centroid/SCALES['position_m']),-1).flatten(1)
        entries['F2']=torch.cat((result,center),-1)
        entries['F3']=torch.cat((result,moment.flatten(1)/SCALES['moment_Nm']),-1)
        if self.variants&{'F4','F8'}:
            tangent,_,t_count,t_start=view.get_friction_data(dt=dt)
            vectors,t_mask=points_and_mask(tangent,t_count,t_start)
            total=torch.where(t_mask[...,None],vectors,0.).sum(2)
            tangential=quat_apply_inverse(link_q,total).flatten(1)/SCALES['force_N']
            entries['F4']=torch.cat((result,tangential),-1)
        errors={}
        for variant,sites in self.site_layouts.items():
            region=bin_regions(local,forces,mask,sites)
            errors[variant]=(region[...,:3].sum(2)-force_sum).abs().max()
            region[...,:3]/=SCALES['force_N']
            entries[variant]=region.flatten(1)
        if 'F8' in self.variants:
            entries['F8']=torch.cat((entries['F6'],entries['F4'],center),-1)
        for key,ids in self.selection.items():
            entries[key]=entries['F7'].reshape(n,-1,4)[:,ids].flatten(1)
        local_world=quat_apply_inverse(link_q,world)
        self.diagnostics={'counts':counts.clone(),'net':world.clone(),
                          'detail_same_sign_residual':(force_sum-local_world).abs().amax(),
                          'detail_opposite_sign_residual':(force_sum+local_world).abs().amax(),
                          'spatial_residual':torch.stack(list(errors.values())).max() if errors else world.new_zeros(()),
                          'centroid':centroid}
        return entries
