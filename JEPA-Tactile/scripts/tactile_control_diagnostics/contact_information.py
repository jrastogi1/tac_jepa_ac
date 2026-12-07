"""Object-filtered link signals and explicitly oracle contact-information ablations."""
import torch
from sensors import LINKS, read


def sampled(env,sensor):
    from isaaclab.utils.math import quat_apply_inverse

    view,dt,n=sensor
    world=read(sensor)
    indices=[env.hand.body_names.index(link) for link in LINKS]
    link_pos=env.hand.data.body_pos_w[:,indices]
    link_q=env.hand.data.body_quat_w[:,indices]
    root_q=env.hand.data.root_quat_w[:,None].expand_as(link_q)
    normal_force,points,normals,_,count,start=view.get_contact_data(dt=dt)
    cap=max(1,int(count.max()))
    offsets=torch.arange(cap,device=count.device)
    valid=offsets<count[...,None]
    where=(start[...,None]+offsets).clamp(0,len(points)-1).long()
    point=points[where]
    force=normal_force[where].reshape(*where.shape,1)*normals[where]
    force=torch.where(valid[...,None],force,0.)
    count_scaled=count.clamp_min(1)[...,None]
    world_center=torch.where(valid[...,None],point,0).sum(-2)/count_scaled
    local_center=quat_apply_inverse(link_q,world_center-link_pos)
    local_center=torch.where((count>0)[...,None],local_center,0.)
    moment=torch.linalg.cross(point-link_pos[:,:,None],force).sum(-2)
    tangent,_,t_count,t_start=view.get_friction_data(dt=dt)
    cap=max(1,int(t_count.max()))
    offsets=torch.arange(cap,device=t_count.device)
    t_ok=offsets<t_count[...,None]
    select=(t_start[...,None]+offsets).clamp(0,len(tangent)-1).long()
    tangent=torch.where(t_ok[...,None],tangent[select],0.).sum(-2)
    unfiltered=view.get_net_contact_forces(dt=dt)
    return dict(world=world,hand=quat_apply_inverse(root_q,world),link_local=quat_apply_inverse(link_q,world),
                contact_presence=(count>0),link_local_contact_centroid=local_center,
                link_local_contact_moment=quat_apply_inverse(link_q,moment),
                link_local_tangential=quat_apply_inverse(link_q,tangent),net_object=unfiltered,
                unaccounted_object_force=unfiltered-world.sum(dim=1))
