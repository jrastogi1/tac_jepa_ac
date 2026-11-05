"""Offline simulator contact kinematics; never supplied to actor observations."""
import torch

def slip_labels(env):
 points=env.sensor.data.contact_pos_w[:,0]
 if points is None:raise RuntimeError('Contact-point tracking is required for actual slip labels')
 links=[env.hand.body_names.index(f'{f}_link_{i}')for f in ('index','middle','ring','thumb')for i in range(4)]
 force=env.sensor.data.force_matrix_w[:,0];magnitude=force.norm(dim=-1);normal=force/magnitude.clamp_min(1e-8)[...,None]
 valid=torch.isfinite(points).all(-1)&(magnitude>.05);point=torch.nan_to_num(points)
 op=env.object.data.body_com_pos_w[:,0];ov=env.object.data.body_com_lin_vel_w[:,0];ow=env.object.data.body_com_ang_vel_w[:,0]
 hp=env.hand.data.body_com_pos_w[:,links];hv=env.hand.data.body_com_lin_vel_w[:,links];hw=env.hand.data.body_com_ang_vel_w[:,links]
 relative=ov[:,None]+torch.linalg.cross(ow[:,None].expand_as(point),point-op[:,None])-hv-torch.linalg.cross(hw,point-hp)
 tangent=relative-(relative*normal).sum(-1,keepdim=True)*normal;speed=tangent.norm(dim=-1);speed=torch.where(valid,speed,torch.zeros_like(speed))
 return dict(slip_speed=speed.max(1).values,slip_event=((speed>.02)&valid).any(1),loaded_contact_points=valid.sum(1))
