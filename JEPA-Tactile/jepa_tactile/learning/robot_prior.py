"""Observable robot mechanics and tactile finger groups; no object-state inputs."""
import json
import torch
from torch import nn
from .upstream import ROOT


def finger_contact(history, threshold=.02):
    force = torch.linalg.vector_norm(history[..., -1, :, :], dim=-1)
    return torch.stack([(force[..., a:b] > threshold).any(-1)
                        for a, b in ((0, 62), (62, 140), (140, 218), (218, 296))], -1).float()


def matrix_quaternion(m):
    a, b, c = m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]
    q = torch.stack([1+a+b+c, 1+a-b-c, 1-a+b-c, 1-a-b+c], -1).clamp_min(0).sqrt()
    candidates = torch.stack([
        torch.stack([q[...,0].square(), m[...,2,1]-m[...,1,2], m[...,0,2]-m[...,2,0], m[...,1,0]-m[...,0,1]], -1),
        torch.stack([m[...,2,1]-m[...,1,2], q[...,1].square(), m[...,1,0]+m[...,0,1], m[...,0,2]+m[...,2,0]], -1),
        torch.stack([m[...,0,2]-m[...,2,0], m[...,1,0]+m[...,0,1], q[...,2].square(), m[...,2,1]+m[...,1,2]], -1),
        torch.stack([m[...,1,0]-m[...,0,1], m[...,2,0]+m[...,0,2], m[...,2,1]+m[...,1,2], q[...,3].square()], -1)], -2)
    candidates = candidates / (2*q.clamp_min(.1)[..., None])
    index = q.argmax(-1)
    return candidates.gather(-2, index[..., None, None].expand(*index.shape, 1, 4)).squeeze(-2)


class RobotPrior(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        metadata = json.loads((ROOT / 'configs/manipulation-robot.json').read_text())
        joints = metadata['arm_joints']
        self.axes = ['XYZ'.index(j['axis']) for j in joints]
        self.register_buffer('parent', torch.tensor([j['parent_from_joint'] for j in joints], dtype=torch.float32))
        child = torch.tensor([j['child_from_joint'] for j in joints], dtype=torch.float32)
        self.register_buffer('inverse_child', torch.linalg.inv(child))
        self.register_buffer('mount', torch.tensor(metadata['mount_wrist_from_palm'], dtype=torch.float32))
        self.register_buffer('gain', torch.tensor(cfg.get('servo_gain', [.5]*22), dtype=torch.float32))
        self.register_buffer('inertia', torch.tensor(cfg.get('servo_inertia', [.25]*22), dtype=torch.float32))
        self.register_buffer('max_velocity', torch.tensor([1.]*6+[2.]*16))
        self.dt = .1
        self.base_height = cfg.get('robot_base_height', 0.)

    def palm(self, q):
        t = torch.eye(4, device=q.device, dtype=q.dtype).expand(*q.shape[:-1], 4, 4).clone()
        t[..., 2, 3] = self.base_height
        for i, axis in enumerate(self.axes):
            r = torch.eye(4, device=q.device, dtype=q.dtype).expand_as(t).clone()
            c, s = q[..., i].cos(), q[..., i].sin()
            a, b = ((1, 2), (2, 0), (0, 1))[axis]
            r[..., a, a] = c; r[..., b, b] = c
            r[..., a, b] = -s; r[..., b, a] = s
            t = t @ self.parent[i] @ r @ self.inverse_child[i]
        return t @ self.mount

    def step(self, q, velocity, action, bounds):
        target = bounds[..., 0] + (action+1)*.5*(bounds[..., 1]-bounds[..., 0])
        delta = self.gain*(target-q) + self.inertia*velocity*self.dt
        delta = delta.clamp(-self.max_velocity*self.dt, self.max_velocity*self.dt)
        return q+delta, delta/self.dt

    def project_state(self, predicted, previous, action, bounds):
        from .representation import scale_proprio
        q, velocity = self.step(previous[..., :22], previous[..., 22:44], action, bounds)
        pose = self.palm(q)
        p = predicted['proprio'].clone()
        p[..., :22] = q; p[..., 22:44] = velocity
        p[..., 44:47] = pose[..., :3, 3]
        p[..., 47:51] = matrix_quaternion(pose[..., :3, :3])
        p[..., 51:54] = (p[..., 44:47]-previous[..., 44:47])/self.dt
        predicted['proprio'] = p
        predicted['proprio_scaled'] = scale_proprio(p)
        return predicted

    def future_prefix(self, previous, actions, bounds):
        """Servo recurrence once, then batched FK for the entire action sequence."""
        q,velocity=previous[...,:22],previous[...,22:44]
        positions=[];velocities=[]
        for i in range(actions.shape[1]):
            q,velocity=self.step(q,velocity,actions[:,i],bounds)
            positions.append(q);velocities.append(velocity)
        positions=torch.stack(positions,1);velocities=torch.stack(velocities,1)
        pose=self.palm(positions);xyz=pose[...,:3,3]
        last=torch.cat([previous[:,None,44:47],xyz[:,:-1]],1)
        return torch.cat([positions,velocities,xyz,matrix_quaternion(pose[...,:3,:3]),(xyz-last)/self.dt],-1)
