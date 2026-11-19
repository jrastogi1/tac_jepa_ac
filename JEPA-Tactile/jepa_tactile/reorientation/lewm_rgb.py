"""Headless RGB rendering of the cuboid and Allegro collision bounds.

The six colored faces disambiguate rotational symmetries. Hand links are
drawn as oriented boxes using their authored collision-mesh bounds.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch
from torch.nn import functional as F

from .gym_env import LINKS, ROOT, wxyz
from isaacgym import gymapi, gymtorch

FACE_COLORS = [(235, 74, 69), (252, 170, 46), (55, 214, 149),
               (57, 111, 247), (171, 75, 224), (246, 228, 75)]


def rotation_matrix(quaternion):
    q = F.normalize(quaternion, dim=-1)
    w, v = q[..., :1], q[..., 1:]
    basis = torch.eye(3, device=q.device).expand(*v.shape[:-1], 3, 3)
    cross = torch.linalg.cross(v[..., None, :].expand_as(basis), basis)
    return (basis + 2 * (w[..., None] * cross +
                        torch.linalg.cross(v[..., None, :].expand_as(basis), cross))).transpose(-2, -1)


class ReorientationRGB:
    size = 32
    views = 2

    def __init__(self, env, center, device):
        self.env = env
        self.device = torch.device(device)
        self.fused = self.device.type == 'cuda' and torch.cuda.get_device_capability(self.device)[0] >= 7
        urdf = ROOT/'assets/generated/gym-reorientation/allegro.urdf'
        links = {link.attrib['name']: link for link in ET.parse(urdf).getroot().findall('link')}
        bounds = [(np.zeros(3), np.asarray(env.cfg['size']) / 2)]
        names = ['palm_link', *LINKS]
        for name in names:
            vertices = []
            for mesh in links[name].findall('./collision/geometry/mesh'):
                path = Path(mesh.attrib['filename'])
                vertices.extend([list(map(float,line.split()[1:4]))
                                 for line in path.read_text().splitlines() if line.startswith('v ')])
            if not vertices:
                raise ValueError(f'No collision bounds for {name}')
            lo, hi = np.min(vertices,axis=0), np.max(vertices,axis=0)
            bounds.append(((lo+hi)/2, (hi-lo)/2))
        self.centers, self.half = torch.tensor(np.asarray(bounds), device=device, dtype=torch.float32).unbind(1)
        self.ids = [env.object_ids[0]] + [
            env.gym.find_actor_rigid_body_index(env.envs[0], env.hand_handles[0], name, gymapi.DOMAIN_ENV)
            for name in names]
        if min(self.ids) < 0:
            raise ValueError('Missing rendered Allegro link')
        self.raw = gymtorch.wrap_tensor(env.gym.acquire_rigid_body_state_tensor(env.sim)).view(env.n,-1,13)
        # Two fixed, offset views centered on the training workspace.
        offsets = torch.tensor([[.72,-.62,.62],[-.85,-.28,.58]],device=device)
        direction = -F.normalize(offsets,dim=-1)
        up = direction.new_tensor((0,0,1)).expand_as(direction)
        right = F.normalize(torch.linalg.cross(direction,up),dim=-1)
        up = torch.linalg.cross(right,direction)
        grid = torch.linspace(-.10,.10,self.size,device=device)
        cell_y, cell_x = torch.meshgrid(-grid,grid,indexing='ij')
        origin = center.to(device)[None] - .32*direction
        self.origins = (origin[:,None,None]+right[:,None,None]*cell_x[None,:,:,None]
                        +up[:,None,None]*cell_y[None,:,:,None]).reshape(self.views,-1,3)
        self.direction = direction
        self.colors = torch.tensor(FACE_COLORS + [(135,146,163)]*len(names) + [(19,24,34)],
                                   device=device,dtype=torch.uint8)

    def observed_poses(self, indices=None):
        self.env.gym.refresh_rigid_body_state_tensor(self.env.sim)
        raw = self.raw if indices is None else self.raw[indices]
        return wxyz(raw[:,self.ids,:7]).to(self.device)

    @torch.no_grad()
    def render(self, pose):
        # The fused projection uses FP32 fused multiply-add. Preserve PyTorch's
        # configured projection when reduced-precision matrix products are enabled.
        project = self.fused and torch.get_float32_matmul_precision() == 'highest' and not torch.is_autocast_enabled()
        chunk = 256 if project else 32
        return torch.cat([self._render(batch, fused=self.fused, project=project) for batch in pose.split(chunk)])

    def _render(self, pose, fused=False, project=False):
        n, bodies = pose.shape[:2]
        mat = rotation_matrix(pose[...,3:7])
        centers = self.centers[:bodies]
        half = self.half[:bodies]
        # Slab intersections in each link's own reference frame.
        ray = torch.einsum('vi,nbij->nbvj', self.direction,mat)[:,:,:,None]
        ray = torch.where(ray.abs()<1e-8,torch.where(ray<0,-1e-8,1e-8),ray)
        if project:
            from .lewm_rgb_cuda import shade_scene
            return shade_scene(self.origins,pose[..., :3],mat,centers,ray,half,self.colors,self.size)
        sample = self.origins[None,None] - pose[:,:,:3,None,None].permute(0,1,3,4,2)
        origin = torch.einsum('nbvpi,nbij->nbvpj',sample,mat)-centers[None,:,None,None,:]
        if fused:
            from .lewm_rgb_cuda import shade
            return shade(origin,ray,half,self.colors,self.size)
        distances1 = (-half[None,:,None,None]-origin)/ray
        distances2 = (half[None,:,None,None]-origin)/ray
        enter, face = torch.minimum(distances1,distances2).max(-1)
        leave = torch.maximum(distances1,distances2).amin(-1)
        depth, body = torch.where((leave>=enter)&(enter>0),enter,torch.inf).min(1)
        object_face = 2*face[:,0] + (ray[:,0].expand(n,self.views,self.size**2,3)
                                     .gather(-1,face[:,0,:,:,None]).squeeze(-1)>0).long()
        palette = torch.where(body==0,object_face,body+5)
        palette[~torch.isfinite(depth)] = len(self.colors)-1
        rgb = self.colors[palette].reshape(n,self.views,self.size,self.size,3)
        return rgb.permute(0,1,4,2,3).reshape(n,3*self.views,self.size,self.size)

    def observe(self):
        return self.render(self.observed_poses())

    def goal(self, initial, target):
        return self.render(torch.cat((initial[:,:3],target),-1)[:,None])
