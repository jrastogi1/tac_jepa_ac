"""Shared state and controls for the contact-hierarchy experiments."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
ANGLES = tuple(range(-175,181,5))

def load_banks(device):
    import torch

    original = torch.load(ROOT/'runs/reorientation-bootstrap-v2/stable-grasps.pt',map_location=device,
                          weights_only=True)
    extra = torch.load(ROOT/'runs/mpc-scaffold-grasps-8485189/stable-grasps.pt',map_location=device,
                       weights_only=True)
    groups = json.loads((ROOT/'runs/reorientation-progress-v1/protocol.json').read_text())['grasp_groups']
    assert all(set(groups[a]).isdisjoint(groups[b]) for a,b in
               [('train','test'),('train','validation'),('test','validation')])
    groups['train'] += list(range(len(original['base']),len(original['base'])+len(extra['base'])))
    return {k:torch.cat((v,extra[k])) for k,v in original.items()},groups


def first_policy(env,checkpoint):
    import torch
    from jepa_tactile.reorientation.poise import Policy
    from jepa_tactile.reorientation.rotation_skill import observe

    tips = [env.hand.body_names.index(f'{f}_link_3') for f in ('index','middle','ring','thumb')]
    state = env.object_state()
    last = torch.zeros(env.n,16,device=env.device)
    model = Policy(observe(env,tips,last,state,state[:,3:7]).shape[-1],0).to(env.device)
    params = torch.load(checkpoint,map_location=env.device,weights_only=True)
    model.load_state_dict(params['policy'])
    model.eval()
    return lambda state,target,previous:model.actor(observe(env,tips,previous,state,target)).tanh()


def contacts(env):
    import torch

    sensor=env.sensor.data
    force=sensor.force_matrix_w[:,0]
    mask=(force.reshape(env.n,4,4,3).norm(dim=-1)>.05).any(-1)
    points=sensor.contact_pos_w[:,0] - env.scene.env_origins[:,None]
    return mask,force,points


def signed_increment(previous,current,axis):
    from jepa_tactile.reorientation.tactile_ppo import relative_rotvec

    rotation = relative_rotvec(previous,current)
    axial = (rotation*axis).sum(-1)
    return axial,(rotation-axial[...,None]*axis).norm(dim=-1)
