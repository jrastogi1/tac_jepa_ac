"""Measure stock contact observability and record authored PhysX settings."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tactile_motion_tracking'))
from common_motion import FrozenTeacher, angle, atomic, launch, sim
from sensor import Contact


def audit(args):
    env, vec = sim(args.envs, args.seed, True, 600)
    rng = torch.Generator(device=env.device).manual_seed(args.seed)
    axes = torch.nn.functional.normalize(torch.randn(args.envs, 3, generator=rng, device=env.device), dim=-1)
    angles = torch.rand(args.envs, generator=rng, device=env.device) * torch.pi
    angles[::4] = torch.pi
    if args.load != "none":
        angles.zero_()
    env.evaluation = (axes, angles)
    contact = Contact(env, {'F1', 'F2', 'F7'}, corrected_centroid=True)
    teacher = FrozenTeacher().to(env.device).eval()
    vec.reset()
    alive = torch.ones(args.envs, dtype=torch.bool, device=env.device)
    records = []
    wrench_axis = None
    hold = None
    for tick in range(args.ticks):
        with torch.inference_mode():
            before = env.object_rot.clone()
            tactile = contact.sample()
            link_force = tactile['F1'].unflatten(-1, (16, 3)).norm(dim=-1)
            links = (link_force > .05 / 20).sum(-1)
            obs = vec.get_observations()
            action = teacher(obs['policy'])
            if args.load != 'none' and tick >= 90:
                if hold is None:
                    lo,hi=env.hand_dof_lower_limits,env.hand_dof_upper_limits
                    hold=(2*(env.cur_targets-lo)/(hi-lo)-1).clamp(-1,1)
                    forces=tactile['F1'].reshape(args.envs,16,3)
                    links_peak=forces.norm(dim=-1).argmax(-1)
                    wrench_axis=torch.nn.functional.normalize(forces[torch.arange(args.envs,device=env.device),links_peak],dim=-1)
                    fallback=torch.tensor([0.,1.,0.],device=env.device).expand_as(wrench_axis)
                    wrench_axis=torch.where((wrench_axis.norm(dim=-1)<.5)[:,None],fallback,wrench_axis)
                    if args.load=='tangential':
                        xyz=torch.eye(3,device=env.device)[wrench_axis.abs().argmin(-1)]
                        wrench_axis=torch.nn.functional.normalize(torch.cross(wrench_axis,xyz,dim=-1),dim=-1)
                action=hold
                strength=args.peak*min(1.,(tick-90)/max(1,args.ticks-91))
                load=wrench_axis[:,None,:]*strength*alive[:,None,None]
                zero=torch.zeros_like(load)
                env.object.set_external_force_and_torque(load if args.load=='tangential' else zero,
                    load if args.load=='torsional' else zero,is_global=True)
            _, _, done, _ = vec.step(action)
            valid = alive & ~done.bool()
            motion = angle(env.object_rot, before).rad2deg()
            records.append(torch.stack((links.float(), motion, valid, alive & env.reset_terminated), dim=-1).cpu().numpy())
            alive &= ~done.bool()
    frames = np.stack(records)
    valid = frames[..., 2].astype(bool)
    summary = {}
    for n in range(17):
        selected = valid & (frames[..., 0] == n)
        motion = frames[..., 1][selected]
        if len(motion):
            summary[str(n)] = dict(frames=len(motion), mean_step_deg=float(motion.mean()),
                                   p95_step_deg=float(np.quantile(motion, .95)))
    settings = {}
    for prim in env.sim.stage.Traverse():
        path = str(prim.GetPath())
        if '/envs/env_' in path and '/envs/env_0/' not in path:
            continue
        for attr in prim.GetAttributes():
            name = attr.GetName()
            if not any(key in name.lower() for key in ('friction', 'torsionalpatch', 'contactoffset', 'restoffset',
                                                        'solverpositioniteration', 'solvervelocityiteration')):
                continue
            value = attr.Get()
            if value is not None:
                settings.setdefault(path, {})[name] = value if isinstance(value, (float, int, str, bool)) else str(value)
    args.output.mkdir(parents=True, exist_ok=False)
    np.save(args.output / 'contact-motion.npy', frames)
    np.save(args.output / 'candidate-sites.npy', contact.site_layouts['F7'].cpu().numpy())
    atomic(args.output / 'complete.json', dict(envs=args.envs, seed=args.seed, observations=summary,
           drops=int(frames[..., 3].sum()), physics_dt=env.cfg.sim.dt, decimation=env.cfg.decimation, load=args.load, peak=args.peak,
           contact_diagnostics={k:v.detach().cpu().tolist() if isinstance(v,torch.Tensor) else v for k,v in contact.diagnostics.items()}, authored_settings=settings,
           limitation='Observational stock baseline under idealized object-filtered tactile sensing'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--envs', type=int, default=32)
    p.add_argument('--ticks', type=int, default=298)
    p.add_argument('--seed', type=int, default=7501)
    p.add_argument('--load',choices=('none','static','tangential','torsional'),default='none')
    p.add_argument('--peak',type=float,default=0.)
    launch(audit, p.parse_args())
