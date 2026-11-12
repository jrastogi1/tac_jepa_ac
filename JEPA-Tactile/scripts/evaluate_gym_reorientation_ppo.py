"""Evaluate a frozen PPO actor in the native fixed-wrist Gym task; no training."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--checkpoint',type=Path,required=True)
p.add_argument('--bank',type=Path,required=True)
p.add_argument('--protocol',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--selection',default='Highest recorded best_validation among PPO checkpoints with a positive JEPA auxiliary weight; selected before native evaluation')
p.add_argument('--smoke',action='store_true')
p.add_argument('--repeats',type=int,default=3)
args = p.parse_args()
if args.repeats < 1:
    p.error('--repeats must be positive')
args.output.mkdir(parents=True,exist_ok=False)
from isaacgym import gymapi  # before torch and the policy imports
import numpy as np
import torch
from jepa_tactile.reorientation.gym_env import GymReorientationEnv
from jepa_tactile.reorientation.tactile_ppo import load_actor,goal_quaternion,quaternion_error


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def interval(success,ids):
    groups = np.unique(ids)
    rates = np.array([success[ids==g].mean() for g in groups])
    rng = np.random.default_rng(90111)
    bootstrap = rates[rng.integers(len(rates),size=(5000,len(rates)))].mean(1)
    return np.quantile(bootstrap,[.025,.975]).tolist()


torch.set_num_threads(2)
torch.manual_seed(9550)
checkpoint_hash = digest(args.checkpoint)
bank_hash = digest(args.bank)
actor,settings = load_actor(args.checkpoint,'cuda:0')
actor_hash = hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in actor.state_dict().values())).hexdigest()
protocol = json.loads(args.protocol.read_text())
groups = protocol['grasp_groups']
assert not (set(groups['test']) & (set(groups['train'])|set(groups['validation'])))
validation = np.asarray(groups['validation'])
if args.smoke:
    ids = np.repeat(validation[:1],4)
    angles = np.array([15.,-15.,30.,-30.])
    split = np.array(['smoke-validation']*4)
else:
    # Match the trainer's exact 128-episode validation assignment. Evaluate the
    # independent test grasps separately, without selecting on their outcome.
    valid_ids = np.resize(np.repeat(validation,4),settings.get('num_envs',128))
    valid_angles = np.resize(np.tile([15.,-15.,30.,-30.],len(validation)),len(valid_ids))
    test_ids = np.repeat(groups['test'],4*args.repeats)
    test_angles = np.tile(np.repeat([15.,-15.,30.,-30.],args.repeats),len(groups['test']))
    ids = np.concatenate((valid_ids,test_ids))
    angles = np.concatenate((valid_angles,test_angles))
    split = np.array(['validation']*len(valid_ids)+['test']*len(test_ids))
manifest = dict(checkpoint=str(args.checkpoint),checkpoint_sha256=checkpoint_hash,
                bank=str(args.bank),bank_sha256=bank_hash,protocol_sha256=digest(args.protocol),
                selection=args.selection,
                training=False,action_mode='deterministic actor mean; no optimizer',settings=settings,
                episodes=len(ids),goal_degrees=[15,-15,30,-30],steps=10 if args.smoke else 50,
                seed=9550,success='Final angular error <= 5 degrees and object displacement < 0.1 m throughout all control steps',
                contact_contract=json.loads((ROOT/'logs/gym-normal-contact-contract.json').read_text()),
                runtime_versions={name:__import__('importlib.metadata',fromlist=['version']).version(name) for name in ('torch','numpy','isaacgym','gymnasium')},
                smoke=args.smoke)
if manifest['contact_contract']['lambda_to_newtons'] != 1. or manifest['contact_contract']['normal_body0_sign'] != 1.:
    raise RuntimeError('Native contact force units/sign do not match this observation adapter')
(args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
bank = torch.load(args.bank,map_location='cpu',weights_only=False)
started = time.monotonic()
env = GymReorientationEnv(len(ids),settings['physics'])
try:
    env.restore(bank,ids,warmup=10)
    initial = env.score_state()['state'].clone()
    reset_displacement = (initial[:,:3]-bank['object_state'][ids,:3]).norm(dim=-1).numpy()
    requested = torch.zeros(len(ids),3,device='cuda:0')
    requested[:,1] = torch.tensor(angles/30,device='cuda:0',dtype=torch.float32)
    target = goal_quaternion(initial[:,3:7],requested.cpu())
    previous = torch.zeros(len(ids),4,device='cuda:0')
    hidden = None
    dropped = torch.zeros(len(ids),dtype=torch.bool)
    states = []; actions = []; forces = [env.observe().numpy()]
    with torch.inference_mode():
        for step in range(manifest['steps']):
            mean,hidden = actor(env.observe().to('cuda:0')[:,None],previous[:,None],requested[:,None],hidden)
            if step%settings.get('decision_interval',1)==0:
                previous = mean[:,0]
            observed = env.step(previous)
            state = env.score_state()['state']
            dropped |= (state[:,:3]-initial[:,:3]).norm(dim=-1)>=.1
            states.append(state.numpy());actions.append(previous.cpu().numpy());forces.append(observed.numpy())
            if step%10==0:
                print(json.dumps(dict(step=step,dropped=int(dropped.sum()),mean_force=float(observed.abs().mean()))),flush=True)
    error = quaternion_error(state[:,3:7],target).numpy()
    success = (error<=5)&~dropped.numpy()
    rows = {}
    for name in np.unique(split):
        selected = split==name
        by_goal = {}
        for goal in (15.,-15.,30.,-30.):
            mask = selected&(angles==goal)
            by_goal[str(goal)] = dict(episodes=int(mask.sum()),successes=int(success[mask].sum()),
                                     success_rate=float(success[mask].mean()),mean_error_degrees=float(error[mask].mean()),drop_rate=float(dropped.numpy()[mask].mean()))
        rows[name] = dict(episodes=int(selected.sum()),independent_grasps=int(len(np.unique(ids[selected]))),
                          successes=int(success[selected].sum()),success_rate=float(success[selected].mean()),
                          success_grasp_cluster_bootstrap_95=interval(success[selected],ids[selected]),
                          mean_error_degrees=float(error[selected].mean()),drop_rate=float(dropped.numpy()[selected].mean()),
                          reset_warmup_displacement_max_m=float(reset_displacement[selected].max()),
                          reset_warmup_beyond_drop_radius=int((reset_displacement[selected]>=.1).sum()),goals=by_goal)
    np.savez_compressed(args.output/'trajectories.npz',initial=initial.numpy(),goal=target.numpy(),
                        states=np.asarray(states),actions=np.asarray(actions),forces=np.asarray(forces),
                        grasp_id=ids,angles=angles,split=split,error_degrees=error,success=success,dropped=dropped.numpy(),
                        reset_warmup_displacement_m=reset_displacement)
    new_actor_hash = hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in actor.state_dict().values())).hexdigest()
    assert actor_hash == new_actor_hash and checkpoint_hash==digest(args.checkpoint) and bank_hash==digest(args.bank)
    result = dict(rows=rows,checkpoint_sha256=checkpoint_hash,actor_state_sha256=actor_hash,
                  actor_weights_unchanged=True,checkpoint_file_unchanged=True,bank_file_unchanged=True,
                  restore_state_max_error=env.restore_audit,coordinate_contract=env.coordinate_contract,asset=env.asset_manifest,
                  hand_collision_contract=env.hand_collision_contract,
                  initial_state_provenance='native Isaac Gym grasp bank' if protocol.get('backend')=='native-isaacgym' else 'legacy Isaac Lab grasp bank',
                  seconds=time.monotonic()-started,settings=settings,smoke=args.smoke,
                  actor_inputs=['16-link normal-force history','previous executed action','relative goal'],
                  limitations='One training seed; test interval clusters by saved grasp, not repeated episodes. Initial-state provenance is recorded separately. Convex collision cooking, automatic mass-property inference and solver behavior differ in the native port. No retraining or policy selection on native test results.')
    (args.output/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('asset','settings')},indent=2),flush=True)
finally:
    env.close()
