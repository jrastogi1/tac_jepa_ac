"""Train/evaluate dense-reward PPO in one Isaac simulation worker."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', choices=['grasp', 'door', 'valve'], required=True)
    p.add_argument('--critic', choices=['observation', 'privileged'], default='observation')
    p.add_argument('--env-config', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, help='Evaluation checkpoint or warm restart of training (policy/optimizer only)')
    p.add_argument('--evaluate', action='store_true')
    p.add_argument('--steps', type=int, default=100000)
    p.add_argument('--rollout', type=int, default=256)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--minibatch', type=int, default=64)
    p.add_argument('--episode-steps', type=int, default=300)
    p.add_argument('--episodes', type=int, default=10)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    if min(args.steps, args.rollout, args.epochs, args.minibatch, args.episode_steps, args.episodes) < 1:
        p.error('Budgets must be positive')
    if args.evaluate and not args.checkpoint:
        p.error('--evaluate requires --checkpoint')
    args.output.mkdir(parents=True, exist_ok=False)
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True, 'fast_shutdown': True, 'limit_cpu_threads': 4},
                        experience=str(ROOT/'configs/physics-headless.kit'))
    try:
        run(args)
    finally:
        app.close(wait_for_replicator=False, skip_cleanup=True)


def run(args):
    import numpy as np
    import torch
    from dataclasses import asdict
    from jepa_tactile.learning.experiment import create_env
    from jepa_tactile.learning.ppo import Policy, actor_observation, privileged_observation, update
    torch.set_num_threads(4); torch.manual_seed(args.seed); np.random.seed(args.seed)
    env = create_env(args.task, args.env_config)
    try:
        if env.cfg.reward_mode not in ('paper', 'staged'):
            raise ValueError('PPO baseline requires dense paper or staged task rewards')
        policy = Policy(args.critic == 'privileged').to(args.device)
        start_step = 0
        if args.checkpoint:
            ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
            if ckpt['task'] != args.task or ckpt['critic'] != args.critic:
                raise ValueError('Checkpoint task/critic mismatch')
            if ckpt['environment'] != asdict(env.cfg):
                raise ValueError('Checkpoint environment differs from evaluation environment')
            policy.load_state_dict(ckpt['policy'], strict=True)
            if args.evaluate:
                policy.eval()
            else:
                start_step = ckpt['steps']
                if start_step >= args.steps:
                    raise ValueError('Training budget must exceed checkpoint steps')
        optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
        if args.checkpoint and not args.evaluate:
            optimizer.load_state_dict(ckpt['optimizer'])
        config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        config.update(baseline='ppo_' + args.critic + '_critic', environment=asdict(env.cfg),
                      actor_inputs='current signed-log force[368,3] and proprioception[69]',
                      reward=env.cfg.reward_mode+' task reward; simulator privileged reward computation',
                      magnetic_calibration_available=False)
        (args.output/'config.json').write_text(json.dumps(config, indent=2)+'\n')
        episode = 0; ep_steps = 0; ep_return = 0.; successes = False
        obs, _ = env.reset(seed=args.seed + start_step)
        rows = []; results = []; updates = []
        for step in range(start_step, args.steps if not args.evaluate else args.episodes * args.episode_steps):
            actor = torch.as_tensor(actor_observation(obs), device=args.device).unsqueeze(0)
            privileged = torch.as_tensor(privileged_observation(env, args.task), device=args.device).unsqueeze(0) if policy.privileged else None
            with torch.no_grad():
                action, raw, logp = policy.act(actor, deterministic=args.evaluate)
                value = policy.value(actor, privileged)
            obs, reward, term, trunc, info = env.step(action[0].cpu().numpy())
            ep_steps += 1; ep_return += reward; successes |= bool(info.get('success', False))
            ended = bool(term or trunc or ep_steps >= args.episode_steps)
            with torch.no_grad():
                # Value terminal observation before resetting, including time-limit bootstraps.
                nxt = torch.as_tensor(actor_observation(obs), device=args.device).unsqueeze(0)
                prv = torch.as_tensor(privileged_observation(env, args.task), device=args.device).unsqueeze(0) if policy.privileged else None
                next_value = policy.value(nxt, prv) if not term else torch.zeros(1, device=args.device)
            if not args.evaluate:
                rows.append(dict(actor=actor[0], raw=raw[0], logp=logp[0], value=value[0], next_value=next_value[0],
                                 reward=torch.tensor(reward, device=args.device),
                                 terminated=torch.tensor(bool(term), device=args.device), ended=torch.tensor(ended, device=args.device),
                                 **({'privileged': privileged[0]} if policy.privileged else {})))
            if ended:
                result = dict(seed=args.seed+start_step+episode, steps=ep_steps, episode_return=ep_return, success=successes,
                              terminated=bool(term), truncated=bool(trunc or not term))
                results.append(result); print(json.dumps(result), flush=True)
                episode += 1; ep_steps = 0; ep_return = 0.; successes = False
                if args.evaluate and episode >= args.episodes:
                    break
                obs, _ = env.reset(seed=args.seed+start_step+episode)
            if rows and (len(rows) >= args.rollout or step+1 == args.steps):
                batch = {k: torch.stack([r[k] for r in rows]) for k in rows[0]}
                metrics = update(policy, optimizer, batch, args.epochs, args.minibatch)
                updates.append(dict(step=step+1, **metrics)); rows.clear()
                torch.save(dict(policy=policy.state_dict(), optimizer=optimizer.state_dict(), task=args.task,
                                critic=args.critic, environment=asdict(env.cfg), config=config, steps=step+1), args.output/'policy.pt')
                print(json.dumps(updates[-1]), flush=True)
        report = dict(baseline=config['baseline'], evaluation=args.evaluate, episodes=results, updates=updates,
                      success_rate=float(np.mean([r['success'] for r in results])) if results else None,
                      partial_episode=dict(steps=ep_steps, episode_return=ep_return) if ep_steps else None,
                      scope='Simulation baseline; no hardware transfer or calibrated magnetic inputs')
        (args.output/'results.json').write_text(json.dumps(report, indent=2)+'\n')
    finally:
        env.close()


if __name__ == '__main__':
    main()
