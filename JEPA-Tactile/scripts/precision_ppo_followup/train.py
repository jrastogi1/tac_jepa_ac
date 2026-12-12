"""Train the precision task with the vendored RSL-RL runner and cumulative checkpoints."""
import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import hashlib
import time

import sys
BASELINE = Path(__file__).resolve().parents[1]/'precision_stock_ppo'
sys.path.insert(0, str(BASELINE))
from runtime import ROOT, configs, launch, vector_env


def main(args):
    import torch
    from rsl_rl.runners import OnPolicyRunner
    from isaaclab.utils.io import dump_yaml
    from bootstrap import transition_rewards
    from environment import TASK
    from task_math import CURRICULUM

    torch.set_num_threads(2)
    if args.output.parts[:3] == ("runs", "four-workstreams", "D"):
        os.environ["ALLEGRO_MEASURED_SCALE"] = "1"
    if args.smoke:
        import unittest
        from test_task import TaskTests
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(TaskTests)
        if not unittest.TextTestRunner().run(suite).wasSuccessful():
            raise RuntimeError('Precision task unit tests failed')
    schedule = ((0,.2,3),(3,math.radians(8),10),(6,math.radians(5),15),
                (9,math.radians(5),30)) if args.smoke else CURRICULUM
    if args.geometry!='stock' or args.final_stage:
        schedule = ((0,math.radians(5),30),)
    if args.schedule_file:
        proposed = json.loads(args.schedule_file.read_text())
        schedule = tuple((int(update), math.radians(degrees), int(dwell))
                         for update, degrees, dwell in proposed)
        if (not schedule or schedule[0][0] != 0
                or any(b[0] <= a[0] for a,b in zip(schedule,schedule[1:]))
                or any(not 0 < tol <= math.pi or dwell < 1 for _,tol,dwell in schedule)):
            raise ValueError("Invalid precision schedule")
    cfg, agent = configs(args.num_envs, args.seed)
    if args.horizon != "historical":
        cfg.episode_length_s = 20
    agent.max_iterations = args.end_update
    agent.experiment_name = 'precision_stock_ppo'
    assert (cfg.sim.dt, cfg.decimation, cfg.episode_length_s, cfg.action_space) == (1/120,4,10 if args.horizon == "historical" else 20,16)
    if args.successive_fraction != .5:
        if not 0 <= args.successive_fraction <= 1:
            raise ValueError('Successive fraction must be in [0, 1]')
    assert cfg.scene.num_envs == args.num_envs and cfg.act_moving_average == 1.0
    assert cfg.fall_dist == .24 and cfg.max_consecutive_success == 0
    assert cfg.obs_type == 'full' and not cfg.asymmetric_obs
    assert agent.clip_actions is None
    policy = agent.policy
    assert policy.actor_hidden_dims == policy.critic_hidden_dims == [1024,512,256,128]
    assert policy.activation == 'elu' and policy.init_noise_std == 1.0
    assert policy.actor_obs_normalization and policy.critic_obs_normalization
    expected = dict(learning_rate=.0005,schedule='adaptive',clip_param=.2,gamma=.99,lam=.95,
                    entropy_coef=.005,desired_kl=.016,max_grad_norm=1.,
                    num_learning_epochs=5,num_mini_batches=4)
    assert all(getattr(agent.algorithm,k)==v for k,v in expected.items())
    assert agent.num_steps_per_env == 16 and agent.save_interval == 250
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoints = args.output/'checkpoints'
    checkpoints.mkdir()
    dump_yaml(str(args.output/'env.yaml'), cfg)
    dump_yaml(str(args.output/'ppo.yaml'), agent)
    version = importlib.metadata.version('rsl-rl-lib')
    assert version == '3.1.2'
    isaaclab_version = next(line.split('"')[1] for line in
        (ROOT/'external/IsaacLab/source/isaaclab/config/extension.toml').read_text().splitlines()
        if line.startswith('version ='))
    manifest = dict(task=TASK, experiment=args.output.name, rsl_rl=version, isaaclab=isaaclab_version,
        revision=args.revision, source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(__file__).parent.glob('*.py')},
        gpu=torch.cuda.get_device_name(0), seed=args.seed, environments=args.num_envs,
        rollout=16, production_updates=args.end_update, production_decisions=args.end_update*args.num_envs*16,
        end_update=args.end_update, curriculum=schedule, mode_probabilities=[1-args.successive_fraction,args.successive_fraction],
        horizon=args.horizon,geometry=args.geometry,geometry_conditioned=args.condition,initialized_from=str(args.initialize) if args.initialize else None,
        category_probabilities=[.5,.25,.15,.10], reward=[1,-10,-.0002,1,-.05,250],
        save_interval=250, evaluations=[500,1000,2500,5000,7500,10000,12500,15000,17500,20000],
        resumed_from=str(args.resume) if args.resume else None, launch=args.launch_command,
        slurm_resources=args.resources,
        resume_procedure='Pass --resume /path/to/checkpoints/update-N.pt and the cumulative --end-update.')
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    if args.geometry!='stock' or args.condition or args.successive_fraction!=.5:
        sys.path.insert(0,str(BASELINE.parent/'geometry_precision_ppo'))
        from geometry import build_env
        vec = build_env(cfg,agent,args.geometry,args.condition,args.successive_fraction,
                        mixed_horizon=args.horizon == "mixed")
        dump_yaml(str(args.output/'env.yaml'),cfg)
    else:
        vec = vector_env(cfg, agent)
    env = vec.unwrapped

    class Runner(OnPolicyRunner):
        def save(self, path, infos=None):
            # RSL-RL invokes save against its zero-based loop index. Exact
            # cumulative checkpoints are emitted from log() below.
            return

        def publish(self, completed):
            state = dict(completed=completed, decisions=completed*args.num_envs*16,
                         learning_rate=self.alg.learning_rate, train_seed=args.seed,
                         environment_count=args.num_envs,
                         next_stage=max(i for i,row in enumerate(schedule) if completed>=row[0]))
            final = checkpoints/f'update-{completed:05d}.pt'
            tmp = final.with_suffix('.tmp')
            t0 = time.monotonic()
            super().save(str(tmp), state)
            check = torch.load(tmp, map_location='cpu', weights_only=False)
            assert check['infos'] == state and check['iter'] == completed-1
            assert check['optimizer_state_dict']['state'] and check['model_state_dict']
            tmp.replace(final)
            (checkpoints/'latest.txt').write_text(final.name+'\n')
            print(f'Published {final} in {time.monotonic()-t0:.2f}s', flush=True)
            return final

        def log(self, locs, width=80, pad=35):
            super().log(locs,width,pad)
            completed = locs['it'] + 1
            measures = env.metrics.clone()
            env.metrics.zero_()
            mode_decisions = env.mode_decisions.tolist()
            env.mode_decisions.zero_()
            assert sum(mode_decisions) == args.num_envs*16
            info = dict(updates=completed, decisions=completed*args.num_envs*16,
                        physics_steps=completed*args.num_envs*64, stage=env.stage+1,
                        tolerance_rad=env.tolerance, dwell_requirement=env.required,
                        learning_rate=self.alg.learning_rate, update_seconds=locs['collection_time']+locs['learn_time'],
                        action_std=float(self.alg.policy.action_std.mean()),
                        episode_return=sum(locs['rewbuffer'])/max(1,len(locs['rewbuffer'])),
                        episode_length=sum(locs['lenbuffer'])/max(1,len(locs['lenbuffer'])),
                        goal_categories=env.goal_counts.tolist(), exact_goals=env.exact_counts.tolist(),
                        **locs['loss_dict'])
            for i,name in enumerate(('fixed','successive')):
                total, drops, terminal, goals = measures[i].tolist()
                info[name] = dict(episodes=total, drops=drops, terminal=terminal, verified_goals=goals,
                                  decisions=mode_decisions[i])
            if completed % 25 == 0 or args.smoke:
                with torch.inference_mode():
                    storage = self.alg.storage
                    obs = storage.observations[:, ::max(1,args.num_envs//256)].reshape(-1)
                    stride = max(1,args.num_envs//256)
                    policy = self.alg.policy
                    policy._update_distribution(policy.actor_obs_normalizer(policy.get_actor_obs(obs)))
                    actions = storage.actions[:,::stride].flatten(0,1)
                    old = storage.actions_log_prob[:,::stride].flatten()
                    log_ratio = policy.get_actions_log_prob(actions)-old
                    ratio = log_ratio.exp()
                    returns = storage.returns[:,::stride].flatten()
                    prediction = policy.evaluate(obs).flatten()
                    info.update(approx_kl=float((ratio-1-log_ratio).mean()),
                        clipping_fraction=float(((ratio-1).abs()>self.alg.clip_param).float().mean()),
                        explained_variance=float(1-(returns-prediction).var()/returns.var().clamp_min(1e-8)))
            info.update({k:float(torch.stack([d[k] for d in locs['ep_infos']]).mean()) for k in env.extras['log']})
            with (args.output/'training.jsonl').open('a') as file:
                file.write(json.dumps(info,allow_nan=False)+'\n')
            expected_runtime = max((row for row in schedule if row[0] < completed), key=lambda row: row[0])
            if args.schedule_file and (env.tolerance, env.required) != expected_runtime[1:]:
                raise RuntimeError(f"Effective curriculum differs from expected at {completed}")
            if completed in args.extra_save_updates or completed % 250 == 0 or (args.geometry!='stock' and completed in (800,3800)) or completed == args.end_update:
                self.final_path = self.publish(completed)

    runner = Runner(vec, agent.to_dict(), log_dir=str(args.output/'tensorboard'), device=env.device)
    process = runner.alg.process_env_step

    def process_with_explicit_truncation(obs, reward, done, extras):
        reward, extras = transition_rewards(runner.alg, reward, done, extras)
        return process(obs, reward, done, extras)

    runner.alg.process_env_step = process_with_explicit_truncation
    if args.custom_wrapper:
        from scripts.tactile_goal_control.remaining.native_wrapper import install
        install(runner.alg,args.output)
    if args.smoke:
        def finite_gradients(optimizer, positional, keywords):
            assert all(torch.isfinite(p.grad).all() for g in optimizer.param_groups
                       for p in g['params'] if p.grad is not None)
        runner.alg.optimizer.register_step_pre_hook(finite_gradients)
    start = 0
    if args.initialize:
        source = torch.load(args.initialize,map_location=env.device,weights_only=False)
        if args.condition:
            if args.restore_optimizer:
                raise ValueError('Expanding input dimensions requires a fresh optimizer')
            from geometry import expand_model
            models = expand_model(source['model_state_dict'],runner.alg.policy.state_dict())
            runner.alg.policy.load_state_dict(models)
        else:
            runner.load(str(args.initialize),load_optimizer=args.restore_optimizer)
            if args.restore_optimizer:
                runner.alg.learning_rate = source['infos']['learning_rate']
                assert all(g['lr']==runner.alg.learning_rate for g in runner.alg.optimizer.param_groups)
        print(f'Initialized adaptation from {args.initialize}',flush=True)
    if args.resume:
        if args.require_complete:
            previous = json.loads(args.require_complete.read_text())
            if Path(previous["checkpoint"]).resolve() != args.resume.resolve():
                raise ValueError("Previous segment did not publish the requested checkpoint")
        state = runner.load(str(args.resume))
        start = state['completed']
        if state['environment_count'] != args.num_envs or state['train_seed'] != args.seed:
            raise ValueError('Resume requires the checkpoint environment count and training seed')
        assert runner.current_learning_iteration == start-1
        assert state['decisions'] == start*args.num_envs*16
        if not args.schedule_file:
            assert state['next_stage'] == max(i for i,row in enumerate(schedule) if start>=row[0])
        if args.smoke:
            restored = torch.load(args.resume, map_location=env.device, weights_only=False)
            for k,v in runner.alg.policy.state_dict().items():
                torch.testing.assert_close(v,restored['model_state_dict'][k])
            optimizer = runner.alg.optimizer.state_dict()
            reference = restored['optimizer_state_dict']
            assert optimizer['param_groups'] == reference['param_groups']
            assert optimizer['state'].keys() == reference['state'].keys()
            for key, state_values in optimizer['state'].items():
                for name,value in state_values.items():
                    torch.testing.assert_close(value,reference['state'][key][name].to(value.device))
        runner.alg.learning_rate = state['learning_rate']
        assert all(g['lr'] == runner.alg.learning_rate for g in runner.alg.optimizer.param_groups)
    if not start < args.end_update or (args.end_update > 25000 and not args.schedule_file):
        raise ValueError('Invalid cumulative end update for the selected schedule')
    initial = {k:v.clone() for k,v in runner.alg.policy.state_dict().items()} if args.smoke and not args.resume else None
    if args.verify_resume:
        if start != 20000 or args.end_update != 25000 or env.stage != 0:
            raise ValueError('Expected the 20,000-to-25,000 production continuation')
        env.set_curriculum(start,schedule)
        assert env.stage == 3 and env.required == 30
        print('Restored 20,000 updates; 5,000 updates remaining at 5° / 30 decisions',flush=True)
    if args.verify_runtime:
        import torch
        env.set_curriculum(start,schedule)
        obs = vec.get_observations()["policy"]
        torch.testing.assert_close(obs[:,144], obs[:,144].new_full((len(obs),),env.tolerance))
        torch.testing.assert_close(obs[:,145], obs[:,145].new_full((len(obs),),env.required/30))
        assert torch.isfinite(obs).all()
    for end in [b for b,_,_ in schedule if start < b < args.end_update]+[args.end_update]:
        env.set_curriculum(start,schedule)
        runner.current_learning_iteration = start
        runner.tot_timesteps = start*args.num_envs*16
        runner.learn(end-start, init_at_random_ep_len=(start == 0))
        start = end
    if initial is not None:
        after = runner.alg.policy.state_dict()
        for group in ('actor.', 'critic.', 'actor_obs_normalizer.', 'critic_obs_normalizer.'):
            assert any(not torch.equal(v,after[k]) for k,v in initial.items() if k.startswith(group)), group
        assert all(torch.isfinite(v).all() for v in after.values())
    runner.writer.flush()
    progress = dict(task_unit_tests_passed=bool(args.smoke),completed=start, decisions=start*args.num_envs*16,
                    checkpoint=str(runner.final_path), peak_gpu_bytes=torch.cuda.max_memory_reserved())
    marker = args.output/'complete.tmp'
    marker.write_text(json.dumps(progress,indent=2)+'\n')
    marker.replace(args.output/'complete.json')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--custom-wrapper',action='store_true')
    p.add_argument('--num-envs',type=int,default=8192)
    p.add_argument('--seed',type=int,default=2501)
    p.add_argument('--end-update',type=int,default=20000)
    p.add_argument('--extra-save-updates',type=int,nargs='*',default=[])
    p.add_argument('--resume',type=Path)
    p.add_argument('--geometry',default='stock')
    p.add_argument('--condition',action='store_true')
    p.add_argument('--initialize',type=Path)
    p.add_argument('--restore-optimizer',action='store_true')
    p.add_argument('--schedule-file',type=Path)
    p.add_argument('--horizon',choices=("historical","fixed20","mixed"),default="historical")
    p.add_argument('--verify-runtime',action='store_true')
    p.add_argument('--final-stage',action='store_true')
    p.add_argument('--successive-fraction',type=float,default=.5)
    p.add_argument('--require-complete',type=Path)
    p.add_argument('--verify-resume',action='store_true')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--launch-command',default='')
    p.add_argument('--resources',default='')
    p.add_argument('--revision')
    cli=p.parse_args()
    if not cli.revision:
        if not cli.custom_wrapper:
            p.error('--revision is required')
        import subprocess
        git=ROOT/'.cache/contact-hierarchy/bin/git'
        cli.revision=subprocess.check_output([str(git),'rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    launch(main,cli)
