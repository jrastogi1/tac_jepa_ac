"""Runtime wiring for the pinned Isaac Lab and RSL-RL stack."""
import os
from pathlib import Path
import sys
import tempfile
import traceback

ROOT = Path(__file__).resolve().parents[2]


def launch(main, args):
    sys.path.insert(0, str(ROOT/'.cache/contact-hierarchy/stock-deps'))
    sys.path.insert(0, str(ROOT/'external/IsaacLab/source/isaaclab_rl'))
    os.environ['GIT_PYTHON_GIT_EXECUTABLE'] = str(ROOT/'.cache/contact-hierarchy/bin/git')
    from isaaclab.app import AppLauncher
    kwargs = {}
    output = getattr(args, "output", None)
    if output is not None and any(key in output.parts for key in ("tactile-goal-control-followup","tactile-gawm")):
        source = ROOT/"external/IsaacLab/apps/isaaclab.python.headless.kit"
        text = source.read_text().replace('"omni.kit.telemetry" = {}\n', '')
        text = text.replace('"${app}",',f'"{source.parent}",')
        text = text.replace('"${app}/../source",',f'"{source.parent.parent / "source"}",')
        experience = Path(tempfile.gettempdir())/f"goal-control-{os.getpid()}.kit"
        experience.write_text(text)
        kwargs["experience"] = str(experience)
    app = AppLauncher(headless=True, fast_shutdown=True, **kwargs).app
    try:
        main(args)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def configs(envs, seed):
    import isaaclab_tasks
    from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
    from environment import TASK
    cfg = parse_env_cfg(TASK, device='cuda:0', num_envs=envs)
    agent = load_cfg_from_registry(TASK, 'rsl_rl_cfg_entry_point')
    cfg.seed = agent.seed = seed
    return cfg, agent


def vector_env(cfg, agent):
    import gymnasium as gym
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from environment import TASK
    return RslRlVecEnvWrapper(gym.make(TASK, cfg=cfg), clip_actions=agent.clip_actions)
