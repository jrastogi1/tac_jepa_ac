"""Shared simulator entry point and actor observation contract."""
import json
import os
from pathlib import Path
import sys
import tempfile
import traceback

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/tactile_control_diagnostics'))
from common import FrozenTeacher, OLD, TEACHER, physical_action, policy_input, state_labels
from runtime import configs

RUN=Path('runs/spatial-tactile-online-distillation')


def launch(main,args):
    sys.path.insert(0,str(ROOT/'.cache/contact-hierarchy/stock-deps'))
    sys.path.insert(0,str(ROOT/'external/IsaacLab/source/isaaclab_rl'))
    os.environ['GIT_PYTHON_GIT_EXECUTABLE']=str(ROOT/'.cache/contact-hierarchy/bin/git')
    # Several nodes crashed inside the headless telemetry startup before physics initialized.
    # Use the pinned experience with just that extension removed.
    source=ROOT/'external/IsaacLab/apps/isaaclab.python.headless.kit'
    experience=Path(tempfile.gettempdir())/'spatial-tactile.headless.kit'
    config=source.read_text()
    config=config.replace('"omni.kit.telemetry" = {}\n','')
    config=config.replace('"${app}",',f'"{source.parent}",')
    config=config.replace('"${app}/../source",',f'"{source.parent.parent / "source"}",')
    experience.write_text(config)
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,fast_shutdown=True,experience=str(experience)).app
    try:
        main(args)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.pending')
    temporary.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def sim(n,seed,tactile,ticks=None,tolerance=5.,geometry='stock'):
    import math
    from environment import PrecisionEnv
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from sensors import enable, enable_contact_processing

    cfg,agent=configs(n,seed)
    if ticks is not None:
        cfg.episode_length_s=ticks/30
    if tactile:
        enable(cfg)
    if geometry!='stock':
        from scripts.geometry_precision_ppo.geometry import configure
        configure(cfg,geometry)

    class Env(PrecisionEnv):
        def _setup_scene(self):
            super()._setup_scene()
            if tactile:
                enable_contact_processing()

        def _reset_idx(self,ids):
            super()._reset_idx(ids)
            lanes=self.hand._ALL_INDICES if ids is None else ids
            if hasattr(self,'calibrated'):
                self.calibrated[lanes]=self.object_rot[lanes]
            if self.bank_mode=='precision-successive':
                self.fixed[lanes]=False
                self._sample(lanes)

    Env.bank_mode=None
    env=Env(cfg)
    env.calibrated=env.goal_rot.clone()
    env.tolerance=math.radians(tolerance)
    env.required=30
    return env,RslRlVecEnvWrapper(env,clip_actions=agent.clip_actions)
