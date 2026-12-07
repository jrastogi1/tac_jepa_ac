"""Run pinned eval.py with read-only state and planner timing measurements."""

import sys
import time
from pathlib import Path

import numpy as np

from .source import save_json, verify_checkpoint


def main():
    runtime = Path(sys.argv.pop(1))
    device = sys.argv.pop(1)
    instrumented = "--tactile-instrumented" in sys.argv
    if instrumented:
        sys.argv.remove("--tactile-instrumented")
    source, checkpoint = verify_checkpoint(runtime)
    checkpoints = [arg.split("=", 1)[1] for arg in sys.argv[1:]
                   if arg.startswith("eval.ckpt_path=")]
    if len(checkpoints) != 1 or Path(checkpoints[0]).resolve() != checkpoint:
        raise SystemExit("Provide the exact verified checkpoint as eval.ckpt_path")
    if any(arg.split("=", 1)[0].lstrip("+~") in {"policy", "cache_dir"} for arg in sys.argv[1:]):
        raise SystemExit("Checkpoint source overrides are disabled")
    sys.path.insert(0, str(source))

    import stable_worldmodel as swm
    from omegaconf import OmegaConf

    if instrumented:
        import gymnasium as gym

        gym.spec("swm/PushT-v1").entry_point = "benchmarks.tactile_pusht.env:TactilePushT"

    class MeasuredWorld(swm.World):
        def reset(self, seed=None, options=None):
            if seed is None:
                # The archive has no seed column. Pin the otherwise implicit
                # variation draws so paired instrumentation checks are repeatable.
                seed = list(range(42, 42 + self.num_envs))
            return super().reset(seed=seed, options=options)

        def evaluate_from_dataset(self, dataset, episodes_idx, start_steps,
                                  goal_offset_steps, eval_budget, **kwargs):
            latencies = []
            traces = []
            solver = self.policy.solver
            solve = solver.solve
            step = self.step

            def timed_solve(*args, **kwargs):
                before = time.perf_counter()
                result = solve(*args, **kwargs)
                latencies.append(time.perf_counter() - before)
                return result

            def measured_step():
                step()
                traces.append([
                    [env.unwrapped._get_obs().tolist(), float(reward), bool(done)]
                    for env, reward, done in zip(self.envs.unwrapped.envs,
                                                  self.rewards, self.terminateds)
                ])

            solver.solve = timed_solve
            self.step = measured_step
            try:
                result = super().evaluate_from_dataset(
                    dataset, episodes_idx, start_steps, goal_offset_steps, eval_budget, **kwargs
                )
            finally:
                solver.solve = solve
                self.step = step
            episodes = []
            for i, (ep, start, success) in enumerate(zip(episodes_idx, start_steps,
                                                        result["episode_successes"])):
                env = self.envs.unwrapped.envs[i].unwrapped
                state = env._get_obs()
                goal = env.goal_state
                angle = np.arctan2(np.sin(state[4] - goal[4]), np.cos(state[4] - goal[4]))
                episodes.append({
                    "episode": int(ep), "start_step": int(start),
                    "goal_row": int(dataset.offsets[ep]) + int(start) + goal_offset_steps - 1,
                    "success": bool(success),
                    "goal_state": goal.tolist(), "final_state": state.tolist(),
                    "final_task_distance": float(env.eval_state(goal, state)[1]),
                    "final_block_position_error": float(np.linalg.norm(state[2:4] - goal[2:4])),
                    "final_block_orientation_error_rad": abs(float(angle)),
                    "trace": [row[i] for row in traces],
                })
            output = Path(kwargs["video_path"])
            config = OmegaConf.load(output / ".hydra/config.yaml")
            config.world.max_episode_steps = 2 * eval_budget
            config.solver.model = str(checkpoint)
            save_json(output / "resolved-hydra.json", OmegaConf.to_container(config, resolve=True))
            save_json(output / "measurements.json", {
                "device": device, "instrumented": instrumented,
                "success_rate_percent": result["success_rate"],
                "planning_latency_seconds": latencies, "episodes": episodes,
            })
            return result

    swm.World = MeasuredWorld
    script = source / "eval.py"
    code = script.read_text()
    if device == "cpu":
        original = 'model = model.to("cuda")'
        if code.count(original) != 1:
            raise RuntimeError("Expected one hard-coded CUDA assignment in pinned eval.py")
        code = code.replace(original, 'model = model.to("cpu")')
        sys.argv.append("solver.device=cpu")
    sys.argv[0] = str(script)
    exec(compile(code, str(script), "exec"), {"__name__": "__main__", "__file__": str(script)})


if __name__ == "__main__":
    main()
