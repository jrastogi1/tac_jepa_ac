"""Check a single Allegro articulation responds to joint position targets."""
import json
import sys
from pathlib import Path
from isaacsim import SimulationApp

root = Path(__file__).resolve().parents[1]
app = SimulationApp(
    {"headless": True, "fast_shutdown": False}, experience=str(root / "configs/physics-headless.kit")
)
try:
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation
    from isaaclab_assets import ALLEGRO_HAND_CFG

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.01, device="cuda:0",log_dir=str(root/"logs/isaaclab-allegro")))
    ground = sim_utils.GroundPlaneCfg()
    ground.func("/World/Ground", ground)
    robot = Articulation(ALLEGRO_HAND_CFG.replace(prim_path="/World/Hand"))
    sim.reset()
    robot.reset()
    initial = robot.data.joint_pos.clone()
    limits = robot.data.soft_joint_pos_limits
    target = torch.clamp(initial + 0.1, min=limits[..., 0], max=limits[..., 1])
    for _ in range(100):
        robot.set_joint_position_target(target)
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(0.01)
    positions = robot.data.joint_pos
    movement = (positions - initial).abs().max().item()
    assert robot.num_joints == 16, robot.num_joints
    assert torch.isfinite(positions).all()
    assert movement > 0.005, f"No appreciable joint response: {movement}"
    report = {
        "joint_count": robot.num_joints,
        "physics_steps": 100,
        "maximum_joint_motion_rad": movement,
        "finite": True,
        "scope": "Hand articulation and joint control only; object contacts and Xela integration pending",
    }
    (root / "logs/allegro-smoke.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
except BaseException:
    import traceback
    traceback.print_exc()
    raise
finally:
    # Unsubscribe Lab's STOP callback, which otherwise waits for GUI resume.
    if "sim" in locals():
        type(sim).clear_instance()
    # Kit's fast exit avoids collecting live PhysX wrappers after plugin unload.
    # Preserve normal exception propagation on failure.
    if sys.exc_info()[0] is None:
        app.set_setting("/app/fastShutdown", True)
    app.close(wait_for_replicator=False)
