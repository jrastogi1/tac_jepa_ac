"""Finite force-field test using the pinned upstream GelSight/nut scene.

The cube option in this release disables force fields, so use its SDF nut asset.
This is not yet an Allegro/Xela sensor configuration.
"""
import importlib.util
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
demo_path = root / "external/IsaacLab/scripts/demos/sensors/tacsl_sensor.py"
sys.argv = [
    str(demo_path), "--headless", "--num_envs", "1", "--use_tactile_ff",
    "--contact_object_type", "nut", "--experience", str(root / "configs/physics-headless.kit"),
]
spec = importlib.util.spec_from_file_location("tactile_force_demo", demo_path)
demo = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = demo
spec.loader.exec_module(demo)
app = demo.simulation_app
app.config["fast_shutdown"] = False
import carb
carb.settings.get_settings().set("/app/fastShutdown", False)
try:
    import torch
    import numpy as np
    sim = demo.sim_utils.SimulationContext(
        demo.sim_utils.SimulationCfg(dt=0.005, device="cuda:0",log_dir=str(root/"logs/isaaclab-tacsl"))
    )
    scene = demo.InteractiveScene(demo.NutTactileSceneCfg(num_envs=1, env_spacing=0.2))
    assert scene["tactile_sensor"].cfg.enable_force_field
    assert not scene["tactile_sensor"].cfg.enable_camera_tactile
    sim.reset()
    scene.reset()
    force = torch.tensor([[[0.0, 0.0, -0.1]]], device=sim.device)
    torque = torch.zeros_like(force)
    normal_history, shear_history = [], []
    for _ in range(100):
        scene["contact_object"].permanent_wrench_composer.set_forces_and_torques(force, torque)
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(0.005)
        data = scene["tactile_sensor"].data
        normal, shear = data.tactile_normal_force, data.tactile_shear_force
        assert normal is not None and shear is not None
        assert torch.isfinite(normal).all() and torch.isfinite(shear).all()
        normal_history.append(normal.cpu().numpy().copy())
        shear_history.append(shear.cpu().numpy().copy())
    normal = np.stack(normal_history)
    shear = np.stack(shear_history)
    assert np.abs(normal).max() > 0, "No contact forces recorded"
    np.savez_compressed(root / "logs/tacsl-forces.npz", normal=normal, shear=shear, dt=0.005)
    report = {
        "physics_steps": 100,
        "normal_shape": list(normal.shape),
        "shear_shape": list(shear.shape),
        "normal_absolute_max": float(np.abs(normal).max()),
        "shear_absolute_max": float(np.abs(shear).max()),
        "finite": True,
        "scope": "Upstream GelSight/nut force-field scene; Xela geometry and calibration pending",
    }
    (root / "logs/tacsl-smoke.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
except BaseException:
    import traceback
    traceback.print_exc()
    raise
finally:
    if "sim" in locals():
        type(sim).clear_instance()
    if sys.exc_info()[0] is None:
        app.set_setting("/app/fastShutdown", True)
    app.close(wait_for_replicator=False)
