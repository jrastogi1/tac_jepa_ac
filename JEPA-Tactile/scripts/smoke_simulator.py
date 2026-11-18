"""Minimal headless physics startup; no camera rendering or robot task yet."""
import json
from pathlib import Path
from isaacsim import SimulationApp

root = Path(__file__).resolve().parents[1]
app = SimulationApp(
    {"headless": True, "width": 320, "height": 240, "create_new_stage": True, "fast_shutdown": False},
    experience=str(root / "configs/physics-headless.kit"),
)
try:
    import torch
    from isaacsim.core.api import World
    world = World(physics_dt=0.01, rendering_dt=0.01, backend="torch", device="cuda:0")
    world.scene.add_default_ground_plane()
    world.reset()
    for _ in range(10):
        world.step(render=False)
    report = {
        "headless_startup": True,
        "experience": "physics-headless; no camera/viewport rendering",
        "physics_steps": 10,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0),
    }
    Path("logs/simulator-smoke.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
except BaseException:
    import traceback
    traceback.print_exc()
    raise
finally:
    app.close(wait_for_replicator=False)
