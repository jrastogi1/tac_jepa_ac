"""Render a fresh simulated hand trajectory and encode a short MP4."""
import argparse
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--prepare", action="store_true")
parser.add_argument("--encode", action="store_true")
args = parser.parse_args()
frames_dir = root / "logs/hand-video-frames"
frames_dir.mkdir(exist_ok=True)

if args.prepare:
    import numpy as np
    from jepa_tactile.layout import XelaLayout
    layout = XelaLayout()
    data = np.load(root / "logs/xela-hand-trajectories.npz")
    indices = np.arange(0, len(data["q"]), 5)  # 100 Hz physics -> 20 fps video.
    names = ["palm_link"] + [f"link_{i}" for i in range(16)]
    base = np.eye(4)
    base[:3, 3] = [0, 0, .5]
    poses = np.array([[base @ layout.fk(data["q"][i])[name] for name in names] for i in indices])
    np.savez(root / "logs/hand-video-poses.npz", names=names, poses=poses,
             taxels=data["taxel_positions_world"][indices])
    raise SystemExit(0)

if args.encode:
    import imageio_ffmpeg
    import subprocess
    output = root / "logs/xela-hand-demo.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-framerate", "20",
                    "-i", str(frames_dir / "%04d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)], check=True)
    print(output, flush=True)
    raise SystemExit(0)

from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "width": 640, "height": 480,
                     "limit_cpu_threads": 16, "multi_gpu": False,
                     "fast_shutdown": False, "renderer": "RaytracedLighting"})
try:
    import numpy as np
    import omni.usd
    import omni.replicator.core as rep
    from pxr import Usd, UsdGeom, UsdLux, Gf
    from PIL import Image
    scene = root / "assets/generated/xela-hand-display.usd"
    assert omni.usd.get_context().open_stage(str(scene))
    stage = omni.usd.get_context().get_stage()
    data = np.load(root / "logs/hand-video-poses.npz")
    body_ops = []
    for name in data["names"]:
        matches = [p for p in stage.Traverse() if p.GetName() == str(name)
                   and str(p.GetPath()).startswith("/World/Hand/")]
        assert len(matches) == 1, str(name)
        xform = UsdGeom.Xformable(matches[0])
        xform.ClearXformOpOrder()
        xform.SetResetXformStack(True)
        body_ops.append(xform.AddTransformOp(opSuffix="video"))
    # Frame from all taxel positions over the whole motion to keep the hand visible.
    points = data["taxels"].reshape(-1, 3)
    low, high = points.min(axis=0), points.max(axis=0)
    target = (low + high) / 2 - np.array([0., 0., .025])
    direction = np.array([1., .7, .6]); direction /= np.linalg.norm(direction)
    eye = target + direction * max(float(np.max(high-low)), .18) * 3.2
    UsdLux.DomeLight.Define(stage, "/World/VideoLight").CreateIntensityAttr(1500.)
    camera = rep.create.camera(position=eye.tolist(), look_at=target.tolist(),
                               focal_length=35., clipping_range=(.001, 10.))
    product = rep.create.render_product(camera, (640, 480))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach(product)
    rep.orchestrator.set_capture_on_play(False)
    dots = UsdGeom.Points(stage.GetPrimAtPath("/World/XelaTaxelOverlay"))
    for i, poses in enumerate(data["poses"]):
        for op, pose in zip(body_ops, poses):
            op.Set(Gf.Matrix4d(pose.T.tolist()))
        dots.GetPointsAttr().Set([Gf.Vec3f(*p.tolist()) for p in data["taxels"][i]])
        for _ in range(3 if i == 0 else 1):
            rep.orchestrator.step(rt_subframes=8, pause_timeline=False)
        pixels = np.asarray(rgb.get_data())[..., :3]
        assert pixels.shape == (480, 640, 3) and pixels.std() > 2
        Image.fromarray(pixels).save(frames_dir / f"{i:04d}.png")
        if i % 10 == 0: print(f"Rendered {i+1}/{len(data['poses'])} frames", flush=True)
    report = {"frames": len(data["poses"]), "fps": 20,
              "duration_s": len(data["poses"])/20,
              "source": "Fresh Isaac Sim 5.1 physics trajectory, rendered in Isaac Sim 6.0",
              "scope": "Controlled hand motion and taxel overlay; no calibrated magnetic readings"}
    (root / "logs/xela-hand-demo.json").write_text(json.dumps(report, indent=2)+"\n")
finally:
    if sys.exc_info()[0] is None: app.set_setting("/app/fastShutdown", True)
    app.close(wait_for_replicator=False)
