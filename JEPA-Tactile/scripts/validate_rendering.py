"""Validate the standalone RTX renderer by producing a nonuniform RGB image."""
import argparse
import json
from pathlib import Path
import sys

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--scene",type=Path)
parser.add_argument("--root-prim", default="/World/Hand")
parser.add_argument("--name", help="Output basename under logs")
parser.add_argument("--eye", type=float,nargs=3)
parser.add_argument("--target", type=float,nargs=3)
parser.add_argument("--light-intensity",type=float,default=1500.,help="Dome brightness for readable scene previews")
args=parser.parse_args()
from isaacsim import SimulationApp
app=SimulationApp({"headless":True,"width":640,"height":480,"limit_cpu_threads":16,
    "multi_gpu":False,"fast_shutdown":False,"renderer":"RaytracedLighting"})
try:
    import numpy as np
    import omni.usd
    import omni.replicator.core as rep
    from pxr import Usd, UsdGeom, UsdLux, Gf
    if args.scene:
        if not args.scene.is_file(): raise FileNotFoundError(args.scene)
        if not omni.usd.get_context().open_stage(str(args.scene)):
            raise RuntimeError("Could not open hand scene")
    stage=omni.usd.get_context().get_stage()
    expanded=0
    if args.scene:
        from jepa_tactile.usd_scene import render_only
        expanded=render_only(stage)
    if not args.scene:
        cube=UsdGeom.Cube.Define(stage,"/World/TestCube")
        cube.CreateSizeAttr(.04)
        cube.AddTranslateOp().Set(Gf.Vec3d(0,0,.5))
        cube.CreateDisplayColorAttr([(0.2,0.7,0.3)])
    light=UsdLux.DomeLight.Define(stage,"/World/ValidationLight")
    light.CreateIntensityAttr(args.light_intensity)
    eye, target = (.33,.24,.7), (0,0,.5)
    if args.scene:
        hand=stage.GetPrimAtPath(args.root_prim)
        if not hand.IsValid(): raise ValueError(f"Scene is missing {args.root_prim}")
        bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(),["default","render","proxy"]).ComputeWorldBound(hand).ComputeAlignedRange()
        low,high=np.array(bounds.GetMin()),np.array(bounds.GetMax())
        target=(low+high)/2
        direction=np.array([1.,.7,.6]);direction/=np.linalg.norm(direction)
        eye=target+direction*np.max(high-low)*2.8
        eye,target=eye.tolist(),target.tolist()
    if args.eye is not None: eye=args.eye
    if args.target is not None: target=args.target
    camera=rep.create.camera(position=eye,look_at=target,focal_length=35.,clipping_range=(.001,10.))
    product=rep.create.render_product(camera,(640,480))
    rgb=rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach(product)
    rep.orchestrator.set_capture_on_play(False)
    for _ in range(3): rep.orchestrator.step(rt_subframes=16,pause_timeline=False)
    pixels=rgb.get_data()
    if pixels.ndim!=3 or pixels.shape[:2]!=(480,640):
        raise AssertionError(f"Unexpected render shape {pixels.shape}")
    from PIL import Image
    name=args.name or ("xela-hand-render" if args.scene else "standalone-render")
    Image.fromarray(pixels[...,:3]).save(root/f"logs/{name}.png")
    print({"rgb_min":float(pixels[...,:3].min()),"rgb_max":float(pixels[...,:3].max()),
           "rgb_std":float(pixels[...,:3].std())},flush=True)
    assert np.isfinite(pixels).all() and pixels[...,:3].std()>2, "Blank/nonfinite render"
    report={"standalone_rtx_startup":True,"image_shape":list(pixels.shape),
        "rgb_std":float(pixels[...,:3].std()),"image":f"logs/{name}.png",
        "scene":str(args.scene) if args.scene else "generated cube",
        "physics_disabled_for_visualization":bool(args.scene),"expanded_instances":expanded,
        "isaac_sim":"6.0.0","display_mode":"offscreen headless; no interactive display required"}
    (root/f"logs/{name}.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
except BaseException:
    import traceback;traceback.print_exc();raise
finally:
    if sys.exc_info()[0] is None: app.set_setting("/app/fastShutdown",True)
    app.close(wait_for_replicator=False)
