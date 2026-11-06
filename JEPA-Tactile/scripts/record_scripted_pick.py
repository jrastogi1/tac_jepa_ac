"""Render measured physics poses, then encode a scripted-pick MP4."""
import argparse,json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--name',default='scripted-pick')
p.add_argument('--encode',action='store_true');p.add_argument('--max-frames',type=int)
args=p.parse_args();directory=root/f'logs/{args.name}-frames';directory.mkdir(exist_ok=True)
if args.encode:
    import imageio_ffmpeg,subprocess,numpy as np
    data=np.load(root/f'logs/{args.name}-trajectory.npz');n=len(data['poses'])
    output=root/f'logs/{args.name}.mp4'
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-framerate',str(int(data['fps'])),
        '-i',str(directory/'%04d.png'),'-vf','tpad=stop_mode=clone:stop_duration=2',
        '-frames:v',str(n+2*int(data['fps'])),'-c:v','libx264','-crf','20',
        '-pix_fmt','yuv420p','-movflags','+faststart',str(output)],check=True)
    print(output);raise SystemExit(0)
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'width':960,'height':720,'limit_cpu_threads':4,
    'multi_gpu':False,'fast_shutdown':False,'renderer':'RaytracedLighting'})
try:
    import numpy as np
    import omni.usd
    import omni.replicator.core as rep
    from pxr import UsdGeom,UsdLux,Gf
    from PIL import Image,ImageDraw
    assert omni.usd.get_context().open_stage(str(root/f'assets/generated/{args.name}-display.usd'))
    stage=omni.usd.get_context().get_stage()
    from jepa_tactile.usd_scene import render_only
    render_only(stage)
    # Disable synthetic film grain and use available spatial denoisers; no
    # graphics settings alter the recorded simulation's motion or contacts.
    app.set_setting('/rtx/post/tvNoise/enabled',False)
    app.set_setting('/rtx/post/motionblur/enabled',False)
    app.set_setting('/rtx/directLighting/sampledLighting/irradiance/denoiser/enabled',True)
    app.set_setting('/rtx/reflections/denoiser/enabled',True)
    rep.settings.set_render_rtx_realtime(antialiasing='FXAA')
    UsdLux.DomeLight.Define(stage,'/World/VideoLight').CreateIntensityAttr(600.)
    camera=rep.create.camera(position=(-1.0,-1.6,1.15),look_at=(.4,0,.40),focal_length=32.,clipping_range=(.001,10.))
    product=rep.create.render_product(camera,(960,720));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach(product)
    rep.orchestrator.set_capture_on_play(False)
    data=np.load(root/f'logs/{args.name}-trajectory.npz');report=json.loads((root/f'logs/{args.name}.json').read_text())
    ops=[]
    for path in data['paths']:
        prim=stage.GetPrimAtPath(str(path));assert prim.IsValid(),path
        xf=UsdGeom.Xformable(prim);xf.ClearXformOpOrder();xf.SetResetXformStack(True)
        ops.append((xf.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble),xf.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble)))
    total=len(data['poses'])if args.max_frames is None else min(args.max_frames,len(data['poses']))
    maximum=-1.
    for i,poses in enumerate(data['poses'][:total]):
        for (translation,orientation),v in zip(ops,poses):
            translation.Set(Gf.Vec3d(*v[:3].tolist()));orientation.Set(Gf.Quatd(float(v[3]),Gf.Vec3d(*v[4:7].tolist())))
        for _ in range(4 if i==0 else 1):rep.orchestrator.step(rt_subframes=8,pause_timeline=False)
        pixels=np.asarray(rgb.get_data())[...,:3]
        for retry in range(60):
            if pixels.shape==(720,960,3) and pixels.std()>2:break
            rep.orchestrator.step(rt_subframes=8,pause_timeline=False)
            app.update()
            pixels=np.asarray(rgb.get_data())[...,:3]
        assert pixels.shape==(720,960,3)and pixels.std()>2, (pixels.shape, float(pixels.std()))
        image=Image.fromarray(pixels);draw=ImageDraw.Draw(image)
        position=data['object_position'][i];maximum=max(maximum,float(position[2]-report['environment_config']['table_height']))
        distance=float(np.linalg.norm(position-np.array(report['goal'])))
        draw.rectangle((0,0,960,44),fill=(20,20,20))
        draw.text((12,7),f'{report.get("video_label", "Scripted physical grasp")} | {str(data["phase"][i])} | t={float(data["time_s"][i]):.2f}s',fill='white')
        draw.text((12,25),f'Object height above shelf: {position[2]-report["environment_config"]["table_height"]:.3f} m | Goal distance: {distance:.3f} m',fill='white')
        if i==len(data['poses'])-1 and report['success']:
            draw.rectangle((10,660,560,700),fill=(15,110,40));draw.text((24,675),'SUCCESS: lifted and transported while held',fill='white')
        image.save(directory/f'{i:04d}.png')
        if i%20==0:print('Rendered',i+1,'/',total,flush=True)
    print('Frames saved',directory,flush=True)
finally:
    if sys.exc_info()[0]is not None:
        import traceback,os;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    app.set_setting('/app/fastShutdown',True);app.close(wait_for_replicator=False)
