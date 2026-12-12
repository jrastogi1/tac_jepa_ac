"""Render measured rollouts from the two leading JEPA progress policies."""
import argparse,json,sys,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));OUT=ROOT/'runs/jepa-best-evaluation-rollouts'
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--encode',action='store_true');p.add_argument('--output',type=Path,default=OUT);p.add_argument('--subframes',type=int,default=24);a=p.parse_args();OUT=a.output.resolve()
names=[entry['name']for entry in json.loads((OUT/'manifest.json').read_text())]
if a.encode:
 import numpy as np,imageio_ffmpeg
 from PIL import Image,ImageDraw,ImageFont
 for name in names:
  data=np.load(OUT/(name+'-poses.npz'));n=len(data['poses']);destination=OUT/(name+'.mp4');metadata=json.loads((OUT/(name+'.json')).read_text())
  font=ImageFont.truetype(str(ROOT/'.venv/lib/python3.11/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf'),18)
  for frame in range(n):
   path=OUT/(name+'-frames')/f'{frame:04d}.png';picture=Image.open(path).convert('RGB');draw=ImageDraw.Draw(picture);draw.rectangle((0,0,960,91),fill=(20,23,29))
   if name=='training-data':
    lines=[f"Recorded training episode {metadata['episode_id']} | constant finger action",'Physical replay of the saved reset and recorded actions | train split',f"Rotation from start: {data['errors'][frame]:.1f} deg | t={data['time'][frame]:.2f}s | 0.25x speed"]
   else:
    lines=[f"{metadata['title']} | {metadata.get('run_label','seed 1')}",metadata['caption'],f"Angular error: {data['errors'][frame]:.1f} deg | t={data['time'][frame]:.2f}s | 0.25x speed"]
   for i,line in enumerate(lines):draw.text((12,7+i*27),line,font=font,fill='white')
   if frame==n-1 and name!='training-data':
    success=metadata['success'];draw.rectangle((12,640,690,679),fill=(20,100,55)if success else(125,35,35));draw.text((24,648),metadata.get('end_label','TARGET REACHED' if success else 'TARGET NOT REACHED'),font=font,fill='white')
   picture.save(path)
  subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-framerate','7.5','-i',str(OUT/(name+'-frames')/'%04d.png'),'-vf','tpad=start_mode=clone:start_duration=1:stop_mode=clone:stop_duration=2','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(destination)],check=True)
  print(destination,flush=True)
 raise SystemExit(0)
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'width':960,'height':720,'limit_cpu_threads':4,'multi_gpu':False,'fast_shutdown':False,'renderer':'RaytracedLighting'})
try:
 import numpy as np,omni.usd
 import omni.replicator.core as rep
 from pxr import UsdGeom,UsdLux,Gf
 from PIL import Image,ImageDraw,ImageFont
 fontpath=ROOT/'.venv/lib/python3.11/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf'
 font=ImageFont.truetype(str(fontpath),19)if fontpath.exists()else ImageFont.load_default()
 for name in names:
  metadata=json.loads((OUT/(name+'.json')).read_text());data=np.load(OUT/(name+'-poses.npz'));poses=data['poses'];paths=data['paths'];directory=OUT/(name+'-frames');directory.mkdir(exist_ok=True)
  print('Loading scene',name,flush=True)
  assert omni.usd.get_context().open_stage(str(OUT/(name+'-display.usdc')))
  stage=omni.usd.get_context().get_stage();print('Stage opened',name,flush=True)
  app.set_setting('/rtx/post/tvNoise/enabled',False);app.set_setting('/rtx/post/motionblur/enabled',False)
  app.set_setting('/rtx/directLighting/sampledLighting/irradiance/denoiser/enabled',True);app.set_setting('/rtx/reflections/denoiser/enabled',True)
  rep.settings.set_render_rtx_realtime(antialiasing='FXAA')
  UsdLux.DomeLight.Define(stage,'/World/VideoDome').CreateIntensityAttr(1400.)
  light=UsdLux.DistantLight.Define(stage,'/World/VideoSun');light.CreateIntensityAttr(2200.);UsdGeom.Xformable(light.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(25,-35,20))
  print('Renderer settings ready',name,flush=True)
  # Colored corner markers make the asymmetric object's rotation visible.
  for i,(xyz,color)in enumerate([((.0225,.0175,.0275),(1.,.05,.05)),((-.0225,.0175,.0275),(.05,1.,.1)),((.0225,-.0175,.0275),(.05,.2,1.))]):
   dot=UsdGeom.Sphere.Define(stage,str(paths[-1])+f'/VideoCorner{i}');dot.CreateRadiusAttr(.0025);dot.CreateDisplayColorAttr([color]);dot.AddTranslateOp().Set(Gf.Vec3d(*xyz))
  center=poses[0,:-1,:3].mean(0);center=.6*center+.4*poses[0,-1,:3]
  eye=center+np.array([.28,-.27,.28])
  camera=rep.create.camera(position=eye.tolist(),look_at=center.tolist(),focal_length=45.,clipping_range=(.001,10.))
  product=rep.create.render_product(camera,(960,720));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach(product);rep.orchestrator.set_capture_on_play(False)
  print('Camera ready',name,flush=True)
  ops=[]
  for path in paths:
   prim=stage.GetPrimAtPath(str(path));assert prim.IsValid(),path
   xf=UsdGeom.Xformable(prim);xf.ClearXformOpOrder();xf.SetResetXformStack(True);ops.append((xf.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble),xf.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble)))
  for frame,values in enumerate(poses):
   for (translation,orientation),v in zip(ops,values):translation.Set(Gf.Vec3d(*v[:3].tolist()));orientation.Set(Gf.Quatd(float(v[3]),Gf.Vec3d(*v[4:7].tolist())))
   for _ in range(4 if frame==0 else 1):rep.orchestrator.step(rt_subframes=a.subframes,pause_timeline=False)
   pixels=np.asarray(rgb.get_data())[...,:3]
   for retry in range(60):
    if pixels.shape==(720,960,3)and pixels.std()>2:break
    rep.orchestrator.step(rt_subframes=a.subframes,pause_timeline=False);pixels=np.asarray(rgb.get_data())[...,:3]
   assert pixels.shape==(720,960,3)and pixels.std()>2
   image=Image.fromarray(pixels);draw=ImageDraw.Draw(image);draw.rectangle((0,0,960,91),fill=(20,23,29))
   if name=='training-data':
    lines=[f"Recorded training episode {metadata['episode_id']} | constant finger action",'Physical replay of the saved reset and recorded actions | train split',f"Rotation from start: {data['errors'][frame]:.1f} deg | t={data['time'][frame]:.2f}s | 0.25x speed"]
   else:
    lines=[f"{metadata['title']} | {metadata.get('run_label','seed 1')}",metadata['caption'],f"Angular error: {data['errors'][frame]:.1f} deg | t={data['time'][frame]:.2f}s | 0.25x speed"]
   for i,line in enumerate(lines):draw.text((12,7+i*27),line,font=font,fill='white')
   draw.rectangle((0,690,960,720),fill=(20,23,29));draw.text((12,694),'Colored corner markers added for visibility',font=font,fill=(210,210,210))
   if frame==len(poses)-1 and name!='training-data':
    success=metadata['success'];draw.rectangle((12,640,690,679),fill=(20,100,55)if success else(125,35,35));draw.text((24,648),metadata.get('end_label','TARGET REACHED' if success else 'TARGET NOT REACHED'),font=font,fill='white')
   image.save(directory/f'{frame:04d}.png')
   if frame%20==0:print(f'Rendered {name}: {frame+1}/{len(poses)}',flush=True)
  rgb.detach([product]);product.destroy()
finally:
 if sys.exc_info()[0]is not None:
  import traceback,os;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
 app.set_setting('/app/fastShutdown',True);app.close(wait_for_replicator=False)
