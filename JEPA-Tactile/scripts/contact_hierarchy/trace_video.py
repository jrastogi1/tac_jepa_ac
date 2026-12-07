"""Make side-by-side videos of measured cuboid orientation and fingertip contacts."""

import argparse
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

EDGES = ((0,1),(0,2),(0,4),(1,3),(1,5),(2,3),(2,6),(3,7),(4,5),(4,6),(5,7),(6,7))
VERTICES = np.asarray([(x,y,z) for x in (-.0225,.0225) for y in (-.0175,.0175) for z in (-.0275,.0275)])
CAMERA = np.asarray([[.83,.55,0.],[-.30,.45,-.84]])


def cube(draw, center, quaternion):
    w, x, y, z = quaternion / np.linalg.norm(quaternion)
    r = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                  [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                  [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
    coords = VERTICES @ r.T @ CAMERA.T * 2050 + center
    for a,b in EDGES:
        draw.line([tuple(coords[a]),tuple(coords[b])], fill='#d1dce6', width=3)
    for node, color in ((0,'#f77b70'),(4,'#78ccbe'),(7,'#f3c566')):
        x0,y0=coords[node]
        draw.ellipse((x0-5,y0-5,x0+5,y0+5), fill=color)


def render(output, title, source, samples):
    fps = 15
    length = min(len(x[1]) for x in samples)
    font = ImageFont.truetype('DejaVuSans.ttf', 19)
    large = ImageFont.truetype('DejaVuSans.ttf', 25)
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(),'-y','-v','error','-f','rawvideo','-pixel_format','rgb24',
           '-video_size','960x480','-framerate',str(fps),'-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p',
           '-movflags','+faststart',str(output)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as video:
        for tick in list(range(1,length,2)) + [length-1]*15:
            im = Image.new('RGB',(960,480),'#171d24')
            d = ImageDraw.Draw(im)
            d.text((24,20),title,font=large,fill='white')
            d.text((24,58),source,font=font,fill='#aebdcd')
            for panel, (label, q, error, contact, dropped) in enumerate(samples):
                x = 24 + 468*panel
                d.rounded_rectangle((x,101,x+444,427),radius=12,fill='#25303c')
                d.text((x+15,117),label,font=font,fill='white')
                cube(d,(x+220,246),q[tick])
                e=float(error[tick])
                status = 'Dropped' if dropped[tick] else f'{e:.1f}° orientation error'
                color = '#f77b70' if dropped[tick] else '#78ccbe' if e<=5 else '#e6eef6'
                d.text((x+15,355),status,font=font,fill=color)
                for finger,(name,active) in enumerate(zip(('Index','Middle','Ring','Thumb'),contact[tick])):
                    d.text((x+15+107*finger,391),name,font=font,fill='#78ccbe' if active else '#8e9eaf')
            d.text((24,447),f'Tick {tick+1}/{length}    •    {(tick+1)/30:.2f} s    •    Green finger labels indicate contact',
                   font=font,fill='#aebdcd')
            video.stdin.write(im.tobytes())
        video.stdin.close()
        if video.wait():
            raise RuntimeError(f'Video encoding failed for {output}')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dense', type=Path)
    p.add_argument('oracle', type=Path)
    p.add_argument('output', type=Path)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    dense=json.loads((args.dense/'evaluation.json').read_text())
    with np.load(args.dense/'traces.npz') as archive:
        trace=archive['trace']
    manifest={}
    for angle in (90,120,-150):
        samples=[]
        selection=[]
        for success in (True,False):
            idx,row=next((i,r) for i,r in enumerate(dense['episodes'])
                         if r['angle']==angle and bool(r['horizons']['600']['terminal'])==success)
            sample=trace[idx]
            drop=row['horizons']['600']['drop_tick']
            samples.append((f'{"Success" if success else "Failure"}  |  grasp {row["grasp"]}',
                            sample[:,3:7],sample[:,14],sample[:,10:14].astype(bool),
                            (np.arange(len(sample))+1>=drop)&(drop>0)))
            selection.append(dict(episode_index=idx,grasp=row['grasp'],repeat=row['repeat']))
        name=f'{abs(angle)}-degrees.mp4'
        render(args.output/name,f'{angle:+}° world-Y target','Frozen PPO • validation • measured cuboid replay',samples)
        manifest[name]=selection

    import torch

    data=torch.load(args.oracle/'trajectories.pt',map_location='cpu',weights_only=True)
    oracle=json.loads((args.oracle/'oracle.json').read_text())
    samples=[]
    selection=[]
    for success in (True,False):
        lane,row=next((i,r) for i,r in enumerate(oracle['checkpoints']['160'])
                      if r['direction']==1 and r['terminal']==success)
        timeline=data['trace']
        q=np.stack([t['object_state'][lane,3:7] for t in timeline])
        error=np.array([float(t['error'][lane]) for t in timeline])
        contact=np.stack([t['contact_mask'][lane] for t in timeline])
        dropped=np.array([bool(t['dropped'][lane]) for t in timeline])
        samples.append((f'{"Success" if success else "Failure"}  |  handoff {row["row"]}',q,error,contact,dropped))
        selection.append(row)
    name='180-degrees.mp4'
    render(args.output/name,'+180° world-Y target','Physical MPC from +90° handoffs • training • second-leg replay',samples)
    manifest[name]=selection
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False))
