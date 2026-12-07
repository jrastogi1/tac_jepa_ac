"""Render paired measured object and target trajectories, annotated with failure evidence."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'contact_hierarchy'))
from trace_video import cube


def choose(root):
    candidates = {}
    for path in sorted(root.glob('shard-*/complete.json')):
        data = json.loads(path.read_text())
        with np.load(path.parent/'initial.npz') as init:
            q,p = init['object'][:,3:7],init['joints']
        for r in data['episodes']:
            i = r['lane']
            candidates.setdefault(r['requested_angle'],[]).append((r,path.parent,q[i],p[i]))
    pairs = {}
    for group in candidates.values():
        good = [x for x in group if x[0]['terminal']]
        if not good:
            continue
        for bad in group:
            key = bad[0]['primary_failure']
            if not key or key in pairs:
                continue
            match = min(good,key=lambda x:2*(1-abs(float(x[2]@bad[2]))) + np.mean((x[3]-bad[3])**2))
            pairs[key] = (match,bad)
    return pairs


def render(path,key,pair):
    series = []
    fontdir = Path(__import__('matplotlib').get_data_path())/'fonts/ttf'
    regular = ImageFont.truetype(str(fontdir/'DejaVuSans.ttf'),20)
    large = ImageFont.truetype(str(fontdir/'DejaVuSans-Bold.ttf'),26)
    for r,folder,*_ in pair:
        with np.load(folder/'trajectory.npz') as data:
            raw = data['trace'][:,r['lane']]
            series.append(raw[raw[:,6].astype(bool)])
    ticks = max(map(len,series))
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
           '-video_size','1000x540','-r','15','-i','-','-an',
           '-vf','tpad=stop_mode=clone:stop_duration=1.5','-c:v','libx264','-pix_fmt','yuv420p',
           '-movflags','+faststart',str(path)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as process:
        for t in range(0,ticks,2):
            img = Image.new('RGB',(1000,540),'#101b28')
            d = ImageDraw.Draw(img)
            d.text((22,18),f"{pair[0][0]['requested_angle']:+.0f}° world Y · {key.replace('-',' ')}",
                   fill='white',font=large)
            d.text((22,56),f"Tick {t+1}/{ticks} · measured cube and goal orientation · real time",
                   fill='#b0c3d4',font=regular)
            for i,(sample,raw) in enumerate(zip(pair,series)):
                item = sample[0]
                s = raw[min(t,len(raw)-1)]
                x = 18+492*i
                d.rounded_rectangle((x,98,x+476,486),radius=12,fill='#233246')
                d.text((x+16,114),('Successful comparison','Terminal failure')[i],font=large,
                       fill=('#a0edd1','#ffb2a5')[i])
                for local,label,q in ((130,'Measured',s[13:17]),(348,'Goal',s[17:21])):
                    cube(d,(x+local,253),q)
                    d.text((x+local-42,336),label,fill='#b0c3d4',font=regular)
                d.text((x+16,374),f"Error {np.degrees(s[0]):.1f}° · Speed {np.linalg.norm(s[7:10]):.2f} rad/s",
                       fill='white',font=regular)
                first = item['first_tick']
                reach = f'First entry {first/30:.2f} s' if first else 'No entry within 5°'
                d.text((x+16,412),f"Near limit {s[2]:.0%} · {reach}",font=regular,fill='#b0c3d4')
                if item['drop_tick'] and t>=item['drop_tick']-1:
                    d.text((x+16,450),'Retention limit exceeded',font=regular,fill='#ffb2a5')
            d.text((22,502),'Joint limit share uses the 0.03 rad threshold. Contact signals omitted for this panel.',
                   fill='#b0c3d4',font=regular)
            process.stdin.write(img.tobytes())
        process.stdin.close()
        if process.wait():
            raise RuntimeError(f'Could not render {path}')


def main(root,out):
    pairs = choose(root)
    if not pairs:
        raise ValueError('No matched successes and failures in completed shards')
    out.mkdir(parents=True,exist_ok=False)
    for key,pair in pairs.items():
        render(out/f'{key}.mp4',key,pair)
    (out/'manifest.json').write_text(json.dumps({k:[dict(shard=str(r[1]),lane=r[0]['lane'],
                                    error=r[0]['error_final']) for r in pair]
                                    for k,pair in pairs.items()},indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    main(a.root,a.output)
