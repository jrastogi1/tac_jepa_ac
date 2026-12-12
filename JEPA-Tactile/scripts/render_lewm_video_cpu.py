"""Render the captured Allegro meshes and recorded object poses to a comparison MP4."""
import argparse
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('capture', type=Path)
args = parser.parse_args()
root = args.capture
font_dir = Path(__import__('matplotlib').get_data_path())/'fonts/ttf'
title = ImageFont.truetype(str(font_dir/'DejaVuSans-Bold.ttf'), 30)
heading = ImageFont.truetype(str(font_dir/'DejaVuSans-Bold.ttf'), 24)
regular = ImageFont.truetype(str(font_dir/'DejaVuSans.ttf'), 19)
small = ImageFont.truetype(str(font_dir/'DejaVuSans.ttf'), 15)
eye = np.array([.52, -.76, .63])
eye /= np.linalg.norm(eye)
right = np.cross([0., 0., 1.], eye)
right /= np.linalg.norm(right)
up = np.cross(eye, right)
view = np.stack((right, -up, eye), axis=1)
light = np.array([-.35, -.67, .66])
faces = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
box = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]]) * [.0225, .0175, .0275]


def meshes(path, paths):
    stage = Usd.Stage.Open(str(path.resolve()))
    path_ids = {str(path): i for i, path in enumerate(paths)}
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        image = UsdGeom.Imageable(prim)
        if image.ComputePurpose() == 'guide' or image.ComputeVisibility() == 'invisible':
            continue
        body = prim
        while body and str(body.GetPath()) not in path_ids:
            body = body.GetParent()
        if not body:
            continue
        mesh = UsdGeom.Mesh(prim)
        transform = UsdGeom.XformCache().ComputeRelativeTransform(prim, body)[0]
        local = np.array([transform.Transform(p) for p in mesh.GetPointsAttr().Get()])
        vertices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        triangles = []
        start = 0
        for count in mesh.GetFaceVertexCountsAttr().Get():
            for j in range(1, count-1):
                triangles.append((vertices[start], vertices[start+j], vertices[start+j+1]))
            start += count
        yield path_ids[str(body.GetPath())], local[np.asarray(triangles)], np.array([148, 165, 184])


def load_clip(name):
    data = np.load(root/f'{name}-poses.npz')
    poses, errors = data['poses'], data['errors']
    scene = list(meshes(root/f'{name}-display.usdc', data['paths']))
    assert scene
    for vertices, color in zip(faces.reshape(6, 2, 3),
                               [[180, 97, 22], [245, 181, 61], [239, 118, 34],
                                [250, 210, 100], [193, 79, 27], [217, 153, 58]]):
        scene.append((poses.shape[1]-1, box[vertices], np.array(color)))
    center = .32 * poses[0, 1, :3] + .68 * poses[0, -1, :3]
    return poses, errors, center, scene


clips = [load_clip(name) for name in ('success', 'failure')]
assert len(clips[0][0]) == len(clips[1][0]) == 51


def panel(draw, clip, tick, x):
    poses, errors, center, scene = clip
    pose = poses[tick]
    rotations = Rotation.from_quat(pose[:, [4, 5, 6, 3]]).as_matrix()
    points, colors = [], []
    for body, triangles, color in scene:
        world = triangles @ rotations[body].T + pose[body, :3] - center
        normal = np.cross(world[:, 1] - world[:, 0], world[:, 2] - world[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        lit = .47 + .53 * np.maximum(normal @ light, 0)
        points.append(world @ view)
        colors.append((lit[:, None]*color).astype(np.uint8))
    points, colors = np.concatenate(points), np.concatenate(colors)
    pixel = np.rint(points[..., :2] * 1450 + [x + 310, 315]).astype(int)
    for index in np.argsort(points[..., 2].mean(axis=1)):
        draw.polygon([tuple(p) for p in pixel[index]], fill=tuple(colors[index]))
    draw.text((x+24, 528), f'Angular error   {errors[tick]:.1f}°', font=heading, fill='#f0f4f7')
    chart_x, chart_y = x+27, 650
    draw.line([(chart_x, chart_y-4), (chart_x+559, chart_y-4)], fill='#5e9b81', width=2)
    trace = [(chart_x + j*559/50, chart_y - 66*np.clip(e, 0, 80)/80)
             for j, e in enumerate(errors[:tick+1])]
    if len(trace) > 1:
        draw.line(trace, fill='#f7b64e', width=3)
    draw.text((x+24, 659), 'Error over time · green line = 5° tolerance', font=small, fill='#a8b6c6')


target = root/'lewm-60-degree-rollouts.mp4'
command = [imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-hide_banner', '-loglevel', 'error',
           '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1280x720', '-r', '15', '-i', '-',
           '-vf', 'tpad=start_mode=clone:start_duration=1:stop_mode=clone:stop_duration=2',
           '-an', '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
           str(target)]
with subprocess.Popen(command, stdin=subprocess.PIPE) as ffmpeg:
    for tick in range(51):
        frame = Image.new('RGB', (1280, 720), '#0c1420')
        draw = ImageDraw.Draw(frame)
        draw.text((28, 16), 'LeWM rollout comparison · +60° about world Y', font=title, fill='#f7f9fb')
        draw.text((29, 54), f'Same grasp · 0.5× playback · t = {tick / 30:.2f} s',
                  font=regular, fill='#bac6d3')
        for clip, x, label, color in zip(clips, (18, 648),
                                         ('Successful trial', 'Unsuccessful trial'), ('#8ae5b4', '#ffad9f')):
            draw.rounded_rectangle((x, 92, x+613, 694), radius=16, fill='#172435')
            panel(draw, clip, tick, x)
            draw.text((x+24, 109), label, font=heading, fill=color)
        if tick == 50:
            frame.save(root/'comparison-preview.png')
        ffmpeg.stdin.write(frame.tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise RuntimeError('MP4 encoding failed')
print(target)
