"""Capture pre-command multimodal stock Allegro trajectories at 30 Hz."""
import argparse
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from stage1_paths import ROOT,TEACHER,GROUPS,atomic,read,sha

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
sys.path.insert(0,str(REPO/"scripts/tactile_gawm"))
from scripts.tactile_gawm.sim import Contact,FrozenTeacher,TICKS,goal_bank,reset_scene,sim,multiply,quat_conj

EYES=((.30,-.42,.83),(-.33,-.43,.68))
FOCUS=(0.,-.16,.53)


def configure():
    from isaaclab.sensors import TiledCamera,TiledCameraCfg
    from isaaclab.sim import PinholeCameraCfg
    from environment import PrecisionEnv

    original=PrecisionEnv._setup_scene
    specs=[]
    def setup(env):
        original(env)
        for i,eye in enumerate(EYES):
            back=np.array(eye)-FOCUS
            back/=np.linalg.norm(back)
            right=np.cross([0,0,1],back)
            right/=np.linalg.norm(right)
            quat=Rotation.from_matrix(np.column_stack((right,np.cross(back,right),back))).as_quat(scalar_first=True)
            intr=dict(focal_length=28.,horizontal_aperture=21.,clipping_range=(.04,5.))
            cfg=TiledCameraCfg(prim_path=f"/World/envs/env_.*/Stage1Camera{i}",width=128,height=128,
                update_period=0.,data_types=["rgb"],spawn=PinholeCameraCfg(**intr),
                offset=TiledCameraCfg.OffsetCfg(pos=eye,rot=tuple(quat),convention="opengl"))
            env.scene.sensors[f"stage1_{i}"]=TiledCamera(cfg)
            specs.append(dict(position_m=eye,orientation_wxyz=quat.tolist(),convention="opengl",**intr))
    PrecisionEnv._setup_scene=setup
    return specs


def unscale(target,lo,hi):
    return (2*(target-lo)/(hi-lo)-1).clamp(-1,1)


def probe(action,targets,phase,group,joints):
    finger=int((phase//90)%4)
    t=phase%90
    # Raised cosine with a recovery hold. Groups have different signs
    # and a smaller coordinated motion in the adjacent finger.
    pulse=.5-.5*math.cos(2*math.pi*min(t,60)/60)
    change=torch.zeros_like(action)
    change[:,joints[finger]]=.04*pulse*torch.where(group[:,None]%2==0,1.,-1.)
    change[:,joints[(finger+1)%4]]=-.02*pulse
    return (targets+change).clamp(-1,1)


@torch.inference_mode()
def collect(a):
    from PIL import Image
    from scripts.geometry_precision_ppo.geometry import properties
    from isaaclab.utils.math import quat_apply_inverse
    torch.set_num_threads(2)
    qual=read(Path("runs/tactile-gawm/G0/teacher_qualification.json"))
    if not qual["qualified"]:
        raise RuntimeError("Native PPO teacher has not qualified")
    teacher=FrozenTeacher(TEACHER,require_original=False).cuda().eval()
    if teacher.metadata["completed"]!=20250:
        raise ValueError("Incorrect teacher checkpoint")
    specs=configure() if not a.raster else [dict(position=eye,target=FOCUS,focal_length=28,horizontal_aperture=21) for eye in EYES]
    n=a.envs
    env,vec=sim(n,a.seed,True,TICKS)
    if (env.cfg.sim.dt,env.cfg.decimation,env.max_episode_length,env.cfg.act_moving_average)!=(1/120,4,600,1.):
        raise ValueError("Stock timing or actuator dynamics changed")
    sensor=Contact(env,{"F6"},corrected_centroid=True)
    renderer=None
    if a.raster:
        from raster import Render
        renderer=Render(env,EYES,FOCUS)
    cameras=[] if renderer is not None else [env.scene.sensors[f"stage1_{i}"] for i in range(2)]
    joint_names=env.hand.joint_names
    fingers=[[j for j,name in enumerate(joint_names) if name.startswith(finger+"_")]
             for finger in ("index","middle","ring","thumb")]
    if sorted(j for ids in fingers for j in ids)!=list(range(16)):
        raise ValueError(f"Cannot map stock fingers from {joint_names}")
    palms=[i for i,name in enumerate(env.hand.body_names) if "palm" in name.lower()]
    palm=palms[0] if len(palms)==1 else 0
    a.output.mkdir(parents=True,exist_ok=True)
    asset=properties(env)
    from pxr import UsdGeom
    from pxr import Gf
    cache=UsdGeom.XformCache()
    sizes=[]
    for item in asset["collision"]:
        prim=env.sim.stage.GetPrimAtPath(item["prim"])
        if prim.IsA(UsdGeom.Mesh):
            points=UsdGeom.Mesh(prim).GetPointsAttr().Get()
        elif prim.IsA(UsdGeom.Cube):
            half=UsdGeom.Cube(prim).GetSizeAttr().Get()/2
            points=[Gf.Vec3f(i*half,j*half,k*half) for i in (-1,1) for j in (-1,1) for k in (-1,1)]
        else:
            raise ValueError(f"Unsupported stock collider {item['prim']}")
        matrix=np.array(cache.GetLocalToWorldTransform(prim))
        spans=np.ptp(np.asarray(points),axis=0)*np.linalg.norm(matrix[:3,:3],axis=1)
        item["measured_local_side_m"]=spans.tolist()
        sizes.append(spans)
    if len(sizes)!=1 or np.ptp(sizes[0])>1e-4:
        raise ValueError(f"Cube symmetry requires a single isotropic collider: {sizes}")
    provenance_symmetry="24 proper rotations of isotropic cube, only for palm-relative orientation"
    provenance=dict(teacher=str(TEACHER),teacher_sha256=sha(TEACHER),camera=specs,asset=asset,
                    renderer="synchronized USD mesh raster" if a.raster else "Isaac TiledCamera",palm_body=env.hand.body_names[palm],
                    render_interval=env.cfg.sim.render_interval,decision_hz=30,physics_hz=120,
                    episode_decisions=600,actuator_moving_average=env.cfg.act_moving_average,
                    fall_distance_m=env.cfg.fall_dist,excursion_m=.1,quaternion="wxyz",
                    stock_rgb_texture=renderer.texture_name if renderer else "native USD materials",geometric_symmetry=provenance_symmetry,velocity_frame="world",position_frame="palm",F6=576,RGB=[2,128,128,3],
                    RGB_codec="lossless uint8 temporal modulo delta in compressed NPZ",
                    inputs=["rgb","f6","joint_pos","joint_vel","previous"],sampling="pre-current-command")
    suffix=f"-worker-{a.worker}" if a.workers>1 else ""
    atomic(a.output/f"environment{suffix}.json",provenance)
    proportions=(8,1,1,1,1,4)
    alloc=[k for k,m in zip(GROUPS,proportions) for _ in range(m*a.episodes//16)]
    np.random.default_rng(a.seed+9).shuffle(alloc)
    episodes=[]
    start_time=__import__("time").monotonic()
    for first in range(a.worker*n,len(alloc),a.workers*n):
        count=min(n,len(alloc)-first)
        groups=alloc[first:first+count]
        paths=[a.output/f"episode-{first+i:05d}.npz" for i in range(count)]
        if all(p.with_suffix(".json").is_file() and p.is_file() for p in paths):
            episodes.extend(read(p.with_suffix(".json")) for p in paths)
            continue
        rng=np.random.default_rng(a.seed+first)
        axes,angles=goal_bank(rng,n,"mixed")
        for i,k in enumerate(groups):
            if k in ("hold","explore"):
                angles[i]=0.
            elif k!="broad":
                lo=int(k[5:])
                angles[i]=rng.uniform(lo,{5:15,15:30,30:45}[lo])
        broad=[i for i,k in enumerate(groups) if k=="broad"]
        # Fix approximately one eighth of broad resets at exact half-turns.
        for j,i in enumerate(broad):
            if (first+j)%8==0 or np.random.default_rng(a.seed+first+i).random()<.125:
                angles[i]=180.
        origin,_=reset_scene(env,vec,axes,angles,a.seed+first)
        env.scene.write_data_to_sim()
        env.sim.forward()
        if cameras:env.sim.render()
        for cam in cameras:
            cam.update(env.step_dt,force_recompute=True)
        previous=unscale(env.cur_targets,env.hand_dof_lower_limits,env.hand_dof_upper_limits)
        valid=torch.arange(n,device=env.device)<count
        prev_q=origin.clone()
        exploratory=torch.tensor([k=="explore" for k in groups]+[False]*(n-count),device=env.device)
        ids=torch.arange(n,device=env.device)
        rows=[{} for _ in paths]
        images=None
        hold=None
        for tick in range(min(TICKS,a.ticks)):
            if not bool(valid.any()):
                break
            touch=sensor.sample()["F6"]
            if tick==0:touch.zero_()
            q=env.object_rot.clone()
            px=env.hand.data.body_link_pos_w[:,palm]-env.scene.env_origins
            pq=env.hand.data.body_link_quat_w[:,palm]
            rgb=renderer.sample() if renderer else torch.stack([cam.data.output["rgb"][...,:3] for cam in cameras],1)
            if rgb.shape!=(n,2,128,128,3) or rgb.dtype!=torch.uint8:
                raise ValueError(f"Unexpected camera format {rgb.shape} {rgb.dtype}")
            raw=teacher(vec.get_observations()["policy"]).clamp(-1,1)
            if tick==45:
                hold=previous.clone()
            action=raw
            if tick>=45 and hold is not None:
                scripted=probe(raw,hold,tick-45,ids,fingers)
                action=torch.where(exploratory[:,None],scripted,raw)
            fields=dict(f6=touch.half(),joint_pos=env.hand_dof_pos.clone(),joint_vel=env.hand_dof_vel.clone(),
                        previous=previous,action=action,world=q,initial=origin,accum=multiply(q,quat_conj(origin)),
                        increment=multiply(q,quat_conj(prev_q)),geometric=multiply(quat_conj(pq),q),
                        position=quat_apply_inverse(pq,env.object_pos-px),angular=env.object_angvel.clone(),
                        linear=env.object_linvel.clone(),goal=multiply(env.goal_rot,quat_conj(origin)))
            cpu={k:v.cpu().numpy() for k,v in fields.items()}
            cam_array=rgb.cpu().numpy()
            keep=valid.cpu().numpy()
            _,_,done,_=vec.step(action)
            term=done.bool().cpu().numpy()
            drop=env.reset_terminated.cpu().numpy()
            for i,row in enumerate(rows):
                if keep[i]:
                    for k,v in cpu.items():
                        row.setdefault(k,[]).append(v[i].copy())
                    row.setdefault("rgb",[]).append(cam_array[i].copy())
                    row.setdefault("terminal",[]).append(bool(term[i]))
                    row.setdefault("drop",[]).append(bool(drop[i]))
            prev_q=q
            previous=action
            valid &= ~done.bool()
        for i,(path,row) in enumerate(zip(paths,rows)):
            if path.exists() and path.with_suffix(".json").exists():
                episodes.append(read(path.with_suffix(".json")))
                continue
            vals={k:np.asarray(v) for k,v in row.items()}
            imgs=vals["rgb"]
            if not (a.output/f"preview-{groups[i]}{suffix}-view0.png").exists():
                for view in range(2):
                    Image.fromarray(imgs[min(len(imgs)-1,12),view]).save(a.output/f"preview-{groups[i]}{suffix}-view{view}.png")
            vals["rgb"][1:]=imgs[1:]-imgs[:-1]
            length=len(imgs)
            vals.update(tick=np.arange(length,dtype=np.int16),rgb_tick=np.arange(length,dtype=np.int16),reset=np.arange(length)==0,valid=np.ones(length,bool))
            tmp=path.with_suffix(".pending")
            with tmp.open("wb") as f:
                np.savez_compressed(f,**vals)
            tmp.replace(path)
            meta=dict(path=str(path),sha256=sha(path),frames=length,bytes=path.stat().st_size,
                      group=groups[i],reset_seed=a.seed+first,lane=i,episode=a.seed+first+i,
                      angle=float(angles[i]),drop=bool(vals["drop"].any()),terminal=bool(vals["terminal"][-1]))
            atomic(path.with_suffix(".json"),meta)
            episodes.append(meta)
        print(len(episodes),a.episodes,flush=True)
    atomic(a.output/f"complete{suffix}.json",dict(episodes=len(episodes),transitions=sum(x["frames"] for x in episodes),
           seconds=__import__("time").monotonic()-start_time,shards=episodes))


def launch(a):
    if a.raster:
        from scripts.tactile_gawm.sim import launch as headless
        return headless(collect,a)
    sys.path[:0]=[str(REPO/".cache/contact-hierarchy/stock-deps"),str(REPO/"external/IsaacLab/source/isaaclab_rl")]
    os.environ["GIT_PYTHON_GIT_EXECUTABLE"]=str(REPO/".cache/contact-hierarchy/bin/git")
    from isaaclab.app import AppLauncher
    path=REPO/"external/IsaacLab/apps/isaaclab.python.headless.rendering.kit"
    experience=Path(tempfile.gettempdir())/"stage1-camera.kit"
    txt=path.read_text().replace('"omni.kit.telemetry" = {}\n','')
    txt=txt.replace("${app}",str(path.parent))
    experience.write_text(txt)
    app=AppLauncher(headless=True,enable_cameras=True,experience=str(experience)).app
    try:
        collect(a)
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--episodes",type=int,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--raster",action="store_true")
    p.add_argument("--envs",type=int,default=8)
    p.add_argument("--ticks",type=int,default=600)
    p.add_argument("--worker",type=int,default=0)
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    if not 0<=a.worker<a.workers:p.error("Invalid worker index")
    launch(a)
