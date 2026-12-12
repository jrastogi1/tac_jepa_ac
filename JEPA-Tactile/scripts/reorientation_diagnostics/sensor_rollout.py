"""Small closed-loop sensor readout diagnostic using the existing motor weights."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from scripts.active_tactile_stage1.model import matrix
from scripts.active_tactile_stage1.stage1_paths import TEACHER
from scripts.progressive_masking_lewm.offline import DATA, atomic, read
from scripts.progressive_masking_lewm.online import Simulation, summarize
from scripts.tactile_gawm.sim import FrozenTeacher, goal_bank, launch, multiply, quat_conj, requests, reset_scene
from .geometry import DEFAULT_RIG, EXTRA_EYES, FOCUS, FOUR_VIEW_RIG, center_guess, fit_hue_map, hue, solve
from .probe import PoseProbe


class SensorReadout:
    def __init__(self, device, checkpoint, normals, batch, continuity=False,confidence_cutoff=None,encoder_state=None,encoder_stats=None,executor=None):
        self.encoder=PoseProbe(read(DATA/"stats.json") if encoder_stats is None else encoder_stats,False).to(device).eval()
        if encoder_state is None:
            encoder_state=torch.load(checkpoint,map_location=device,weights_only=True)["model"]
        self.encoder.load_state_dict(encoder_state)
        self.normals=normals
        self.batch=batch
        self.previous=[None]*batch
        self.velocity=None
        self.angular=None
        self.owns_pool=executor is None
        self.pool=ThreadPoolExecutor(max_workers=batch) if self.owns_pool else executor
        self.device=device
        self.continuity=continuity
        self.quaternion=None
        self.confidence_cutoff=confidence_cutoff

    def close(self):
        if self.owns_pool:
            self.pool.shutdown()

    def measure(self,rgb,touch,kin,active,extra_rgb=None,position_reader=None):
        device_type=torch.device(self.device).type
        with torch.autocast(device_type,dtype=torch.bfloat16,enabled=device_type=="cuda"):
            feature=self.encoder.features(rgb,touch,kin)
            p=self.encoder.pose(feature).float()
        self.last_feature=feature
        guess=matrix(p).cpu().numpy()
        position_prior=position_reader(feature).cpu().numpy() if position_reader is not None else None
        images=rgb.cpu().numpy()
        rig=DEFAULT_RIG
        if extra_rgb is not None:
            images=np.concatenate((images,extra_rgb.cpu().numpy()),axis=1)
            rig=FOUR_VIEW_RIG
        old=self.previous.copy()
        jobs={i:self.pool.submit(solve,images[i],self.normals,old[i],guess[i],True,self.continuity,rig)
              for i in np.flatnonzero(active)}
        confidence=[]
        for i in range(self.batch):
            estimate,diagnostics=jobs[i].result() if i in jobs else (old[i],None)
            residual=diagnostics["residual"] if diagnostics else None
            if i in jobs and self.confidence_cutoff is not None and (residual is None or residual>self.confidence_cutoff):
                measured=(position_prior[i] if position_prior is not None
                          else center_guess(hue(images[i]),rig))
                if old[i] is not None:
                    innovation=Rotation.from_matrix(guess[i]@old[i][0].T).as_rotvec()
                    scale=min(.60,.25/max(np.linalg.norm(innovation),1e-6))
                    orientation=Rotation.from_rotvec(scale*innovation).as_matrix()@old[i][0]
                    bound=.012 if position_prior is not None else .004
                    weight=.70 if position_prior is not None else .35
                    offset=(measured-old[i][1]).clip(-bound,bound)
                    measured=old[i][1]+weight*offset
                else:
                    orientation=guess[i]
                estimate=(orientation,measured)
            self.previous[i]=estimate if estimate is not None else (guess[i],np.array([0.,-.16,.53]))
            confidence.append(residual)
        rn,pn=map(np.stack,zip(*self.previous))
        ro,po=map(np.stack,zip(*(o if o is not None else self.previous[i] for i,o in enumerate(old))))
        angular=Rotation.from_matrix(rn@ro.transpose(0,2,1)).as_rotvec()*30
        velocity=(pn-po)*30
        if self.velocity is None:
            self.velocity=velocity
            self.angular=angular
        else:
            self.velocity=.75*self.velocity+.25*velocity
            self.angular=.75*self.angular+.25*angular
        q=Rotation.from_matrix(rn).as_quat(scalar_first=True)
        if self.continuity and self.quaternion is not None:
            q*=np.where((q*self.quaternion).sum(1,keepdims=True)<0,-1,1)
        self.quaternion=q.copy()
        def tensor(x):
            return torch.as_tensor(x,device=self.device,dtype=torch.float32)
        return tensor(q),tensor(pn),tensor(self.velocity),tensor(self.angular),confidence


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    if (out/"complete.json").exists():
        return
    seed=9926321
    count=4
    rows=[]
    rng=np.random.default_rng(477812)
    train=list(rng.choice(read(DATA/"train-split.json"),36,replace=False))
    normals,_=fit_hue_map(train)
    motor=FrozenTeacher(TEACHER,require_original=False).cuda().eval()
    sim=Simulation(count,seed)
    env,vec=sim.env,sim.vec
    extra_renderer=None
    if args.extra_views:
        from scripts.active_tactile_stage1.raster import Render
        extra_renderer=Render(env,EXTRA_EYES,tuple(map(float,FOCUS)))
    position_reader=None
    if args.position_checkpoint:
        from isaaclab.utils.math import quat_apply
        from .position import PositionHead
        model=PositionHead(read(DATA/"stats.json")).to(env.device).eval()
        model.load_state_dict(torch.load(args.position_checkpoint,map_location=env.device,weights_only=True)["model"])

        def position_reader(embedding):
            body_position=env.hand.data.body_link_pos_w[:,sim.palm]-env.scene.env_origins
            body_rotation=env.hand.data.body_link_quat_w[:,sim.palm]
            return quat_apply(body_rotation,model(embedding.float()))+body_position
    for group in range(args.groups):
        path=out/f"batch-{group}.json"
        if path.exists():
            rows.extend(read(path)["episodes"])
            continue
        reset_seed=seed+group
        axes,angles=goal_bank(np.random.default_rng(reset_seed),count,"mixed")
        angles[-2:]=180
        reset_scene(env,vec,axes,angles,reset_seed)
        env.scene.write_data_to_sim()
        env.sim.forward()
        goal_relative=requests(axes,angles,env.device)
        together=SensorReadout(env.device,args.prior,normals,count,args.continuity,args.confidence_cutoff)
        active=torch.ones(count,dtype=torch.bool,device=env.device)
        command=sim.unscale(env.cur_targets,env.hand_dof_lower_limits,env.hand_dof_upper_limits)
        dwell=torch.zeros(count,device=env.device)
        verified=torch.zeros(count,device=env.device,dtype=torch.bool)
        records=[]
        captures=[]
        frames=[]
        def capture(error,award,saturation,tracking):
            excursion=(env.object_pos-env.start_pos).norm(dim=-1)>=.1
            frames.append(torch.stack((error,award,env.reset_terminated,excursion,active),-1))
        env.capture=capture
        started=time.monotonic()
        for tick in range(600):
            native=vec.get_observations()["policy"]
            tactile=sim.sensor.sample()["F6"]
            if tick==0:
                tactile=torch.zeros_like(tactile)
            kin=torch.cat((env.hand_dof_pos,env.hand_dof_vel,command),-1)
            rgb=sim.renderer.sample()
            q,p,v,w,confidence=together.measure(rgb,tactile,kin,active.cpu().numpy(),
                 extra_renderer.sample() if extra_renderer is not None else None,position_reader)
            if tick==0:
                goal=multiply(goal_relative,q)
            error_q=multiply(q,quat_conj(goal))
            est_error=2*torch.acos(error_q[:,0].abs().clamp(0,1))
            dwell=torch.where(est_error<np.deg2rad(5),dwell+1,0.)
            verified |= dwell>=30
            # Build the motor input from an allowlist. Fingertip kinematics
            # come from the measured hand. Estimated cube fields are supplied
            # by the sensor readout and estimated goal dwell.
            permitted=torch.zeros_like(native)
            for lo,hi in ((0,32),(45,48),(56,140),(140,142),(144,146)):
                permitted[:,lo:hi]=native[:,lo:hi]
            permitted[:,32:35]=p
            permitted[:,35:39]=q
            permitted[:,39:42]=v.clamp(-2,2)
            permitted[:,42:45]=.2*w.clamp(-12,12)
            permitted[:,48:52]=goal
            permitted[:,52:56]=error_q
            permitted[:,142]=(dwell/30).clamp_max(1)
            permitted[:,143]=verified
            command=motor(permitted).clamp(-1,1)
            actual=env.object_rot.detach()
            diag=(2*torch.acos((actual*q).sum(-1).abs().clamp(0,1))).rad2deg().cpu().tolist()
            position_error=(env.object_pos-p).norm(dim=-1).cpu().tolist()
            angular_error=(env.object_angvel-w).norm(dim=-1).cpu().tolist()
            records.append(dict(tick=tick,absolute_error=diag,position_error_m=position_error,
                                angular_error_rad_s=angular_error,confidence=confidence,active=active.cpu().tolist()))
            if args.capture_stride and tick % args.capture_stride == 0:
                captures.append(dict(tick=np.asarray(tick),rgb=rgb.cpu().numpy(),touch=tactile.half().cpu().numpy(),
                                     kin=kin.cpu().numpy(),world=actual.cpu().numpy(),
                                     position=env.object_pos.cpu().numpy(),active=active.cpu().numpy(),
                                     estimated_quaternion=q.cpu().numpy()))
            _,_,done,_=vec.step(command)
            active &= ~done.bool()
            if tick%100==0:
                print(f"batch {group} tick {tick} elapsed {time.monotonic()-started:.1f}s",flush=True)
            if not active.any():
                break
        together.close()
        env.capture=None
        data=torch.stack(frames).cpu().numpy()
        completed=[]
        for i in range(count):
            trace=data[:,i][data[:,i,4].astype(bool)]
            error=np.rad2deg(trace[:,0])
            hit=(error<=5)&~trace[:,2].astype(bool)
            strict=len(hit)>=3 and bool(np.convolve(hit,np.ones(3),"valid").max()>=3)
            pose=[r["absolute_error"][i] for r in records if r["active"][i]]
            completed.append(dict(seed=reset_seed,lane=i,kind="mixed" if i<2 else "half-turn",
                terminal=bool(len(hit)==600 and hit[-1]),strict=strict,drop=bool(trace[-1,2]),
                excursion=bool(trace[:,3].any()),verified=bool(trace[:,1].any()),final_error=float(error[-1]),
                pose_median=float(np.median(pose)),pose_p90=float(np.quantile(pose,.9))))
        if captures:
            target=out/f"observations-{group}.npz"
            temporary=target.with_suffix(".pending")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream,**{key:np.stack([item[key] for item in captures]) for key in captures[0]})
            temporary.replace(target)
        atomic(path,dict(episodes=completed,trace=records,seconds=time.monotonic()-started))
        rows.extend(completed)
    atomic(out/"complete.json",dict(episodes=rows,metrics=summarize(rows),
           mode="sensor readout through existing frozen motor, diagnostic only"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--prior",type=Path,required=True)
    p.add_argument("--groups",type=int,default=2)
    p.add_argument("--continuity",action="store_true")
    p.add_argument("--capture-stride",type=int,default=4)
    p.add_argument("--confidence-cutoff",type=float)
    p.add_argument("--extra-views",action="store_true")
    p.add_argument("--position-checkpoint",type=Path)
    launch(run,p.parse_args())
