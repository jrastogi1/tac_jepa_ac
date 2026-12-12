"""Collect and restore mechanically screened Allegro reset states."""
import argparse
from collections import deque
from pathlib import Path
from types import MethodType

import numpy as np
import torch

HOLD=15
ANGULAR=.2
LINEAR=.01
FINGERS=3


def contact_count(f6):
    return f6.reshape(-1,4,4,9,4)[...,3].bool().any(-1).any(-1).sum(-1)


def ready(env,f6,fingers=FINGERS,angular=ANGULAR,linear=LINEAR):
    return ((contact_count(f6)>=fingers) & (env.object_angvel.norm(dim=-1)<angular)
            & (env.object_linvel.norm(dim=-1)<linear)
            & ((env.object_pos-env.in_hand_pos).norm(dim=-1)<env.cfg.fall_dist)
            & torch.isfinite(env.object_rot).all(-1))


def snapshot(env, original, touch, command):
    return dict(joint=env.hand_dof_pos, velocity=env.hand_dof_vel,
                position=env.object_pos, rotation=env.object_rot, linear=env.object_linvel,
                angular=env.object_angvel, target=env.cur_targets,
                original=original, touch=touch, command=command)


def put(env,ids,state):
    env.hand.write_joint_state_to_sim(state["joint"],state["velocity"],env_ids=ids)
    env.hand.set_joint_position_target(state["target"],env_ids=ids)
    pose=torch.cat((state["position"]+env.scene.env_origins[ids],state["rotation"]),-1)
    env.object.write_root_pose_to_sim(pose,env_ids=ids)
    env.object.write_root_velocity_to_sim(torch.cat((state["linear"],state["angular"]),-1),env_ids=ids)
    env.cur_targets[ids]=state["target"]
    env.prev_targets[ids]=state["target"]
    env.actions[ids]=state["command"]
    if hasattr(env,"hand_dof_targets"):
        env.hand_dof_targets[ids]=state["target"]
    env._compute_intermediate_values()


def install_fixed(env):
    # Keep the stock randomized object reset while fixing the hand position.
    original=env._reset_idx
    def reset(self, ids):
        ids=self.hand._ALL_INDICES if ids is None else ids
        original(ids)
        q=self.hand.data.default_joint_pos[ids]
        self.hand.write_joint_state_to_sim(q,torch.zeros_like(q),env_ids=ids)
        self.hand.set_joint_position_target(q,env_ids=ids)
        self.cur_targets[ids]=q
        self.prev_targets[ids]=q
        self._compute_intermediate_values()
    env._reset_idx=MethodType(reset,env)


def install_bank(env,path,seed,reference="contact",perturb=False):
    from scripts.tactile_tracking_followup.shared import multiply
    with np.load(path) as src:
        keys=("joint","velocity","position","rotation","linear","angular","target","original","touch","command")
        bank={k:torch.as_tensor(src[k],device=env.device) for k in keys}
        if "strict" in src:
            bank["strict"]=torch.as_tensor(src["strict"],device=env.device)
    count=len(bank["joint"])
    n=env.num_envs
    rng=torch.Generator(device=env.device).manual_seed(seed+78321)
    row_order=torch.randperm(count,generator=rng,device=env.device)
    visits=torch.zeros(n,device=env.device,dtype=torch.long)
    env.restored_command=torch.zeros(n,16,device=env.device)
    env.restored_original=torch.zeros(n,4,device=env.device)
    env.restored_index=torch.zeros(n,device=env.device,dtype=torch.long)
    original=env._reset_idx
    def reset(self, ids):
        ids=self.hand._ALL_INDICES if ids is None else ids
        original(ids)
        row=row_order[(ids+visits[ids]*n)%count]
        visits[ids]+=1
        state={k:val[row] for k,val in bank.items() if k not in ("original","touch","strict")}
        if perturb:
            def noise(x,scale):
                return scale*torch.randn(x.shape,generator=rng,device=x.device).clamp(-2,2)
            state["joint"]=(state["joint"]+noise(state["joint"],.005)).clamp(
                self.hand_dof_lower_limits[ids],self.hand_dof_upper_limits[ids])
            state["position"]+=noise(state["position"],.0003)
            xyz=noise(state["position"],.005)
            state["rotation"]=multiply(torch.nn.functional.normalize(torch.cat((torch.ones_like(xyz[:,:1]),xyz),-1),dim=-1),state["rotation"])
        put(self,ids,state)
        self.restored_original[ids]=bank["original"][row]
        self.restored_index[ids]=row
        self.restored_command[ids]=state["command"]
        self.calibrated[ids]=bank["original"][row] if reference=="reset" else state["rotation"]
        self.start_pos[ids]=state["position"]
        if self.evaluation is not None and self.evaluation[0] is not None:
            axis,rad=self.evaluation
            half=rad[ids,None]*.5
            request=torch.cat((half.cos(),half.sin()*axis[ids]),-1)
            self.goal_rot[ids]=multiply(request,self.calibrated[ids])
    env._reset_idx=MethodType(reset,env)
    return bank


@torch.inference_mode()
def collect(a):
    from r87 import atomic, sim, Contact
    from common_motion import FrozenTeacher
    n=a.envs
    env,vec=sim(n,a.seed,True,600)
    env.excursion_limit=.1
    teacher=FrozenTeacher(a.teacher,require_original=False).to(env.device).eval()
    sensor=Contact(env,{"F6"})
    axis=torch.zeros(n,3,device=env.device); axis[:,0]=1
    env.evaluation=(axis,torch.zeros(n,device=env.device))
    accepted=[]
    backup=[]
    nrows=candidates=reserve=0
    for cycle in range(a.batches):
        vec.seed(a.seed+cycle)
        vec.reset()
        orig=env.object_rot.clone()
        streak=torch.zeros(n,device=env.device,dtype=torch.long)
        available=torch.ones(n,device=env.device,dtype=torch.bool)
        prev=torch.zeros(n,16,device=env.device)
        history=deque(maxlen=HOLD)
        relaxed_streak=streak.clone()
        latch=streak.clone()
        held=torch.zeros_like(prev)
        eligible_here=streak.bool()
        for t in range(480):
            touch=sensor.sample()["F6"]
            history.append((touch.clone(),prev.clone()))
            def rows_for(select,strict):
                data=snapshot(env,orig,touch,prev)
                ids=select.nonzero().flatten()
                rows={k:v[ids].cpu().numpy() for k,v in data.items()}
                rows["prefix_touch"]=torch.stack([v[0][ids] for v in history],1).cpu().numpy()
                rows["prefix_command"]=torch.stack([v[1][ids] for v in history],1).cpu().numpy()
                rows["id"]=np.column_stack((np.full(len(ids),cycle),ids.cpu().numpy(),np.full(len(ids),t)))
                rows["strict"]=np.full(len(ids),strict)
                return rows
            ok=ready(env,touch)
            relaxed=ready(env,touch,2,.3,.012)
            streak=torch.where(ok,streak+1,0)
            relaxed_streak=torch.where(relaxed,relaxed_streak+1,0)
            select=available & (streak>=HOLD)
            if bool(select.any()):
                rows=rows_for(select,True)
                accepted.append(rows)
                nrows+=len(rows["id"])
                available[select]=False
            soft=available & ~eligible_here & (relaxed_streak>=HOLD)
            if reserve<a.count*2 and bool(soft.any()):
                rows=rows_for(soft,False)
                backup.append(rows)
                reserve+=len(rows["id"])
                eligible_here|=soft
            action=teacher(vec.get_observations()["policy"]).clamp(-1,1)
            if t>=24:
                # Taking the last applied actuator target off the policy's
                # corrective loop lets a viable contact configuration settle.
                start=(latch==0)&available&(contact_count(touch)>=2)&(env.object_angvel.norm(dim=-1)<.6)
                held[start]=prev[start]
                latch=torch.where(start,torch.full_like(latch,45),latch)
                action=torch.where((latch>0)[:,None],held,action)
                latch=(latch-1).clamp_min(0)
                latch=torch.where(contact_count(touch)>=2,latch,0)
                # Periodically let the qualified teacher restore the grasp.
                if t%120==0:
                    latch.zero_()
            _,_,done,_=vec.step(action)
            prev=action
            available &= ~done.bool()
            if nrows>=a.count or not bool(available.any()):
                break
        candidates+=n
        print(f"Grasp candidates {candidates}, strict {nrows}, reserve {reserve}",flush=True)
        if nrows>=a.count or (cycle>=15 and reserve+nrows>=a.count*2):
            break
    if nrows<a.count:
        # Include relaxed candidates only after the strict screening, with one
        # state per distinct physical reset and the threshold on every entry.
        seen={tuple(row[:2]) for block in accepted for row in block["id"]}
        for block in backup:
            take=np.array([tuple(row[:2]) not in seen for row in block["id"]],dtype=bool)
            seen.update(tuple(row[:2]) for row in block["id"][take])
            if take.any():
                accepted.append({key:value[take] for key,value in block.items()})
    found=sum(len(block["id"]) for block in accepted)
    if found<a.count:
        raise RuntimeError(f"Only {found} physically screened states among {candidates} initializations")
    a.output.mkdir(parents=True,exist_ok=True)
    path=a.output/"bank.npz"
    data={k:np.concatenate([row[k] for row in accepted])[:a.count] for k in accepted[0]}
    data["lower_limits"]=env.hand_dof_lower_limits[0].cpu().numpy()
    data["upper_limits"]=env.hand_dof_upper_limits[0].cpu().numpy()
    with path.with_suffix(".pending").open("wb") as f:
        np.savez_compressed(f,**data)
    path.with_suffix(".pending").replace(path)
    atomic(a.output/"complete.json",dict(frames=a.count,checkpoint=str(path),candidates=candidates,
           accepted=found,strict_selected=min(nrows,a.count),relaxed_selected=max(0,a.count-nrows),
           relaxed_criteria=dict(min_contact_fingers=2,max_angular_speed_rad_s=.3,max_linear_speed_m_s=.012),
           min_contact_fingers=FINGERS,max_angular_speed_rad_s=ANGULAR,
           max_linear_speed_m_s=LINEAR,hold_ticks=HOLD,geometry="stock",teacher=str(a.teacher),
           friction="stock simulator asset and configured reset distribution"))


if __name__=="__main__":
    from r87 import launch
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--teacher",type=Path,default=Path("runs/four-workstreams-v2/B/training/B2-native/checkpoints/update-20250.pt"))
    p.add_argument("--envs",type=int,default=512)
    p.add_argument("--count",type=int,default=512)
    p.add_argument("--batches",type=int,default=48)
    p.add_argument("--seed",type=int,default=953818)
    launch(collect,p.parse_args())
