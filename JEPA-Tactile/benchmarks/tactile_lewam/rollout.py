"""LeWAM native planning on the original tactile Push-T simulator."""

from collections import deque
import math
import time

import imageio.v2 as imageio
import numpy as np
import torch

from lewam.eval.planners import LeWAMPlanner
from benchmarks.tactile_pusht.env import TactilePushT, restore, sensing
from benchmarks.tactile_pusht.evaluate import SensoryHistory
from benchmarks.tactile_pusht.generalization_rollout import block_geometry, errors, placed


def native_camera(env):
    """Match the archived camera overlay while retaining the actual task pose."""
    actual=env.goal_pose
    camera_pose=np.r_[env.variation_space["goal"]["position"].value,
                      env.variation_space["goal"]["angle"].value]
    try:
        env.goal_pose=camera_pose
        return env.render()
    finally:
        env.goal_pose=actual


def planner_for(model,mode,seed,offset,execute,smoke):
    return LeWAMPlanner(model.native,model.cfg,5,2,h0=offset/5,flow_seed=seed,
                        plan_mode=mode,num_proposals=2 if smoke else 32,
                        grad_steps=1 if smoke else 5,grad_all_k=True,grad_tr=.01,
                        exec_actions_per_plan=execute)


@torch.no_grad()
def choose(model,mode,history,pad,goal,steps,planner,generator):
    h_norm=(steps/model.cfg["H_max"]).clamp(max=1)
    if mode=="direct":
        return model.native.predict_actions(history,pad,z_goal=goal,h_norm=h_norm,generator=generator)
    if mode=="best_of_k":
        return planner._best_of_k(history,pad,goal,h_norm,steps)
    return planner._gradient_plan(history,pad,goal,steps)


@torch.no_grad()
def episode(model,ds,row,mode,kind,seed,execute=5,smoke=False,ablation=None,video=None,budget=None):
    device=next(model.parameters()).device
    blind=kind=="blind" or ablation=="vision"
    env=TactilePushT(reset_camera=not blind)
    trace,contacts,latencies,images=[],[],[],[]
    history=SensoryHistory(8,32,{"mean":model.cfg["action_mean"],"scale":model.cfg["action_std"]},device)
    goal_state=np.asarray(row["goal_state"])
    budget=budget if budget is not None else (10 if smoke else 50)
    start_clock=time.perf_counter()
    encoding_seconds=0.
    try:
        contact=row.get("contact_start")
        if "expert_window" in row:
            from benchmarks.tactile_pusht.expert_window import restore_window
            initial=restore_window(env,ds,row)
        elif not contact:
            initial=restore(env,row["state"],goal_state,42,initial_velocity=False)
        goal=model.visual(torch.as_tensor(ds["pixels"][row["goal_row"]][None],device=device))
        offset=row["goal_row"]-row["initial_row"]
        planner=None if mode=="direct" else planner_for(model,mode,seed,offset,execute,smoke)
        generator=torch.Generator(device=device).manual_seed(seed)
        z={}
        commands=deque()
        if contact:
            from benchmarks.tactile_pusht.heldout_contact import initial_history
            for i,(obs,action) in enumerate(initial_history(env,row,goal_state,42)):
                history.append(obs["tactile"],obs["proprio"],action)
                if i==len(contact["actions"])-5:
                    z[-5]=model.fuse(history.model_inputs())[0]
            initial=env._get_obs()
        else:
            obs=sensing(env)
            history.append(obs["tactile"],obs["proprio"],None)
        geometry=block_geometry(env)
        goal_shape=placed(geometry,goal_state[2:4],goal_state[4])
        for t in range(budget):
            if t%5==0:
                encode_start=time.perf_counter()
                if not blind:
                    rgb=ds["pixels"][row["initial_row"]] if t==0 else native_camera(env)
                    visual=model.visual(torch.as_tensor(rgb[None],device=device))
                else:
                    visual=None
                z[t]=(visual if kind=="visual" else model.fuse(history.model_inputs(),visual,ablation=ablation)[0])
                if device.type=="cuda":
                    torch.cuda.synchronize()
                encoding_seconds+=time.perf_counter()-encode_start
            if not commands:
                before=time.perf_counter()
                context=torch.stack((z.get(t-5,z[t]),z[t]),dim=1)
                pad=torch.as_tensor([[t<5 and not contact,False]],device=device)
                steps=torch.as_tensor([max(1.,(offset-t)/5)],device=device,dtype=torch.float32)
                plan=choose(model,mode,context,pad,goal,steps,planner,generator)[0,:execute]
                commands.extend((plan*model.action_std+model.action_mean).cpu().numpy())
                latencies.append(time.perf_counter()-before)
            action=commands.popleft()
            obs,_,success,_,_=env.step(action)
            state=env._get_obs()
            history.append(obs["tactile"],obs["proprio"],action)
            contact=bool(obs["tactile"][:,2].any())
            contacts.append(contact)
            e=errors(state,goal_state)
            trace.append({"state":state.tolist(),"action":action.tolist(),"errors":e,"contact":contact,
                          "success":bool(success),"object":bool(e[1]<20 and e[2]<math.pi/9)})
            if video:
                images.append(env.render())
        if video:
            imageio.mimwrite(video,images,fps=10,macro_block_size=1)
        objects=[i for i,x in enumerate(trace) if x["object"]]
        official=[i for i,x in enumerate(trace) if x["success"]]
        losses=[i for i in range(1,len(contacts)) if contacts[i-1] and not contacts[i]]
        recovery=sum(any(contacts[i:j]) for i,j in zip(losses,[*losses[1:],len(contacts)]))
        first=errors(initial,goal_state)
        end=trace[-1]
        failure="success"
        if not official:
            if (first[1]<20 and first[2]<math.pi/9 or objects) and not end["object"]:
                failure="lost-object-success"
            elif end["errors"][1]>first[1]+1:
                failure="block-farther-away"
            elif any(x["errors"][1]<20 for x in trace) and not objects:
                failure="position-without-orientation"
            elif not any(contacts):
                failure="no-contact"
            else:
                failure="incomplete-manipulation"
        final=np.asarray(end["state"])
        return {"episode":row["episode"],"start_step":row["step"],"initial_row":row["initial_row"],
                "goal_row":row["goal_row"],"success":bool(official),"object_only_success":bool(objects),
                "initially_unsolved":bool(first[1]>=20 or first[2]>=math.pi/9),
                "first_success_action":official[0]+1 if official else None,
                "first_object_success_action":objects[0]+1 if objects else None,
                "final_pusher_position_error":end["errors"][0],"final_block_position_error":end["errors"][1],
                "final_block_orientation_error_rad":end["errors"][2],"final_combined_error":end["errors"][3],
                "final_overlap":placed(geometry,final[2:4],final[4]).intersection(goal_shape).area/goal_shape.area,
                "min_combined_error":min(x["errors"][3] for x in trace),"contact_fraction":float(np.mean(contacts)),
                "time_to_first_contact":next((i+1 for i,x in enumerate(contacts) if x),None),
                "contact_losses":len(losses),"contacts_recovered":recovery,
                "block_goal_progress":first[1]-end["errors"][1],"failure_mode":failure,
                "flags":{"no_contact":not any(contacts),"farther":end["errors"][1]>first[1]+1,
                         "object_success_lost":bool(objects and not end["object"]),
                         "official_success_lost":bool(official and not end["success"])},
                "inference_seconds":sum(latencies)+encoding_seconds,"native_plan_seconds":sum(latencies),
                "observation_encoding_seconds":encoding_seconds,"inference_latency_seconds":latencies,
                "wall_seconds":time.perf_counter()-start_clock,"trace":trace,"seed":seed}
    finally:
        env.close()
