"""Fresh fixed relative-goal Allegro rollouts for the strict touch controller."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/tactile_motion_tracking"))
from common_motion import R87, angle, atomic, launch, multiply, sim
from dagger import actor_input
from models import load_student
from sensor import Contact

RUN = Path("runs/relative-touch-so3")
TICKS = 600


def bank(n, seed):
    rng = np.random.default_rng(seed)
    def axis(z):
        phi = rng.uniform(-np.pi, np.pi, len(z))
        r = np.sqrt(1 - z**2)
        return np.column_stack((r * np.cos(phi), r * np.sin(phi), z))
    # Pair ID and polar-cap goals by angle including its within-bin jitter.
    angles = 5 + 170 * (rng.permutation(n) + rng.random(n)) / n
    haar = rng.normal(size=(n, 4))
    haar /= np.linalg.norm(haar, axis=1, keepdims=True)
    haar *= np.where(haar[:, :1] < 0, -1, 1)
    axes = np.concatenate((axis(rng.uniform(-.8, .8, n)),
                           axis(rng.choice([-1, 1], n) * rng.uniform(.8, 1, n)),
                           axis(rng.uniform(-1, 1, n)),
                           haar[:, 1:] / np.linalg.norm(haar[:, 1:], axis=1, keepdims=True)))
    deg = np.concatenate((angles, angles, np.full(n, 180.), np.rad2deg(2 * np.arccos(haar[:, 0]))))
    panels = np.repeat(["id", "unseen-axis", "half-turn", "haar"], n)
    return axes, deg, panels


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def run(a):
    if a.matrix:
        for k, value in json.loads(a.matrix.read_text())[int(os.environ["SLURM_ARRAY_TASK_ID"])].items():
            setattr(a, k, value)
    torch.set_num_threads(2)
    oracle_arms = {"oracle", "oracle-frozen", "oracle-gauge"}
    is_oracle = a.arm in oracle_arms
    checkpoint = Path(a.checkpoint) if a.checkpoint else (
        R87 if is_oracle else RUN / "fit" / f"seed-{a.train_seed}" / f"{a.arm}.pt")
    tag = a.tag or (a.arm if is_oracle else f"seed-{a.train_seed}/{a.arm}" + ("-zero" if a.zero_touch else ""))
    out = RUN / "evaluation" / a.geometry / tag
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(checkpoint=str(checkpoint), checkpoint_sha256=digest(np.fromfile(checkpoint, dtype=np.uint8)),
                    seed=a.seed, ticks=TICKS, n_per_panel=a.n, geometry=a.geometry, zero_touch=a.zero_touch)
    mode = getattr(a, "init_mode", None)
    shift=getattr(a,"sensor_shift","clean")
    if shift!="clean":
        manifest["sensor_shift"]=shift
    noise_kind=getattr(a,"orientation_noise","clean")
    residual_file=getattr(a,"residual",None)
    if noise_kind!="clean":
        manifest.update(orientation_noise=noise_kind,noise_level=a.noise_level)
    if residual_file:
        manifest["residual_sha256"]=digest(np.fromfile(residual_file,dtype=np.uint8))
    init=getattr(a,"grasp_mode","stock")
    grasp_path=getattr(a,"grasp_bank",None)
    ref=getattr(a,"task_reference","reset")
    substitution=getattr(a,"substitution",None)
    goal_control=getattr(a,"goal_control","actual")
    if goal_control!="actual":
        manifest["goal_control"]=goal_control
    if init!="stock" or ref!="reset":
        manifest.update(grasp_mode=init,task_reference=ref)
    if grasp_path:
        manifest["grasp_sha256"]=digest(np.fromfile(grasp_path,dtype=np.uint8))
    if substitution:
        manifest.update(substitution=substitution,estimator=str(a.estimator))
    if getattr(a, "fixed_goal", None):
        manifest["fixed_goal"] = list(a.fixed_goal)
    if mode:
        manifest["initialization"] = mode
    track=getattr(a,"record_estimation",False)
    if track:
        manifest["estimation_corpus"]=True
    path = out / "complete.json"
    if path.exists():
        if json.loads(path.read_text())["manifest"] != manifest:
            raise ValueError(f"Different configuration already exists at {out}")
        return
    axes, degrees, panels = bank(a.n, a.seed)
    fixed = getattr(a, "fixed_goal", None)
    if fixed:
        ax, deg = fixed
        axes = np.zeros((a.n, 3))
        axes[:, "xyz".index(ax)] = 1.
        degrees = np.full(a.n, float(deg))
        panels = np.repeat(f"{ax}:{deg}", a.n)
    n = len(axes)
    env, vec = sim(n, a.seed, True, TICKS, geometry=a.geometry)
    env.excursion_limit = .1
    axis = torch.as_tensor(axes, device=env.device, dtype=torch.float)
    rad = torch.as_tensor(np.deg2rad(degrees), device=env.device, dtype=torch.float)
    env.evaluation = (axis, rad)
    half = rad[:, None] / 2
    request = torch.cat((half.cos(), half.sin() * axis), dim=-1)
    issued_request=request
    if goal_control=="swap":
        issued_request=request.roll(n//4 or 1,0)
        # Rotate the commanded axis explicitly while keeping the same magnitude.
        issued_request=issued_request.clone()
        issued_request[:,1:]=issued_request[:,[2,3,1]]
    elif goal_control=="hold":
        issued_request=torch.zeros_like(request)
        issued_request[:,0]=1
    sensor = Contact(env, {"F6"})
    bank_data=None
    if init=="fixed":
        from scripts.tactile_goal_control.remaining.grasp import install_fixed
        install_fixed(env)
    elif init in ("stable","perturbed","prefix"):
        from scripts.tactile_goal_control.remaining.grasp import install_bank
        bank_data=install_bank(env,grasp_path,a.seed,ref,init=="perturbed")
    elif init!="stock":
        raise ValueError(init)
    if is_oracle:
        actor, _ = load_student(checkpoint, env.device)
        hidden = actor.initial(n, env.device)
    else:
        from scripts.relative_touch.policy import load_policy
        actor = load_policy(checkpoint, env.device)
        hidden = None
    # Loading different networks consumes different amounts of RNG.
    # Reseed only after construction and before physical episode initialization.
    vec.seed(a.seed + 164)
    with torch.inference_mode():
        vec.reset()
        original_pose=(env.restored_original if bank_data is not None else env.calibrated).clone()
        settled_pose=env.object_rot.clone()
        validation=torch.ones(n,device=env.device,dtype=torch.bool)
        settle_touch,settle_command=[],[]
        first_contact=torch.full((n,),-1,device=env.device,dtype=torch.long)
        rotation_at_contact=torch.zeros(n,device=env.device)
        if bank_data is not None:
            from scripts.tactile_goal_control.remaining.grasp import HOLD, ready, contact_count
            settle_alive=validation.clone()
            strict_grasp=bank_data["strict"][env.restored_index] if "strict" in bank_data else validation.clone()
            def mechanically_ready(measured):
                return torch.where(strict_grasp,ready(env,measured),ready(env,measured,2,.3,.012))
            command=env.restored_command.clone()
            # Rebuild PhysX contacts with actual held actuator targets. The controller
            # starts after this interval and sees only the permitted prefix in I4.
            lo,hi=env.hand_dof_lower_limits,env.hand_dof_upper_limits
            command=(2*(env.cur_targets-lo)/(hi-lo)-1).clamp(-1,1)
            for pre_tick in range(2*HOLD):
                measured=sensor.sample()["F6"]
                if pre_tick>=HOLD:
                    validation &= mechanically_ready(measured)
                    settle_touch.append(measured)
                    settle_command.append(command.clone())
                new=(first_contact<0)&(contact_count(measured)>=3)&settle_alive
                first_contact[new]=pre_tick
                rotation_at_contact[new]=angle(env.object_rot,original_pose)[new].rad2deg()
                _,_,done,_=vec.step(command)
                settle_alive &= ~done.bool()
            validation &= mechanically_ready(sensor.sample()["F6"]) & settle_alive
            settled_pose=env.object_rot.clone()
            env.calibrated.copy_(original_pose if ref=="reset" else settled_pose)
            env.start_pos.copy_(env.object_pos)
            env.goal_rot.copy_(multiply(request,env.calibrated))
            env.episode_length_buf.zero_()
            env.dwell.zero_()
            env.verified.zero_()
        full = vec.get_observations()["policy"]
    torch.testing.assert_close(angle(multiply(request, env.calibrated), env.goal_rot),
                               torch.zeros_like(rad), atol=2e-6, rtol=0)
    initial = torch.cat((env.hand_dof_pos, env.hand_dof_vel, env.object_pos, env.object_rot,
                         env.object_linvel, env.object_angvel, env.cur_targets, env.goal_rot), -1).cpu().numpy().copy()
    init_hash = digest(initial)
    geometry_hash = hashlib.sha256(a.geometry.encode() + initial.tobytes()).hexdigest()
    goal_hash = digest(np.column_stack((np.full(n, a.seed), axes, degrees)))
    oracle_file = RUN / "evaluation" / a.geometry / "oracle" / "complete.json"
    reference = json.loads(oracle_file.read_text()) if oracle_file.is_file() else None
    matched = reference and (reference["manifest"]["seed"], reference["manifest"]["n_per_panel"]) == (a.seed, a.n)
    if init=="stock" and a.arm != "oracle" and matched and reference["initial_sha256"] != init_hash:
        raise RuntimeError("Physical reset differs from oracle bank")
    prev = settle_command[-1] if settle_command else full.new_zeros(n, 16)
    estimator=None
    if substitution and substitution!="both-true":
        from scripts.tactile_goal_control.remaining.estimate import OnlineEstimator
        estimator=OnlineEstimator(a.estimator,full)
    if substitution and (is_oracle or actor.information!="jr"):
        raise ValueError("State substitution requires a hand-plus-rotation diagnostic controller")
    alive = torch.ones(n, dtype=torch.bool, device=env.device)
    reset = alive.clone()
    trace = []
    trajectories=[]
    record_grasp=init!="stock" or ref!="reset" or bool(a.tag and a.tag.startswith("A6-"))
    contact_first=first_contact.clone()
    contact_arc=rotation_at_contact.clone()
    proxy_tick=torch.full_like(first_contact,-1)
    initial_retention=torch.ones(n,device=env.device,dtype=torch.bool)
    informative_run=torch.zeros_like(first_contact)
    first_sensor=None
    first_command=prev.detach().cpu().numpy().copy()
    rotation_log, action_log, contact_log = [], [], []
    reference_pose = env.calibrated.clone()
    sensor_rng=torch.Generator(device=env.device).manual_seed(a.seed+6041)
    delayed=[]
    residual=noise=None
    residual_log=[]
    if residual_file or noise_kind!="clean":
        if not is_oracle:
            raise ValueError("Orientation corruption and R87 residuals are oracle diagnostic treatments")
        from scripts.tactile_goal_control.remaining.r87 import NoiseMix,residual_network,physical
        noise=NoiseMix(env.calibrated,a.seed+89120,noise_kind,getattr(a,"noise_level",0.))
        if residual_file:
            payload=torch.load(residual_file,map_location=env.device,weights_only=True)
            if Path(payload["base"]).resolve()!=checkpoint.resolve():
                raise ValueError("Residual checkpoint requires its original frozen base")
            residual=residual_network().to(env.device).eval()
            residual.load_state_dict(payload["motor"])
            bound=payload["bound"]
    def capture(error, _award, _saturation, _tracking):
        rotation_log.append(env.object_rot.detach().cpu().numpy().copy())
        trace.append(torch.stack((torch.rad2deg(error), (env.object_pos-env.start_pos).norm(dim=-1),
                                  env.reset_terminated, alive,
                                  (env.object_pos-env.in_hand_pos).norm(dim=-1) >= env.cfg.fall_dist,
                                  env.episode_length_buf >= env.max_episode_length), -1).cpu().numpy())
    env.capture = capture
    initializer = None
    if mode:
        from scripts.four_workstreams.init_control import Initializer
        initializer = Initializer(env, mode)
    with torch.inference_mode():
        if init=="prefix" and not is_oracle and actor.information in (None,"strict"):
            hold=prev.new_zeros(n,4)
            hold[:,0]=1
            prefix_prev=bank_data["command"][env.restored_index]
            for m,c in zip(settle_touch,settle_command):
                _,hidden=actor(m[None],prefix_prev[None],hold[None],prev.new_zeros(1,n,1),hidden)
                prefix_prev=c
        for t in range(TICKS):
            measured = sensor.sample()
            if record_grasp and t<30:
                from scripts.tactile_goal_control.remaining.grasp import contact_count
                fingers=contact_count(measured["F6"])
                forces=measured["F1"].reshape(n,16,3)
                strengths=forces.norm(dim=-1)
                strong=strengths.max(-1).indices
                unit=torch.nn.functional.normalize(forces,dim=-1)
                lead=unit[torch.arange(n,device=env.device),strong]
                proxy=(strengths>.0025/20)&((unit*lead[:,None]).sum(-1).abs()<.5)
                informative_run=torch.where((fingers>=2)&proxy.any(-1),informative_run+1,0)
                new=(proxy_tick<0)&alive&(informative_run>=4)
                proxy_tick[new]=t
                fresh=(contact_first<0)&alive&(fingers>=3)
                contact_first[fresh]=t
                contact_arc[fresh]=angle(env.object_rot,original_pose)[fresh].rad2deg()
            if is_oracle:
                if bank_data is None:
                    measured["F1"][reset] = 0
                x = actor_input(full, env.calibrated, measured, "F1", "O2")
                if noise is not None and noise_kind!="clean":
                    estimate=noise(full[:,35:39],env.calibrated,reset)
                    x[:,-4:]=multiply(estimate,full[:,48:52]*full.new_tensor([1,-1,-1,-1]))
                if a.arm == "oracle-frozen":
                    # Same sign convention as the true relative input at t=0.
                    x[:, -4:] = multiply(env.calibrated, full[:, 48:52] * full.new_tensor([1, -1, -1, -1]))
                elif a.arm == "oracle-gauge":
                    # Public rotation replaces the absolute goal. Keep the true current error.
                    x[:, 66:70] = full.new_tensor([1, 0, 0, 0])
                    x[:, 70:74] = request
                y, hidden = actor.sequence(x[None], hidden)
                action = y[0][0]
                if residual is not None:
                    base_action=action
                    raw_residual=residual(x)
                    action=physical(base_action,raw_residual,bound)
                    half_span=(env.hand_dof_upper_limits-env.hand_dof_lower_limits)/2
                    correction=(action-base_action.clamp(-1,1))*half_span
                    residual_log.append(torch.stack((correction.square().mean(-1),
                          (raw_residual.tanh().abs()>.95).float().mean(-1),
                          (action.abs()>=1).float().mean(-1)),-1).cpu().numpy())
            else:
                touch = measured["F6"]
                if bank_data is None:
                    touch[reset] = 0
                if shift!="clean":
                    f6=touch.reshape(n,16,9,4)
                    if shift=="gain":
                        f6[...,:3]*=1.2
                    elif shift=="dropout":
                        f6[:,4:8]=0
                    elif shift=="noise":
                        jitter=torch.randn(f6[...,:3].shape,device=f6.device,generator=sensor_rng)
                        f6[...,:3]+=jitter*.003*f6[...,3:4]
                    elif shift=="delay":
                        delayed=[old.masked_fill(reset[:,None],0) for old in delayed]
                        delayed.append(touch.clone())
                        touch=delayed.pop(0) if len(delayed)>2 else torch.zeros_like(touch)
                    else:
                        raise ValueError(shift)
                if a.zero_touch:
                    touch.zero_()
                elapsed = prev.new_full((1, n, 1), t / TICKS)
                extra = None
                if actor.information in ("jr","j","r"):
                    from scripts.relative_touch.policy import rotation_columns
                    joint,rel=full[:,:32],full[:,52:56]
                    if estimator:
                        q,d=estimator.step(touch,prev,reset)
                        if substitution in ("estimated-hand","both-estimated"):
                            joint=q
                        if substitution in ("estimated-rotation","both-estimated"):
                            rel=multiply(d,request*request.new_tensor([1,-1,-1,-1]))
                    extra = torch.cat((joint,rotation_columns(rel)),dim=-1)[None]
                result, hidden = actor(touch[None], prev[None], issued_request[None], elapsed, hidden,extra=extra)
                action = result[0]
            if record_grasp and t==0:
                f6=measured["F6"].clone()
                if bank_data is None:
                    f6[reset]=0
                first_sensor=f6.cpu().numpy()
            if initializer and t < 30:
                action = initializer.step(t, measured["F1"], env.object_rot, action, alive)
            if track:
                trajectories.append((measured["F6"].to(torch.float16).cpu().numpy(),
                                     prev.cpu().numpy(),full[:,:32].cpu().numpy(),
                                     env.object_rot.cpu().numpy(),(alive&validation).cpu().numpy()))
            action_log.append(action.detach().cpu().numpy().copy())
            contact_log.append(measured["F1"].reshape(n, 16, 3).norm(dim=-1).detach().cpu().numpy())
            nxt, _, done, _ = vec.step(action)
            reset = done.bool()
            alive &= ~reset
            if t<30:
                initial_retention &= alive
            hidden = hidden.masked_fill(reset[None, :, None], 0.)
            prev = action.clamp(-1, 1).masked_fill(reset[:, None], 0.)
            if track or is_oracle or actor.information in ("jr","j","r"):
                full = nxt["policy"]
    errors, excursions, dropped, active, physical, timeout = np.stack(trace).transpose(2, 0, 1)
    if not np.isfinite([errors, excursions]).all() or errors.shape != (TICKS,n):
        raise RuntimeError("Invalid physical trace")
    valid = active.astype(bool)
    fall = (valid & dropped.astype(bool)).any(0)
    inside = valid & ~dropped.astype(bool) & (errors <= 5)
    strict = (inside[2:] & inside[1:-1] & inside[:-2]).any(0)
    rows = []
    residual_stats=np.stack(residual_log) if residual_log else None
    for i in range(n):
        e = errors[valid[:, i], i]
        rows.append(dict(lane=i, reset_sha256=digest(initial[i]), panel=str(panels[i]),
                         axis=axes[i].tolist(), angle=float(degrees[i]), dropped=bool(fall[i]),
                         terminal=bool(inside[-1, i]), strict=bool(strict[i]), active_ticks=len(e),
                         final_active_error_deg=float(e[-1]), min_active_error_deg=float(e.min()),
                         excursion_m=float(excursions[valid[:, i], i].max())))
    for i, row in enumerate(rows):
        if bank_data is not None:
            row.update(initialization_valid=bool(validation[i]),strict_grasp_bank=bool(strict_grasp[i]),first_precontact_tick=int(first_contact[i]),
                       original_to_settled_deg=float(angle(original_pose[i:i+1],settled_pose[i:i+1]).rad2deg()[0]),
                       rotation_at_precontact_deg=float(rotation_at_contact[i]))
        if record_grasp:
            row.update(first_informative_contact_tick=int(contact_first[i]),
                       rotation_at_informative_contact_deg=float(contact_arc[i]),
                       two_direction_proxy_tick=int(proxy_tick[i]),
                       retained_initial_30=bool(initial_retention[i]))
        if residual_stats is not None:
            rms,saturated,clipped=residual_stats[valid[:,i],i].mean(0)
            row.update(residual_rms_target_rad=float(np.sqrt(rms)),residual_branch_saturation=float(saturated),
                       combined_command_clipping=float(clipped))
        row["physical_drop"] = bool((valid[:, i] & physical[:, i].astype(bool)).any())
        row["exceeded_excursion"] = bool((valid[:, i] & (excursions[:, i] >= .1)).any())
        row["timeout"] = bool((valid[:, i] & timeout[:, i].astype(bool)).any())
        row["tolerances"] = {}
        for threshold in (5, 7.5, 10, 15, 20, 30, 45):
            close = np.flatnonzero(valid[:, i] & ~dropped[:, i].astype(bool) & (errors[:, i] <= threshold))
            runs = np.split(close, np.flatnonzero(np.diff(close) != 1) + 1)
            first = next((int(run[2]) + 1 for run in runs if len(run) >= 3), None)
            row["tolerances"][str(threshold)] = dict(terminal=bool(len(close) and close[-1] == TICKS-1),
                                                       first_strict_reach=first,
                                                       longest_dwell=max(map(len, runs)))
    if initializer:
        for row, event in zip(rows, initializer.events(), strict=True):
            row.update(event)
    counts = {}
    for panel in np.unique(panels):
        subset = [r for r in rows if r["panel"] == panel]
        counts[str(panel)] = dict(n=len(subset), **{k:sum(r[k] for r in subset) for k in ("terminal","strict","dropped")})
    grasp_trace={} if first_sensor is None else dict(initial_touch=first_sensor,previous_command=first_command,
                                                       requested_quaternion=request.cpu().numpy())
    np.savez_compressed(out / "trace.npz", **grasp_trace, errors_deg=errors, excursion_m=excursions,
                        dropped=dropped.astype(bool), active=valid, initial=initial, axes=axes, degrees=degrees,
                        quaternion=np.stack(rotation_log), reset_quaternion=reference_pose.cpu().numpy(),
                        action=np.stack(action_log), contact_norms=np.stack(contact_log),
                        original_quaternion=original_pose.cpu().numpy(),settled_quaternion=settled_pose.cpu().numpy())
    if track:
        arrays=dict(zip(("touch","command","hand","rotation","active"),map(np.stack,zip(*trajectories))))
        fingers=("index","middle","ring","thumb")
        names=env.hand.joint_names
        group=np.array([next((i for i,f in enumerate(fingers) if name.startswith(f+"_")),-1) for name in names])
        if not np.array_equal(np.bincount(group.clip(0)),np.full(4,4)) or (group<0).any():
            # Use the same validated joint-to-finger map as prior contact diagnostics.
            from scripts.four_workstreams.init_control import Initializer
            group=Initializer(env,"original").finger_joints.long().argmax(0).cpu().numpy()
        np.savez_compressed(out/"estimation.npz",**arrays,lower=env.hand_dof_lower_limits[0].cpu().numpy(),
                            upper=env.hand_dof_upper_limits[0].cpu().numpy(),velocity_scale=env.cfg.vel_obs_scale,
                            finger_group=group)
    atomic(path, dict(manifest=manifest, initial_sha256=init_hash, episodes=rows, counts=counts, geometry_state_sha256=geometry_hash, seed_goal_sha256=goal_hash))
    print(counts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", default="oracle")
    p.add_argument("--tag")
    p.add_argument("--checkpoint")
    p.add_argument("--geometry", default="stock")
    p.add_argument("--seed", type=int, default=902631)
    p.add_argument("--train-seed", type=int, default=0)
    p.add_argument("--n", type=int, default=96)
    p.add_argument("--matrix", type=Path)
    p.add_argument("--zero-touch", action="store_true")
    launch(run, p.parse_args())
