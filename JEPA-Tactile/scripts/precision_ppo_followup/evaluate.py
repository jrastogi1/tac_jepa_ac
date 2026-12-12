"""Sharded dense, SO(3), geometry, successive-goal and action evaluations."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
from panels import scenario

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SCRIPTS/'precision_stock_ppo'))
from runtime import configs, launch


def main(args):
    import torch
    from environment import PrecisionEnv
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner
    from task_math import angle, relative_goal, reward_parts
    sys.path.insert(0,str(SCRIPTS/'geometry_precision_ppo'))
    from geometry import configure, lane_dimensions, properties

    torch.set_num_threads(2)
    if args.output.parts[:3] == ("runs", "four-workstreams", "D"):
        os.environ["ALLEGRO_MEASURED_SCALE"] = "1"
    provenance = {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in (Path(__file__),Path(__file__).with_name('panels.py'),
                            SCRIPTS/'precision_stock_ppo/environment.py',
                            SCRIPTS/'precision_stock_ppo/task_math.py')}
    started = time.monotonic()
    index = args.shard if args.shard is not None else int(os.getenv('SLURM_ARRAY_TASK_ID','0'))
    sequence_length = args.sequence
    successive = args.panel == 'successive'
    if successive:
        from panels import sample_axes
        seed = {'dev':53001,'teacher':85001,'student-dev':95001,'student-test':105001}.get(args.bank,53001)+index
        ticks = args.ticks or 300
        project = False
        n = args.repeats or 100
        axis = np.tile([0.,1.,0.],(n,1))
        degrees = np.zeros(n)
        categories = ['successive']*n
    else:
        seed,ticks,project,axis,degrees,categories = scenario(args.panel,index,args.bank,args.repeats)
        if args.angles:
            keep = np.isin(degrees,args.angles)
            if not keep.any():
                raise ValueError('Requested angles are absent from the panel')
            axis,degrees = axis[keep],degrees[keep]
            categories = [c for c,k in zip(categories,keep) if k]
        n = len(degrees)
    seed += args.seed_offset
    ticks = args.ticks or ticks
    project = project or args.project
    # The four-workstream coordinator creates the stage directory for its log
    # and status before launching this evaluator. Refuse to overwrite outputs.
    campaign_stage = args.output.parts[:3] == ("runs", "four-workstreams", "D")
    if campaign_stage:
        args.stock_policy = False  # These checkpoints use the 146-field precision policy.
    if campaign_stage and args.output.is_dir():
        unexpected = [p.name for p in args.output.iterdir()
                      if p.name != "status.json" and not (p.suffix == ".log" and p.stem.isdecimal())]
        if unexpected:
            raise FileExistsError(f"Evaluation output already exists: {unexpected}")
    args.output.mkdir(parents=True, exist_ok=campaign_stage)
    cfg,agent = configs(n,seed)
    cfg.episode_length_s = max(300,ticks)/30
    configure(cfg,args.geometry)
    collect_teacher = args.teacher_qualification is not None or args.current_stock_teacher
    tactile = args.tactile_audit or collect_teacher or args.student is not None
    if tactile:
        sys.path.insert(0,str(SCRIPTS/'tactile_precision_distillation'))
        import sensors
        sensors.enable(cfg)
        if collect_teacher:
            if args.bank!='teacher':
                raise ValueError('Teacher data must use the separate demonstration bank')
            if args.current_stock_teacher:
                sensors.current_stock_teacher(args.checkpoint,args.geometry)
            else:
                sensors.qualified_teacher(args.teacher_qualification,args.checkpoint,args.geometry)
    if args.contacts:
        cfg.robot_cfg.spawn.activate_contact_sensors = True

    class EvalEnv(PrecisionEnv):
        def _setup_scene(self):
            super()._setup_scene()
            if tactile:
                sensors.enable_contact_processing()

        def _get_observations(self):
            obs = super()._get_observations()
            if args.trained_clock:
                obs['policy'][:,-5] = (1-self.episode_length_buf/300).clamp(0,1)
            if args.condition:
                obs['policy'] = torch.cat((obs['policy'],self.geometry_dims/.06),dim=-1)
            if args.stock_policy:
                obs['policy'] = obs['policy'][:,:124]
            return obs

        def _reset_idx(self,ids):
            self.resetting = True
            super()._reset_idx(ids)
            self.resetting = False
            if successive:
                ids = self.hand._ALL_INDICES if ids is None else ids
                self.fixed[ids] = False
                self.sequence_count[ids] = 0
                self._sample(ids)

        def _sample(self, ids):
            if successive and self.resetting:
                return
            if not self.ready_for_successive or not successive:
                return super()._sample(ids)
            if not sequence_length:
                return super()._sample(ids)
            index = self.sequence_count[ids].clamp_max(sequence_length-1)
            self.goal_rot[ids] = self.sequences[ids,index]
            self.sequence_count[ids] += 1

        def _get_rewards(self):
            result = super()._get_rewards()
            if successive and sequence_length:
                done = self.successes >= sequence_length
                self.verified |= done
                self.goal_rot[done] = self.sequences[done,-1]
            return result

        ready_for_successive = False
        resetting = False

    if args.stock_policy:
        cfg.observation_space = 124
    if args.condition:
        cfg.observation_space += 3
    env = EvalEnv(cfg)
    if tactile:
        env.tactile_sensor = sensors.attach(env)
    if args.condition:
        env.geometry_dims = lane_dimensions(env)
    env.tolerance = math.radians(5)
    env.required = 30
    env.excursion_limit = .1 if project else None
    axes_t = torch.as_tensor(axis,device=env.device,dtype=torch.float32)
    degrees_t = torch.as_tensor(np.radians(degrees),device=env.device,dtype=torch.float32)
    env.evaluation = (axes_t,degrees_t) if not successive else None
    env.sequence_count = torch.zeros(n,device=env.device,dtype=torch.long)
    if sequence_length:
        rng = np.random.default_rng(seed+20000)
        abase = sample_axes(rng,n*sequence_length)
        mags = rng.uniform(20,180,n*sequence_length)
        # Mix absolute Haar goals and relative increments around the previous target.
        increments = mags.reshape(n,sequence_length)
        for j in range(sequence_length):
            if j%5==1: increments[:,j] = 180
            if j%5==2: increments[:,j] = -155
            if j%5==3: increments[:,j] = 15
        origin = torch.tensor([1.,0,0,0],device=env.device).repeat(n,1)
        axes_seq = torch.as_tensor(abase.reshape(n,sequence_length,3),device=env.device,dtype=torch.float32)
        mag_seq = torch.as_tensor(np.deg2rad(increments),device=env.device,dtype=torch.float32)
        seq = []
        for j in range(sequence_length):
            if j%5==4:
                origin = torch.nn.functional.normalize(torch.as_tensor(rng.normal(size=(n,4)),
                                                       device=env.device,dtype=torch.float32),dim=-1)
            else:
                origin = relative_goal(origin,axes_seq[:,j],mag_seq[:,j])
            seq.append(origin)
        env.sequences = torch.stack(seq,dim=1)
    env.ready_for_successive = True
    vec = RslRlVecEnvWrapper(env,clip_actions=agent.clip_actions)
    runner = OnPolicyRunner(vec,agent.to_dict(),log_dir=None,device=env.device)
    meta = runner.load(str(args.checkpoint),load_optimizer=False)
    if args.stock_policy:
        assert runner.current_learning_iteration+1==args.update
    elif meta['completed'] != args.update:
        raise ValueError('Checkpoint has a different completed update count')
    actor = runner.get_inference_policy(device=env.device)
    env.reset(seed=seed)
    physical = {}
    if args.mass_scale!=1. or args.friction_scale!=1. or args.box_mass:
        view=env.object.root_physx_view
        ids=torch.arange(n,device='cpu')
        if args.mass_scale!=1.:
            mass=view.get_masses()*args.mass_scale
            inertia=view.get_inertias()*args.mass_scale
            view.set_masses(mass,ids)
            view.set_inertias(inertia,ids)
            torch.testing.assert_close(view.get_masses(),mass)
            physical['object_mass_kg']=float(mass[0].reshape(-1)[0])
        if args.box_mass:
            mass_value, x, y, z = args.box_mass
            if min(args.box_mass)<=0:
                raise ValueError("Box dimensions and mass must be positive")
            mass = view.get_masses().fill_(mass_value)
            diag = mass.new_tensor([y*y+z*z,x*x+z*z,x*x+y*y])*mass_value/12
            inertia = torch.diag(diag).reshape(1,9).expand(n,9).contiguous()
            view.set_masses(mass,ids)
            view.set_inertias(inertia,ids)
            torch.testing.assert_close(view.get_masses(),mass)
            torch.testing.assert_close(view.get_inertias(),inertia)
            physical.update(object_mass_kg=mass_value, principal_inertia_kg_m2=diag.tolist())
        if args.friction_scale!=1.:
            material=view.get_material_properties()
            material[...,:2] *= args.friction_scale
            view.set_material_properties(material,ids)
            torch.testing.assert_close(view.get_material_properties(),material)
            physical['object_friction_coefficients']=material[0,:,:2].tolist()
    obs = vec.get_observations()
    goal = env.goal_rot.clone()
    reset_orientation = env.object_rot.clone()
    lo,hi = env.hand_dof_lower_limits.clone(),env.hand_dof_upper_limits.clone()
    initial = dict(object=env.object.data.root_state_w.clone(), origins=env.scene.env_origins.clone(),
                   hand_root=env.hand.data.root_state_w.clone(), joints=env.hand_dof_pos.clone(),
                   joint_vel=env.hand_dof_vel.clone(), target=env.cur_targets.clone(), lo=lo, hi=hi,
                   goal=goal, fingertip_position=env.fingertip_pos.clone(),
                   fingertip_orientation=env.fingertip_rot.clone())
    if sequence_length:
        initial['goal_sequence'] = env.sequences
    alive = torch.ones(n,device=env.device,dtype=torch.bool)
    frames = []
    details = []
    reward_frames = []
    tactile_before, tactile_after, labels, public = [],[],[],[]
    observation = None
    learner = None
    history = []
    if args.student:
        from student import Student
        st = torch.load(args.student,map_location=env.device,weights_only=True)
        learner = Student(st['variant']).to(env.device).eval()
        learner.load_state_dict(st['model'])
        history_length = st['history']

    def public_observation(pre):
        return torch.cat((pre[:,:32],pre[:,108:140],pre[:,-6:-4],reset_orientation,env.goal_rot),dim=-1)
    action = mean = sigma = None
    action_penalty_check = []
    teacher_queries = 0
    interventions = 0
    safety_interventions = 0
    decision_count = 0
    rescued = torch.zeros_like(alive)
    queried_action = torch.zeros_like(alive)
    policy = runner.alg.policy
    if args.contacts:
        contact_view = env.hand.root_physx_view

    def collect(error,award,saturation,tracking):
        frames.append(torch.cat((torch.stack((error,(env.object_pos-env.start_pos).norm(dim=-1),
                          saturation,tracking,award,env.reset_terminated,alive),dim=1),
                          env.object_angvel,env.object_pos,env.object_rot,env.goal_rot,
                          queried_action[:,None],rescued[:,None]),dim=1))
        if args.trace == 'audit':
            analytical = -.0002*env.actions.square().sum(-1).mean()
            logged = env.extras['log']['reward/action']
            torch.testing.assert_close(analytical,logged)
            action_penalty_check.append(logged)
        if args.trace != 'metrics':
            cmd = env.cur_targets
            applied = env.hand.data.joint_pos_target[:,env.actuated_dof_indices]
            torque = env.hand.data.applied_torque
            detail = torch.stack((action,mean,sigma,action.clamp(-1,1),cmd,applied,
                                env.hand_dof_pos,env.hand_dof_vel,torque),dim=1)
            details.append(detail.to(dtype=torch.float32))
        if tactile:
            tactile_after.append(sensors.read(env.tactile_sensor).clone())
        if collect_teacher:
            # Post-action tensors are captured before the reset overwrites terminal state.
            pre = observation['policy']
            prop_after = torch.cat((env.hand_dof_pos,env.hand_dof_vel,env.cur_targets),dim=-1)
            reward = reward_parts(error,(env.object_pos-env.in_hand_pos).norm(dim=-1),
                                  action,env.object_angvel,env.tolerance,award)
            labels.append(torch.cat((pre,mean,sigma,action,prop_after,env.goal_rot,
                                     award[:,None],env.reset_buf[:,None],reward),dim=-1).clone())
            public.append(public_observation(pre).clone())
        if args.contacts:
            reward_frames.append(contact_view.get_link_incoming_joint_force()[:,env.finger_bodies].clone())

    env.capture = collect
    hold = (2*(initial['target']-lo)/(hi-lo)-1)
    with torch.inference_mode():
        for t in range(ticks):
            observation = obs
            if tactile:
                before = sensors.read(env.tactile_sensor).clone()
                if t == 0:
                    before.zero_()
                tactile_before.append(before)
            needs_teacher = learner is None or collect_teacher
            mean = actor(obs) if needs_teacher else None
            if collect_teacher:
                teacher_queries += int(alive.sum())
            if args.trace == 'audit' or args.sampled or collect_teacher:
                policy._update_distribution(policy.actor_obs_normalizer(policy.get_actor_obs(obs)))
                sigma = policy.action_std
            elif needs_teacher:
                sigma = torch.zeros_like(mean)
            action = hold if args.panel=='hold' else policy.distribution.sample() if args.sampled else mean
            if learner:
                frame = (public_observation(obs['policy']),tactile_before[-1])
                history.append(frame)
                history = history[-history_length:]
                window = [history[0]]*(history_length-len(history))+history
                prop,force = (torch.stack(x,dim=1) for x in zip(*window))
                if args.sensor_shift!='clean':
                    from jepa_tactile.reorientation.contact_jepa import corrupt
                    if args.sensor_shift=='delay_2' and force.shape[1]<2:
                        raise ValueError('Two-step delay needs at least two history frames')
                    force = corrupt(force,args.sensor_shift,args.force_scale)
                student_action = learner(prop,force)
                if args.dagger_beta or args.rescue_distance:
                    accept_teacher = torch.rand(n,device=env.device) < args.dagger_beta
                    if args.rescue_distance:
                        rescue = (env.object_pos-env.start_pos).norm(dim=-1)>=args.rescue_distance
                        rescued = rescue & alive & ~accept_teacher
                        safety_interventions += int(rescued.sum())
                        accept_teacher |= rescue
                    queried_action = accept_teacher & alive
                    interventions += int((accept_teacher & alive).sum())
                    action = torch.where(accept_teacher[:,None],action,student_action)
                else:
                    action = student_action
                if not needs_teacher:
                    mean,sigma = action,torch.zeros_like(action)
            decision_count += int(alive.sum()) if tactile else 0
            obs,_,done,_ = vec.step(action)
            alive &= ~done.bool()
            if not successive and t%30==0:
                torch.testing.assert_close(env.goal_rot[alive],goal[alive])
    state = {k:v.cpu().numpy() for k,v in initial.items()}
    np.savez_compressed(args.output/'initial.npz',**state)
    trace = torch.stack(frames).cpu().numpy()
    np.savez_compressed(args.output/'trajectory.npz',trace=trace,
        fields=['error_rad','displacement_m','saturation','tracking','award','drop','active',
                'omega_x','omega_y','omega_z','object_x','object_y','object_z',
                'object_qw','object_qx','object_qy','object_qz','goal_qw','goal_qx','goal_qy','goal_qz',
                'expert_action_used','rescue_action_used'])
    if details:
        np.savez_compressed(args.output/'joints.npz',joints=torch.stack(details).cpu().numpy(),
            fields=['raw','mean','std','clipped','command','applied','position','velocity','torque'])
    if reward_frames:
        np.savez_compressed(args.output/'contact-wrenches.npz',incoming=torch.stack(reward_frames).cpu().numpy())
    if tactile:
        f0,f1 = [torch.stack(x).cpu().numpy() for x in (tactile_before,tactile_after)]
        np.savez_compressed(args.output/'filtered-tactile.npz',before=f0,after=f1)
        norms = np.linalg.norm(f1,axis=-1)[trace[:,:,6].astype(bool)]
        if not np.any(norms>1e-5):
            raise RuntimeError('Contact view produced no nonzero forces during active trials')
        info = dict(channel='Per-link normal force resultant, world XYZ, N',links=sensors.LINKS,
                    hz=30,physics_hz=120,requires_object_pose=False,nonzero_fraction=float(np.mean(norms>1e-5)),
                    force_range_N=[float(norms.min()),float(norms.max())])
        (args.output/'sensor-audit.json').write_text(json.dumps(info,indent=2)+'\n')
        if collect_teacher:
            np.savez_compressed(args.output/'student-inputs.npz',
                               proprio=torch.stack(public).cpu().numpy(),tactile=f0,next_tactile=f1)
            lab = torch.stack(labels).cpu().numpy()
            np.savez_compressed(args.output/'privileged-labels.npz', privileged=lab[:,:,:146],
                teacher_mean=lab[:,:,146:162],teacher_std=lab[:,:,162:178],executed=lab[:,:,178:194],
                next_proprio_physical=lab[:,:,194:242],current_goal=lab[:,:,242:246],
                verified=lab[:,:,246],done=lab[:,:,247],reward_components=lab[:,:,248:254],
                active=trace[:,:,6].astype(bool))
    from analysis import episode
    rows = []
    for i in range(n):
        signature = np.concatenate((state['object'][i,:3]-state['origins'][i],
                                    state['object'][i,3:],state['joints'][i],state['joint_vel'][i]))
        uid = hashlib.sha256(np.round(signature,6).tobytes()).hexdigest()[:20]
        rows.append(dict(lane=i,seed=seed,reset_id=f'{args.bank}-{seed}-{i}', reset_hash=uid,
                         category=categories[i],requested_angle=float(degrees[i]),axis=axis[i].tolist(),
                         **episode(trace[:,i],ticks)))
    asset = properties(env) if args.inspect_asset else None
    data = dict(update=args.update,checkpoint=str(args.checkpoint),panel=args.panel,bank=args.bank,shard=index,
                geometry=args.geometry,ticks=ticks,stock_policy=args.stock_policy,clock='trained-300' if args.trained_clock else cfg.episode_length_s,
                criterion='10cm+stock' if project else 'stock',sequence=sequence_length,
                action='dagger' if args.student and collect_teacher else 'student' if args.student else
                       'sampled' if args.sampled else 'passive' if args.panel=='hold' else 'deterministic',
                dagger_beta=args.dagger_beta,expert_queries=teacher_queries,
                expert_interventions=interventions,safety_interventions=safety_interventions,
                active_tactile_decisions=decision_count,
                asset=asset,source_sha256=provenance,
                teacher_collection=collect_teacher,current_stock_teacher=args.current_stock_teacher,
                verified_raw_penalty=float(torch.stack(action_penalty_check).mean()) if action_penalty_check else None,
                sensor_shift=args.sensor_shift,physical_perturbation=physical,student=str(args.student) if args.student else None,
                elapsed_seconds=time.monotonic()-started,episodes=rows)
    pending = args.output/'complete.tmp'
    pending.write_text(json.dumps(data,allow_nan=False)+'\n')
    pending.replace(args.output/'complete.json')
    print(f'{args.panel} shard {index} saved {n} trials, {sum(row["terminal"] for row in rows)} terminal',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--update',type=int,required=True)
    p.add_argument('--panel',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--bank',choices=['dev','locked','geometry','audit','teacher','student-dev','student-test'],default='dev')
    p.add_argument('--seed-offset',type=int,default=0)
    p.add_argument('--shard',type=int)
    p.add_argument('--repeats',type=int)
    p.add_argument('--ticks',type=int)
    p.add_argument('--geometry',default='stock')
    p.add_argument('--trace',choices=['metrics','full','audit'],default='full')
    p.add_argument('--sampled',action='store_true')
    p.add_argument('--project',action='store_true')
    p.add_argument('--trained-clock',action='store_true')
    p.add_argument('--inspect-asset',action='store_true')
    p.add_argument('--condition',action='store_true')
    p.add_argument('--stock-policy',action='store_true')
    p.add_argument('--angles',type=int,nargs='+')
    p.add_argument('--tactile-audit',action='store_true')
    p.add_argument('--student',type=Path)
    p.add_argument('--sensor-shift',choices=['clean','gain_1.4','dead_middle','delay_2','noise_0.02'],default='clean')
    p.add_argument('--mass-scale',type=float,default=1.)
    p.add_argument('--box-mass',type=float,nargs=4)
    p.add_argument('--friction-scale',type=float,default=1.)
    p.add_argument('--force-scale',type=float,default=1.)
    p.add_argument('--rescue-distance',type=float)
    p.add_argument('--dagger-beta',type=float,default=0.)
    p.add_argument('--teacher-qualification',type=Path)
    p.add_argument('--current-stock-teacher',action='store_true')
    p.add_argument('--contacts',action='store_true')
    p.add_argument('--sequence',type=int,choices=[0,2,5,10,20],default=0)
    args = p.parse_args()
    if not 0<=args.dagger_beta<=1 or args.dagger_beta and not (args.student and (args.teacher_qualification or args.current_stock_teacher)):
        p.error('DAgger requires a student, a matching teacher qualification, and beta in [0,1]')
    if args.rescue_distance is not None and (not (args.student and args.current_stock_teacher) or not 0<args.rescue_distance<.1):
        p.error('A rescue intervention requires current-teacher DAgger collection and a distance below 10 cm')
    if not all(math.isfinite(x) and x>0 for x in (args.mass_scale,args.friction_scale,args.force_scale)):
        p.error('Perturbation scales must be positive and finite')
    if args.student and (args.stock_policy or args.condition):
        p.error('Student evaluation expects the 146-value precision environment')
    launch(main,args)
