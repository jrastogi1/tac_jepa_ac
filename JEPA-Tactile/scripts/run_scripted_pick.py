"""Object-aware joint-PD grasp/lift/transport diagnostic, independent of JEPA/CEM.

The object is never attached or moved programmatically after environment reset.
All arm/hand motion uses the environment's normalized position-action interface.
"""
import argparse,json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--object-id',default='061_foam_brick');p.add_argument('--seed',type=int,default=0)
p.add_argument('--name',default='scripted-pick')
p.add_argument('--offset',type=float,nargs=3,default=[.015,-.045,.095],help='Palm offset from object: -X, +Y, +Z')
p.add_argument('--roll',type=float,default=90.)
p.add_argument('--axis',choices=['x','y'],default='y')
p.add_argument('--thumb',type=float,nargs=4,default=[.68031,.75955,.71648,1.22314])
p.add_argument('--lift',type=float,default=.10)
p.add_argument('--replay-dir',type=Path)
args=p.parse_args()
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},
    experience=str(root/'configs/physics-headless.kit'))
try:
    import numpy as np,torch
    from scipy.spatial.transform import Rotation
    from pxr import Usd,UsdPhysics
    from jepa_tactile.grasp_transport_env import GraspTransportEnv
    from jepa_tactile.manipulation import GraspTransportConfig,ArmKinematics
    from jepa_tactile.learning.replay import actor_packet,make_episode,save_episode
    from jepa_tactile.manipulation import JOINT_NAMES
    from dataclasses import asdict
    cfg=GraspTransportConfig.load(root/f'configs/grasp-{args.object_id}.json')
    env=GraspTransportEnv(cfg);env.reset(seed=args.seed)
    kin=ArmKinematics(env.robot_metadata)
    limits=env.robot.data.soft_joint_pos_limits[0,env.q_indices].cpu().numpy()
    phase='settle';frames=[];states=[];peak_contact=0.;max_z=-1;success=False;last_info={};count=0
    packets=[];actions=[];terms=[];truncs=[];phases=[]
    bodies={p.GetName():str(p.GetPath())for p in Usd.PrimRange(env.stage.GetPrimAtPath('/World/Robot'))if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    paths=[bodies[n]for n in env.robot.body_names]+['/World/Object']
    original=env._physics_step
    def tick():
        global count,max_z,peak_contact
        original();count+=1
        pos=env.object.data.root_pos_w[0].cpu().numpy()
        max_z=max(max_z,float(pos[2]))
        peak_contact=max(peak_contact,float(env.object_contacts.data.force_matrix_w.abs().max()))
        if count%6==0:
            poses=torch.cat([env.robot.data.body_state_w[0,:,:7],env.object.data.root_state_w[0,None,:7]],dim=0).cpu().numpy().copy()
            frames.append(poses);states.append((count*cfg.physics_dt,*pos,phase))
    env._physics_step=tick
    def command(q):
        global success,last_info
        action=np.clip(2*(q-limits[:,0])/(limits[:,1]-limits[:,0])-1,-1,1).astype(np.float32)
        obs,_,term,trunc,info=env.step(action);last_info=info;success|=bool(info['success'])
        if packets:
            actions.append(action);terms.append(term);truncs.append(trunc);phases.append(phase);packets.append(actor_packet(obs))
        elif obs['history_ready'][0]:packets.append(actor_packet(obs))
        if trunc:raise RuntimeError('Script exceeded the original episode time limit')
        if term and not success:raise RuntimeError(f'Object dropped or invalid state: {info}')
        return term
    def move(target,hand,steps):
        start=env.targets[0,env.q_indices].cpu().numpy().copy()
        end=start.copy();end[:6]=kin.solve(target,start[:6],cfg.robot_base_height);end[6:]=hand
        # Minimum-jerk joint interpolation avoids jumps at each waypoint.
        for i in range(1,steps+1):
            u=i/steps;u=10*u**3-15*u**4+6*u**5
            if command(start+(end-start)*u):return True
        pos=env.object.data.root_pos_w[0].cpu().numpy()
        print(phase,'object',pos.tolist(),'palm',env.robot.data.body_pos_w[0,env.palm_index].tolist(),
            'q_error',float(np.abs(env.robot.data.joint_pos[0,env.q_indices].cpu().numpy()-end).max()),
            'lift',max_z-cfg.table_height,'contact',peak_contact,flush=True)
        return False
    for _ in range(5):command(env.targets[0,env.q_indices].cpu().numpy())
    initial=env.object.data.root_pos_w[0].cpu().numpy().copy()
    hand_open=np.array([0,.25,.25,.25]*3+[.3,0.,0.,0.])
    hand_closed=np.array([0,.7,.9,.8]*3+args.thumb)
    rotation=Rotation.from_euler(args.axis,args.roll,degrees=True).as_matrix()
    center=initial+[-args.offset[0],args.offset[1],args.offset[2]]
    def pose(xyz):
        m=np.eye(4);m[:3,:3]=rotation;m[:3,3]=xyz;return m
    phase='approach';move(pose(center+[-.13,0,.15]),hand_open,20)
    phase='align';move(pose(center+[-.09,0,0]),hand_open,15)
    phase='reach';move(pose(center),hand_open,15)
    phase='close';move(pose(center),hand_closed,18)
    phase='lift';move(pose(center+[0,0,args.lift]),hand_closed,25)
    lifted=env.object.data.root_pos_w[0].cpu().numpy().copy()
    print('LIFT_RESULT',initial.tolist(),lifted.tolist(),flush=True)
    if lifted[2]<cfg.table_height+cfg.lift_height:
        raise RuntimeError('Scripted grasp failed to lift the object above the task threshold')
    phase='sideways';move(pose([center[0],cfg.goal_position[1]+args.offset[1],center[2]+args.lift]),hand_closed,22)
    phase='above goal';move(pose([cfg.goal_position[0]-args.offset[0],cfg.goal_position[1]+args.offset[1],center[2]+args.lift]),hand_closed,18)
    phase='lower to goal';move(pose(np.array(cfg.goal_position)+[-args.offset[0],args.offset[1],args.offset[2]]),hand_closed,28)
    if not success:
        phase='goal correction'
        for _ in range(min(12,int(cfg.episode_seconds/cfg.control_dt)-env.elapsed_steps-1)):
            obj=env.object.data.root_pos_w[0].cpu().numpy()
            palm=env.robot.data.body_pos_w[0,env.palm_index].cpu().numpy()
            if move(pose(palm+.8*(np.array(cfg.goal_position)-obj)),hand_closed,1):break
    assert success,'Did not meet the original grasp-and-transport success criterion'
    print('SCRIPTED_PICK_SUCCESS',last_info,flush=True)
finally:
    if 'env'in locals():
        if args.replay_dir is not None and actions:
            if not terms[-1] and not truncs[-1]:truncs[-1]=True
            meta=dict(schema='tactile-episode-v1',episode_id=f'pick-{args.object_id}-{args.seed}',
                split_group=f'collection-v1-grasp-{args.object_id}-{args.seed}',task='grasp',object_id=args.object_id,
                seed=args.seed,domain='force',control_hz=10,tactile_hz=100,action_mode='position',joint_names=JOINT_NAMES,
                teacher_uses_privileged_state=True,collection_policy='scripted_successful_pick_teacher',
                task_success=success,environment_config=asdict(cfg),phases=phases)
            save_episode(args.replay_dir/f'{meta["episode_id"]}.npz',make_episode(packets,actions,terms,truncs,limits,meta))
        if frames:
            np.savez_compressed(root/f'logs/{args.name}-trajectory.npz',paths=paths,poses=frames,
                time_s=[s[0]for s in states],object_position=[s[1:4]for s in states],phase=[s[4]for s in states],fps=20)
            env.export_snapshot(root/f'assets/generated/{args.name}-scene.usd')
        report={'success':success,'object_id':args.object_id,'seed':args.seed,'max_object_z_m':max_z,
            'max_lift_above_shelf_m':max_z-cfg.table_height,'physical_contact_peak_N':peak_contact,
            'goal':cfg.goal_position,'final_info':{k:v.tolist()if isinstance(v,np.ndarray)else v for k,v in last_info.items()},
            'policy':'Object-aware scripted joint-PD control; no JEPA/CEM and no object attachments/pose writes',
            'controller_configuration':{k:str(v)if isinstance(v,Path)else v for k,v in vars(args).items()},
            'environment_config':cfg.__dict__}
        (root/f'logs/{args.name}.json').write_text(json.dumps(report,indent=2)+'\n')
    if sys.exc_info()[0]is not None:
        import traceback,os;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    if 'env'in locals():env.close()
    sys.stdout.flush();sys.stderr.flush();app.close(wait_for_replicator=False,skip_cleanup=True)
