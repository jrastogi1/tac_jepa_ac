"""Import the Xela-equipped hand and verify all 368 attached force-field taxels.

Probe sweeps deliberately impose geometric penetration. They validate sensor
plumbing, contact locality, frames, timing and reset, not compliant skin physics.
"""
import json
from pathlib import Path
import sys
root = Path(__file__).resolve().parents[1]
from isaacsim import SimulationApp
app = SimulationApp({"headless":True,"fast_shutdown":False,"limit_cpu_threads":4},
                    experience=str(root/"configs/physics-headless.kit"))
try:
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation
    from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, Gf
    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab_assets.sensors import GELSIGHT_R15_CFG
    from jepa_tactile.layout import XelaLayout
    from jepa_tactile.adapter import TactileHistory, MagneticCalibration, assemble_patches, tactile_force_xyz
    from jepa_tactile.tacsl import XelaTacSLCfg

    layout = XelaLayout()
    generated = root/"assets/generated"
    generated.mkdir(parents=True,exist_ok=True)
    layout.portable_urdf(generated/"xela-allegro.urdf")
    # Use the native importer API bundled in the pinned Sim image. Lab's helper
    # expects importer 2.4.31, while this image bundles 2.4.30.
    import omni.kit.commands
    _, import_config=omni.kit.commands.execute("URDFCreateImportConfig")
    import_config.set_distance_scale(1.)
    import_config.set_make_default_prim(True)
    import_config.set_create_physics_scene(False)
    import_config.set_merge_fixed_joints(True)
    import_config.set_fix_base(True)
    import_config.set_self_collision(False)
    success, model=omni.kit.commands.execute("URDFParseFile",
        urdf_path=str(generated/"xela-allegro.urdf"),import_config=import_config)
    if not success: raise RuntimeError("Failed to parse Xela hand URDF")
    if model.root_link != "palm_link": raise RuntimeError(f"Unexpected root: {model.root_link}")
    usd_path=str(generated/"xela-hand.usd")
    success,_=omni.kit.commands.execute("URDFImportRobot",urdf_path=str(generated/"xela-allegro.urdf"),
        urdf_robot=model,import_config=import_config,dest_path=usd_path)
    if not success: raise RuntimeError("Failed to import Xela hand URDF")
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=.01,device="cuda:0",log_dir=str(root/"logs/isaaclab-xela")))
    hand_cfg = ArticulationCfg(
        prim_path="/World/Hand",spawn=sim_utils.UsdFileCfg(
            usd_path=usd_path,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0,0,.5),joint_pos={"joint_12":.28,"joint_.*":0.}),
        actuators={"hand":ImplicitActuatorCfg(joint_names_expr=["joint_.*"],stiffness=3.,damping=.1,effort_limit_sim=.5)},
    )
    # Set explicit joint positions: overlapping regexes can otherwise override thumb limits.
    hand_cfg.init_state.joint_pos={f"joint_{i}":(.28 if i==12 else 0.) for i in range(16)}
    robot = Articulation(hand_cfg)
    stage = sim.stage
    probe_prim = UsdGeom.Xform.Define(stage,"/World/Probe").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(probe_prim).CreateKinematicEnabledAttr(False)
    PhysxSchema.PhysxRigidBodyAPI.Apply(probe_prim).CreateDisableGravityAttr(True)
    UsdPhysics.MassAPI.Apply(probe_prim).CreateMassAttr(.01)
    import trimesh
    mesh = trimesh.creation.icosphere(subdivisions=2,radius=.002)
    geom = UsdGeom.Mesh.Define(stage,"/World/Probe/geometry")
    geom.CreatePointsAttr([Gf.Vec3f(*v) for v in mesh.vertices])
    geom.CreateFaceVertexCountsAttr([3]*len(mesh.faces))
    geom.CreateFaceVertexIndicesAttr(mesh.faces.ravel().tolist())
    UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(geom.GetPrim()).CreateApproximationAttr("sdf")
    PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(geom.GetPrim()).CreateSdfResolutionAttr(64)
    # Dedicated controlled contact probe: keep hand dynamics independent of imposed penetration.
    a=UsdPhysics.CollisionGroup.Define(stage,"/World/HandGroup")
    b=UsdPhysics.CollisionGroup.Define(stage,"/World/ProbeGroup")
    a.GetCollidersCollectionAPI().CreateIncludesRel().AddTarget("/World/Hand")
    b.GetCollidersCollectionAPI().CreateIncludesRel().AddTarget("/World/Probe")
    a.CreateFilteredGroupsRel().AddTarget(b.GetPath())
    b.CreateFilteredGroupsRel().AddTarget(a.GetPath())
    probe = RigidObject(RigidObjectCfg(prim_path="/World/Probe",spawn=None,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1,1,1))))
    sensors={}
    for p in layout.patches:
        bodies=[prim for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Hand"))
                if prim.GetName()==p.body and prim.HasAPI(UsdPhysics.RigidBodyAPI)]
        if len(bodies)!=1:
            raise RuntimeError(f"Expected one body for {p.body}, got {[str(b.GetPath()) for b in bodies]}")
        sensor_cfg=XelaTacSLCfg(
            prim_path=str(bodies[0].GetPath())+"/sensor_"+p.name,
            render_cfg=GELSIGHT_R15_CFG,enable_camera_tactile=False,enable_force_field=True,
            tactile_array_size=(p.stop-p.start,1),tactile_margin=0.,
            contact_object_prim_path_expr="/World/Probe",normal_contact_stiffness=1000.,
            tangential_stiffness=1.,friction_coefficient=.5,
            taxel_positions_body=p.positions_body.tolist(),taxel_rotations_body=p.rotations_body.tolist(),
        )
        sensors[p.name]=sensor_cfg.class_type(sensor_cfg)
    sim.reset()
    robot.reset(); probe.reset()
    q_indices=[robot.joint_names.index(name) for name in layout.joint_names]
    pose_errors=[]; normal_errors=[]
    history=TactileHistory(1,device="cuda:0")
    frames=[]; qs=[]; dqs=[]; times=[]; positions=[]; masks=[]; probe_positions=[]; actions=[]
    target=robot.data.default_joint_pos.clone()
    for step in range(18*16):
        patch_idx=step//16; phase=step%16
        p=layout.patches[patch_idx]
        # Several nonzero configurations check simulator/URDF FK beyond the rest pose.
        target=robot.data.default_joint_pos.clone()
        for j,index in enumerate(q_indices):
            target[:,index]+=.08*np.sin(step*.03+j*.43)
        target=torch.clamp(target,min=robot.data.soft_joint_pos_limits[...,0],max=robot.data.soft_joint_pos_limits[...,1])
        robot.set_joint_position_target(target);robot.write_data_to_sim()
        q=robot.data.joint_pos[0,q_indices].cpu().numpy()
        fk=layout.fk(q)
        base=np.eye(4);base[:3,3]=[0,0,.5]
        tid=(p.stop-p.start)//2
        t=base@fk[p.body]
        point=p.positions_body[tid]@t[:3,:3].T+t[:3,3]
        outward=t[:3,:3]@p.rotations_body[tid,:,2]
        # Separate, approach, hold/shear, release.
        depth= -.004 if phase<3 or phase>=13 else .0007
        center=point+outward*(.002-depth)
        if 8<=phase<13:
            center+=t[:3,:3]@p.rotations_body[tid,:,0]*(phase-8)*.00015
        state=probe.data.default_root_state.clone()
        velocity=np.zeros(3)
        if 8<=phase<13:
            velocity=t[:3,:3]@p.rotations_body[tid,:,0]*.015
        center-=velocity*.01
        state[:,:3]=torch.as_tensor(center,device=sim.device)
        state[:,7:]=0
        state[:,7:10]=torch.as_tensor(velocity,device=sim.device)
        probe.write_root_state_to_sim(state);probe.write_data_to_sim()
        sim.step(render=False);robot.update(.01);probe.update(.01)
        patch_forces={};world_points=[]
        measured_q=robot.data.joint_pos[0,q_indices].cpu().numpy()
        fk=layout.fk(measured_q)
        for patch in layout.patches:
            sensor=sensors[patch.name]
            sensor.update(.01,force_recompute=True)
            d=sensor.data
            patch_forces[patch.name]=tactile_force_xyz(d.tactile_normal_force,d.tactile_shear_force)
            t=base@fk[patch.body]
            expected=patch.positions_body@t[:3,:3].T+t[:3,3]
            actual=d.tactile_points_pos_w[0].cpu().numpy()
            pose_errors.append(float(np.abs(expected-actual).max()))
            from isaaclab.utils.math import quat_apply
            axis=torch.tensor([0.,0.,1.],device=sim.device).expand(1,len(expected),3)
            actual_n=quat_apply(d.tactile_points_quat_w,axis)[0].cpu().numpy()
            expected_n=np.einsum("ij,njk,k->ni",t[:3,:3],patch.rotations_body,[0,0,1])
            normal_errors.append(float(np.abs(expected_n-actual_n).max()))
            world_points.append(actual)
        force=assemble_patches(layout,patch_forces)
        if step==144: history.reset([0])
        window,ready=history.push(force,step*.01)
        frames.append(force[0].cpu().numpy());qs.append(measured_q.copy())
        dqs.append(robot.data.joint_vel[0,q_indices].cpu().numpy().copy())
        times.append(step*.01);positions.append(np.concatenate(world_points));masks.append(bool(ready[0]))
        probe_positions.append(probe.data.root_pos_w[0].cpu().numpy().copy())
        actions.append(target[0,q_indices].cpu().numpy().copy())
    frames=np.stack(frames)
    assert max(pose_errors)<2e-5, max(pose_errors)
    assert max(normal_errors)<2e-4, max(normal_errors)
    assert np.isfinite(frames).all() and np.abs(frames).max()>0
    motion=np.ptp(np.stack(qs),axis=0)
    assert (motion>.01).all(), motion
    distances=np.linalg.norm(np.stack(positions)-np.stack(probe_positions)[:,None],axis=-1)
    assert np.abs(frames[distances>.0022]).max()<1e-5, "Contact forces outside the probe geometry"
    per_patch=[]
    for i,p in enumerate(layout.patches):
        segment=frames[i*16:(i+1)*16,p.start:p.stop]
        peak=float(np.abs(segment).max())
        assert peak>0, f"Probe never activated {p.name}"
        release=float(np.abs(segment[13:]).max())
        assert release<1e-5, f"No-contact/release response in {p.name}: {release}"
        compression=float(segment[3:8,(p.stop-p.start)//2,2].mean())
        shear_peak=float(np.abs(segment[..., :2]).max())
        assert compression<0, f"Expected compression opposite to outward +Z for {p.name}"
        assert shear_peak>1e-5, f"No shear response for {p.name}"
        per_patch.append({"name":p.name,"peak_force":peak,"release_peak":release,
            "compression_mean_fz":compression,"shear_peak":shear_peak})
    assert not masks[144] and not masks[152] and masks[153]
    try:
        MagneticCalibration()(torch.as_tensor(frames))
        raise AssertionError("Uncalibrated encoder conversion was permitted")
    except RuntimeError: pass
    np.savez_compressed(root/"logs/xela-hand-trajectories.npz",force_xyz=frames,q=np.stack(qs),
        dq=np.stack(dqs),time_s=times,taxel_positions_world=np.stack(positions),history_ready=masks,
        joint_position_targets=np.stack(actions),probe_positions_world=np.stack(probe_positions),
        joint_names=layout.joint_names,patch_names=[p.name for p in layout.patches],
        force_frame="taxel-local XYZ; +Z outward",measured_calibration_available=False)
    # Export a stage for visualization in the compatible standalone renderer.
    stage.Export(str(generated/"xela-hand-scene.usd"))
    # Freeze measured body poses for an exact taxel-overlay snapshot. Physics
    # normally updates Fabric rather than USD, so a plain stage export is stale.
    by_name={prim.GetName():prim for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Hand"))
             if prim.HasAPI(UsdPhysics.RigidBodyAPI)}
    for i,name in enumerate(robot.body_names):
        prim=by_name[name]
        xform=UsdGeom.Xformable(prim)
        xform.ClearXformOpOrder();xform.SetResetXformStack(True)
        pos=robot.data.body_pos_w[0,i].cpu().numpy()
        quat=robot.data.body_quat_w[0,i].cpu().numpy()
        xform.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble,opSuffix="snapshot").Set(Gf.Vec3d(*pos.tolist()))
        xform.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble,opSuffix="snapshot").Set(
            Gf.Quatd(float(quat[0]),Gf.Vec3d(*quat[1:].tolist())))
    dots=UsdGeom.Points.Define(stage,"/World/XelaTaxelOverlay")
    dots.CreatePointsAttr([Gf.Vec3f(*v.tolist()) for v in positions[-1]])
    dots.CreateWidthsAttr([.0014]*368)
    dots.CreateDisplayColorAttr([(1.,.15,.05)]*368)
    dots.GetDisplayColorPrimvar().SetInterpolation("vertex")
    stage.Export(str(generated/"xela-hand-render.usd"))
    report={"taxels":368,"patches":18,"steps":len(frames),"sample_hz":100,
        "max_position_error_m":max(pose_errors),"max_normal_component_error":max(normal_errors),
        "joint_motion_range_rad":motion.tolist(),"contact_locality_verified":True,
        "per_patch":per_patch,"history_reset_verified":True,"magnetic_conversion":"blocked: no measured calibration",
        "scope":"Hardware-description geometry and probe-force plumbing; deliberately imposed penetration, not validated compliant-skin dynamics"}
    (root/"logs/xela-sim-validation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
except BaseException:
    import traceback;traceback.print_exc();raise
finally:
    if "sim" in locals(): type(sim).clear_instance()
    if sys.exc_info()[0] is None: app.set_setting("/app/fastShutdown",True)
    app.close(wait_for_replicator=False)
