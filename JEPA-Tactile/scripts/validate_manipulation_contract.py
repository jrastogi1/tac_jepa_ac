"""CPU checks for task success semantics, timing and the composite asset graph."""
import json
from pathlib import Path
from dataclasses import replace
import sys
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from jepa_tactile.manipulation import GraspTransportConfig, TransportEvaluator, ArmKinematics, PaperGraspReward

cfg = GraspTransportConfig.load(root / "configs/grasp-transport.json")
assert np.isclose(cfg.control_dt, .1)
e = TransportEvaluator(replace(cfg,success_hold_seconds=.3))
goal = np.array(cfg.goal_position)
half = .05093
# Table sliding and lifting far from the target must never be counted as success.
for _ in range(10): assert not e.update([goal[0], goal[1], cfg.table_height+half], half, goal, .1)["success"]
assert not e.update([.2, .2, .8], half, goal, .1)["success"]
assert not e.update(goal, half, goal, .1)["success"]
assert not e.update(goal, half, goal, .1)["success"]
assert e.update(goal, half, goal, .1)["success"]
e.reset()
assert not e.ever_lifted and not e.success and e.hold_seconds == 0
e.update([.2,.2,.8],half,goal,.1)
e.update(goal, half, goal, .1)
e.update([.2, .2, .8], half, goal, .1)
assert not e.update(goal, half, goal, .1)["success"]
assert e.hold_seconds == .1
e.reset()
for _ in range(10): assert not e.update(goal, half, goal, .1, hand_contact=False)["success"]
# Reference-style task: lift above shelf, then transport DOWN to a held goal.
e=TransportEvaluator(cfg)
assert not e.update(goal,half,goal,.1)["success"]
assert not e.update([.6,0,cfg.table_height+.11],half,goal,.1)["success"]
assert e.update(goal,half,goal,.1,hand_contact=True)["success"]
assert cfg.goal_position[2] < cfg.table_height
assert cfg.robot_base_height == 0 and cfg.table_height == .65
assert np.isclose(cfg.physics_dt,1/120) and cfg.decimation == 12
r=PaperGraspReward(cfg);tips=np.array([[0.,0.,0.]]*4);obj=np.array([.6,0,.7])
r.reset(tips,obj,goal)
_,terms=r.update(tips,obj,goal,.05,False,np.zeros(22)); assert terms['reach']==0
_,terms=r.update(tips,obj,goal,.11,True,np.zeros(22)); assert terms['picked_bonus']==1
_,terms=r.update(tips,obj,goal,.11,True,np.zeros(22)); assert terms['picked_bonus']==0
r.reset(tips,obj,goal); assert not r.picked

stage = Usd.Stage.Open(str(root / "assets/generated/ur5e-xela.usda"))
roots = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
assert [str(p.GetPath()) for p in roots] == ["/Robot"]
moving = [p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]
assert len(moving) == 22
assert all(UsdPhysics.DriveAPI(p, "angular").GetTypeAttr().Get() == "force" for p in moving)
fixed_world = [p for p in stage.Traverse() if p.IsA(UsdPhysics.FixedJoint)
               and not UsdPhysics.Joint(p).GetBody0Rel().GetTargets()]
assert len(fixed_world) == 1 and fixed_world[0].GetName() == "root_joint"
assert not stage.GetPrimAtPath("/Robot/Hand/root_joint").IsActive()
assert not any(p.IsA(UsdPhysics.CollisionGroup) for p in stage.Traverse())
mount = UsdPhysics.FixedJoint(stage.GetPrimAtPath("/Robot/wrist_to_palm"))
assert str(mount.GetBody0Rel().GetTargets()[0]) == "/Robot/Arm/wrist_3_link"
assert str(mount.GetBody1Rel().GetTargets()[0]) == "/Robot/Hand/palm_link"
kin = ArmKinematics()
palm = kin.palm(kin.metadata["initial_arm_joint_positions"], cfg.robot_base_height)
assert np.allclose(palm[:3, 3], [.28, 0, .70], atol=1e-5)
assert np.allclose(palm[:3, 0], [1, 0, 0], atol=1e-5)
report = {"task_semantics": "pass", "joint_count": len(moving), "single_articulation_root": True,
          "no_hand_world_anchor": True, "no_hand_object_collision_filters": True,
          "independent_initial_palm_pose": palm.tolist()}
(root / "logs/manipulation-contract-validation.json").write_text(json.dumps(report, indent=2)+"\n")
print(json.dumps(report, indent=2))
