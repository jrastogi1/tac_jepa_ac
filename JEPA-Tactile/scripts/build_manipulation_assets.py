"""Compose the cached UR5e with the reference Xela hand and an SDF YCB can.

Run with project CPU Python after the native hand import and asset download.
No source asset geometry is edited. Mount and material values are assumptions.
"""
import hashlib
import json
from pathlib import Path
import sys
import argparse
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Sdf, Gf

root = Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--reset-configs',action='store_true',help='Explicitly replace existing task settings with current defaults')
args=parser.parse_args()
sys.path.insert(0, str(root))
from jepa_tactile.manipulation import ARM_JOINTS, GraspTransportConfig
gen = root / "assets/generated"
gen.mkdir(exist_ok=True)
arm_path = root / "assets/vendor/isaac/Robots/UniversalRobots/ur5e/ur5e.usd"
hand_path = gen / "xela-hand.usd"
object_path = root / "assets/vendor/isaac/Props/YCB/Axis_Aligned_Physics/005_tomato_soup_can.usd"
for path in (arm_path, hand_path, object_path):
    if not path.is_file(): raise FileNotFoundError(path)

def transform(pos, quat):
    t = np.eye(4)
    t[:3, 3] = pos
    t[:3, :3] = Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()]).as_matrix()
    return t

stage = Usd.Stage.CreateNew(str(gen / "ur5e-xela.usda"))
robot = UsdGeom.Xform.Define(stage, "/Robot").GetPrim()
stage.SetDefaultPrim(robot)
UsdGeom.SetStageMetersPerUnit(stage, 1.)
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
arm = UsdGeom.Xform.Define(stage, "/Robot/Arm").GetPrim()
arm.GetReferences().AddReference("../vendor/isaac/Robots/UniversalRobots/ur5e/ur5e.usd")
arm.GetVariantSets().GetVariantSet("Gripper").SetVariantSelection("None")
arm.GetVariantSets().GetVariantSet("Sensor").SetVariantSelection("None")
hand = UsdGeom.Xform.Define(stage, "/Robot/Hand").GetPrim()
hand.GetReferences().AddReference("xela-hand.usd")
for prim in list(stage.Traverse()):
    if prim.HasAPI(UsdPhysics.ArticulationRootAPI): prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
stage.GetPrimAtPath("/Robot/Hand/root_joint").SetActive(False)
stage.GetPrimAtPath("/Robot/Arm/joints/robot_gripper_joint").SetActive(False)
UsdPhysics.ArticulationRootAPI.Apply(robot)
for prim in stage.Traverse():
    if prim.IsA(UsdPhysics.RevoluteJoint):
        # Native URDF import defaults to acceleration drives. The actuator
        # gains below are torque gains (Nm/rad); acceleration drives cannot
        # hold the hand against gravity with those same numeric values.
        UsdPhysics.DriveAPI.Apply(prim, "angular").CreateTypeAttr("force")
robot.AddAppliedSchema("PhysxArticulationAPI")
robot.CreateAttribute("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool).Set(False)
robot.CreateAttribute("physxArticulation:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(16)
robot.CreateAttribute("physxArticulation:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(4)

cache = UsdGeom.XformCache()
wrist = np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath("/Robot/Arm/wrist_3_link"))).T
mount = np.eye(4)
mount[:3, 3] = [0., 0., .11]  # Assumed flange spacer; hand extends ~0.109 m behind its origin.
hx = UsdGeom.Xformable(hand)
hx.ClearXformOpOrder()
hx.AddTransformOp().Set(Gf.Matrix4d((wrist @ mount).T.tolist()))
joint = UsdPhysics.FixedJoint.Define(stage, "/Robot/wrist_to_palm")
joint.CreateBody0Rel().SetTargets(["/Robot/Arm/wrist_3_link"])
joint.CreateBody1Rel().SetTargets(["/Robot/Hand/palm_link"])
joint.CreateLocalPos0Attr(Gf.Vec3f(0, 0, .11))
joint.CreateLocalPos1Attr(Gf.Vec3f(0))
joint.CreateLocalRot0Attr(Gf.Quatf(1))
joint.CreateLocalRot1Attr(Gf.Quatf(1))
stage.GetRootLayer().Save()

# Independent arm FK from the actual USD joint frames, for validation and a
# development-only scripted IK controller. The learned policy uses joint actions.
joints = []
for name in ARM_JOINTS:
    j = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath("/Robot/Arm/joints/" + name))
    joints.append({"name": name,
        "parent": str(j.GetBody0Rel().GetTargets()[0]).split("/")[-1],
        "child": str(j.GetBody1Rel().GetTargets()[0]).split("/")[-1],
        "parent_from_joint": transform(j.GetLocalPos0Attr().Get(), j.GetLocalRot0Attr().Get()).tolist(),
        "child_from_joint": transform(j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get()).tolist(),
        "axis": j.GetAxisAttr().Get()})
def fk(q):
    t = np.eye(4)
    for angle, j in zip(q, joints):
        r = np.eye(4)
        axis = np.eye(3)["XYZ".index(j["axis"])]
        r[:3, :3] = Rotation.from_rotvec(axis * angle).as_matrix()
        t = t @ np.array(j["parent_from_joint"]) @ r @ np.linalg.inv(j["child_from_joint"])
    return t @ mount
desired = np.eye(4)
desired[:3, :3] = np.eye(3)  # Fingers up; palm faces the shelf (+world X).
desired[:3, 3] = [.28, 0., .70]  # Ground-mounted arm beside, not on, the shelf.
def residual(q):
    t = fk(q)
    return np.r_[t[:3, 3] - desired[:3, 3], .2 * Rotation.from_matrix(t[:3, :3] @ desired[:3, :3].T).as_rotvec()]
solution = least_squares(residual, [0, -1.5, 1.8, -1.8, -1.5, 0], bounds=(-2*np.pi, 2*np.pi))
assert np.linalg.norm(residual(solution.x)) < 1e-5

# Preserve the source object's exact world-space mesh, recentered; orient its
# longest axis vertically. TacSL requires a triangle-mesh SDF, not a primitive.
source = Usd.Stage.Open(str(object_path))
meshes = [p for p in source.Traverse() if p.IsA(UsdGeom.Mesh)]
assert len(meshes) == 1
mesh = UsdGeom.Mesh(meshes[0])
t = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim())).T
points = np.array(mesh.GetPointsAttr().Get()) @ t[:3, :3].T + t[:3, 3]
points = points[:, [0, 2, 1]]
points[:, 1] *= -1  # Proper rotation: source Y becomes world Z.
center = (points.min(axis=0) + points.max(axis=0)) / 2
points -= center
obj_stage = Usd.Stage.CreateNew(str(gen / "ycb-soup-can.usda"))
obj = UsdGeom.Xform.Define(obj_stage, "/Object").GetPrim()
obj_stage.SetDefaultPrim(obj)
UsdGeom.SetStageMetersPerUnit(obj_stage, 1.)
UsdGeom.SetStageUpAxis(obj_stage, UsdGeom.Tokens.z)
UsdPhysics.RigidBodyAPI.Apply(obj)
source_mass = float(UsdPhysics.MassAPI(source.GetDefaultPrim()).GetMassAttr().Get())
UsdPhysics.MassAPI.Apply(obj).CreateMassAttr(source_mass)
visual = UsdGeom.Mesh.Define(obj_stage, "/Object/visual")
visual.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
visual.CreateFaceVertexCountsAttr(mesh.GetFaceVertexCountsAttr().Get())
visual.CreateFaceVertexIndicesAttr(mesh.GetFaceVertexIndicesAttr().Get())
visual.CreateSubdivisionSchemeAttr("none")
visual.CreateDisplayColorAttr([(0.75, .12, .08)])
# The scanned YCB visual mesh has open boundaries: using it directly as a
# signed collision field yields unreliable inside/outside values. A can is
# approximately convex, so preserve its visual mesh and use an outward-wound,
# watertight convex hull as the explicit collision/SDF approximation.
hull = ConvexHull(points)
faces = hull.simplices.copy()
normals = np.cross(points[faces[:,1]]-points[faces[:,0]], points[faces[:,2]]-points[faces[:,0]])
flip = np.einsum("ij,ij->i", normals, hull.equations[:,:3]) < 0
faces[flip] = faces[flip][:, [0, 2, 1]]
ids = np.unique(faces)
lookup = np.full(len(points), -1)
lookup[ids] = np.arange(len(ids))
faces = lookup[faces]
collision_points = points[ids]
edges = np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1)
assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()
shape = UsdGeom.Mesh.Define(obj_stage, "/Object/geometry")
shape.CreatePointsAttr([Gf.Vec3f(*p) for p in collision_points])
shape.CreateFaceVertexCountsAttr([3]*len(faces))
shape.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
shape.CreateSubdivisionSchemeAttr("none")
shape.CreateVisibilityAttr("invisible")
UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
UsdPhysics.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr("sdf")
shape.GetPrim().AddAppliedSchema("PhysxSDFMeshCollisionAPI")
shape.GetPrim().CreateAttribute("physxSDFMeshCollision:sdfResolution", Sdf.ValueTypeNames.Int).Set(128)
obj_stage.GetRootLayer().Save()
metadata = {"arm_source": str(arm_path.relative_to(root)), "hand_source": str(hand_path.relative_to(root)),
    "object_source": str(object_path.relative_to(root)),
    "mount_wrist_from_palm": mount.tolist(), "arm_joints": joints,
    "initial_arm_joint_positions": solution.x.tolist(),
    "object_half_extents_m": ((points.max(axis=0)-points.min(axis=0))/2).tolist(),
    "object_source_mass_kg": source_mass,
    "object_collision": {"approximation": "watertight convex hull of the source visual mesh",
                         "vertices": len(ids), "triangles": len(faces), "volume_m3": hull.volume},
    "assumptions": ["110 mm axial flange spacer; mounting calibration unavailable",
                    "Source YCB mass retained; configurable friction/compliance are development values",
                    "Hand self collisions disabled; all hand-object and object-table collisions enabled"],
    "source_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in (arm_path, hand_path, object_path)}}
(root / "configs/manipulation-robot.json").write_text(json.dumps(metadata, indent=2)+"\n")
if args.reset_configs or not (root / "configs/grasp-transport.json").exists():
    GraspTransportConfig().save(root / "configs/grasp-transport.json")
baseline = GraspTransportConfig(observation_mode="dextouch")
if args.reset_configs or not (root / "configs/grasp-transport-dextouch.json").exists():
    baseline.save(root / "configs/grasp-transport-dextouch.json")
print(json.dumps({"robot": str(gen / "ur5e-xela.usda"), "initial_arm_q": solution.x.tolist(),
                  "object_half_extents": metadata["object_half_extents_m"]}, indent=2))
