"""Prepare the bundled Allegro URDF with the evaluated task's USD mass data.

This is offline asset inspection using usd-core, not an Isaac Sim runtime.
Check full moving-joint transforms, including both USD joint frames.
"""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom, UsdPhysics

ROOT = Path(__file__).resolve().parents[1]


def transform(position, quaternion):
    result = np.eye(4)
    result[:3, 3] = position
    q = np.array([*quaternion.GetImaginary(), quaternion.GetReal()])
    result[:3, :3] = Rotation.from_quat(q).as_matrix() if np.linalg.norm(q) > 0 else np.eye(3)
    return result


def prepare(usd, package, output):
    source = package / 'isaacgym/assets/urdf/kuka_allegro_description/allegro.urdf'
    robot = ET.parse(source).getroot()
    stage = Usd.Stage.Open(str(usd))
    if stage is None:
        raise FileNotFoundError(usd)
    joints = {j.get('name'): j for j in robot.findall('joint')}
    max_position = max_rotation = 0.
    count = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        joint = UsdPhysics.RevoluteJoint(prim)
        native = joints[prim.GetName()]
        origin = native.find('origin')
        a = np.eye(4)
        a[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
        a[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
        b0 = transform(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get())
        b1 = transform(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())
        axis = np.fromstring(native.find('axis').get('xyz'), sep=' ')
        usd_axis = np.eye(3)['XYZ'.index(joint.GetAxisAttr().Get())]
        for angle in (0., -.22, .31):
            r = np.eye(4); r[:3, :3] = Rotation.from_rotvec(angle * axis).as_matrix()
            r_usd = np.eye(4); r_usd[:3, :3] = Rotation.from_rotvec(angle * usd_axis).as_matrix()
            x, y = a @ r, b0 @ r_usd @ np.linalg.inv(b1)
            max_position = max(max_position, float(np.abs(x[:3, 3] - y[:3, 3]).max()))
            max_rotation = max(max_rotation, float(np.abs(x[:3, :3] - y[:3, :3]).max()))
        count += 1
    if count != 16 or max_position > 1e-5 or max_rotation > 1e-4:
        raise ValueError(('Allegro joint frames do not match the checkpoint task', count, max_position, max_rotation))

    # The source has one unconnected index_biotac_tip link. The USD importer
    # omitted it. Keep exactly the same connected articulation here.
    reachable = {'allegro_mount'}
    for _ in range(len(joints)):
        for joint in joints.values():
            if joint.find('parent').get('link') in reachable:
                reachable.add(joint.find('child').get('link'))
    for link in list(robot.findall('link')):
        if link.get('name') not in reachable:
            robot.remove(link)
    bodies = {p.GetName(): p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    if reachable != set(bodies):
        raise ValueError(('Different connected body sets', sorted(reachable - set(bodies)), sorted(set(bodies) - reachable)))
    output.mkdir(parents=True, exist_ok=True)
    (output/'meshes').mkdir(exist_ok=True)
    cache = UsdGeom.XformCache()
    masses = {}
    for link in robot.findall('link'):
        name = link.get('name')
        mass_api = UsdPhysics.MassAPI(bodies[name])
        mass = float(mass_api.GetMassAttr().Get())
        diagonal = np.asarray(mass_api.GetDiagonalInertiaAttr().Get(), dtype=float)
        center = np.asarray(mass_api.GetCenterOfMassAttr().Get(), dtype=float)
        principal = mass_api.GetPrincipalAxesAttr().Get()
        rotation = transform([0, 0, 0], principal)[:3, :3]
        colliders = []
        collision_settings = []
        for prim in Usd.PrimRange(bodies[name], Usd.TraverseInstanceProxies()):
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if not prim.IsA(UsdGeom.Mesh):
                raise ValueError(('Unsupported source collision primitive',name,prim.GetTypeName()))
            contact = float(prim.GetAttribute('physxCollision:contactOffset').Get())
            rest = float(prim.GetAttribute('physxCollision:restOffset').Get())
            if abs(contact-.002)>1e-8 or abs(rest)>1e-8:
                raise ValueError(('Unexpected source hand collision offsets',prim.GetPath(),contact,rest))
            collision_settings.append(dict(contact_offset=contact,rest_offset=rest))
            mesh = UsdGeom.Mesh(prim)
            vertices = np.asarray(mesh.GetPointsAttr().Get(),dtype=float)
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),dtype=int)
            counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(),dtype=int)
            faces = []; offset = 0
            for size in counts:
                polygon = indices[offset:offset+size]
                faces.extend([[polygon[0],polygon[i],polygon[i+1]] for i in range(1,size-1)])
                offset += size
            matrix = np.array(cache.ComputeRelativeTransform(prim,bodies[name])[0]).T
            vertices = vertices@matrix[:3,:3].T+matrix[:3,3]
            collider = trimesh.Trimesh(vertices=vertices,faces=np.asarray(faces),process=False)
            approximation = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
            if approximation != 'convexHull':
                raise ValueError(('Unsupported collision approximation',name,approximation))
            colliders.append(collider.convex_hull)
        volume = sum(abs(mesh.volume) for mesh in colliders)
        prior_origin = link.find('inertial/origin')
        fallback_center = np.fromstring(prior_origin.get('xyz','0 0 0'),sep=' ') if prior_origin is not None else np.zeros(3)
        # Fixed biotac marker bodies have no collision shapes. Retain their
        # URDF COM; they cannot contribute any tactile contact observations.
        auto_center = sum(abs(mesh.volume)*mesh.center_mass for mesh in colliders)/volume if colliders else fallback_center
        auto_inertia = np.zeros((3,3))
        for mesh in colliders:
            delta = mesh.center_mass-auto_center
            auto_inertia += mesh.moment_inertia+abs(mesh.volume)*(np.eye(3)*(delta@delta)-np.outer(delta,delta))
        auto_mass_properties = not np.isfinite(center).all()
        if auto_mass_properties:
            center = auto_center
        auto_principal = np.linalg.norm([*principal.GetImaginary(),principal.GetReal()]) == 0
        if auto_principal and colliders:
            _,rotation = np.linalg.eigh(auto_inertia)
            if np.linalg.det(rotation)<0:
                rotation[:,0]*=-1
        if not (mass > 0 and (diagonal > 0).all() and np.isfinite(center).all()):
            raise ValueError(('Missing/invalid authored USD mass data', name, mass, diagonal, center))
        for old in list(link.findall('collision')):
            link.remove(old)
        for i,mesh in enumerate(colliders):
            destination=output/'meshes'/f'{name}-{i}.obj'
            mesh.export(destination)
            collision=ET.SubElement(link,'collision')
            geometry=ET.SubElement(collision,'geometry')
            ET.SubElement(geometry,'mesh',filename=str(destination.resolve()))
        old = link.find('inertial')
        if old is not None:
            link.remove(old)
        inertial = ET.SubElement(link, 'inertial')
        ET.SubElement(inertial, 'mass', value=str(mass))
        ET.SubElement(inertial, 'origin', xyz=' '.join(map(str, center)),
                      rpy=' '.join(map(str, Rotation.from_matrix(rotation).as_euler('xyz'))))
        ET.SubElement(inertial, 'inertia', ixx=str(diagonal[0]), iyy=str(diagonal[1]),
                      izz=str(diagonal[2]), ixy='0', ixz='0', iyz='0')
        masses[name] = dict(mass=mass, diagonal_inertia=diagonal.tolist(), center_of_mass=center.tolist(),
                            center_computed_from_colliders=bool(auto_mass_properties and colliders),
                            principal_axes_computed_from_colliders=bool(auto_principal and colliders),
                            collision_shapes=len(colliders),collision_settings=collision_settings)
    asset_root = package / 'isaacgym/assets/urdf'
    for mesh in robot.iter('mesh'):
        path = (asset_root / mesh.get('filename')).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        mesh.set('filename', str(path))
    ET.ElementTree(robot).write(output / 'allegro.urdf', encoding='utf-8', xml_declaration=True)
    root = stage.GetDefaultPrim()
    mount = np.array(cache.ComputeRelativeTransform(bodies['allegro_mount'], root)[0]).T
    if not np.allclose(mount, np.eye(4), atol=1e-6):
        raise ValueError('Unexpected mount frame relative to the USD articulation root')
    report = dict(source_usd=str(usd), source_usd_sha256=hashlib.sha256(usd.read_bytes()).hexdigest(),
                  source_urdf_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  prepared_urdf_sha256=hashlib.sha256((output/'allegro.urdf').read_bytes()).hexdigest(),
                  moving_joints=count, max_joint_position_difference_m=max_position,
                  max_joint_rotation_matrix_difference=max_rotation, bodies=masses,
                  description='Joint frames verified against original USD; collision convex hulls and authored mass/inertia copied from USD; automatic COM/axes resolved from hull volumes using uniform density; native Gym importer',
                  limitation='Automatic principal-axis inference and collision cooking differ between PhysX versions; this port does not establish bitwise physical equivalence')
    (output / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'bodies'}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--usd', type=Path, required=True)
    p.add_argument('--package', type=Path, default=ROOT.parent/'IsaacGym_Preview_TacSL_Package')
    p.add_argument('--output', type=Path, default=ROOT/'assets/generated/gym-reorientation')
    args = p.parse_args()
    prepare(args.usd, args.package, args.output)
