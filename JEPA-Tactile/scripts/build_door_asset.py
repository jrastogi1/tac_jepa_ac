"""Build a grey hinged leaf, dark U-frame and red L-lever from the public reference.

Dimensions, masses and latch mechanics are assumptions; thresholds/ranges come
from DexTouch. Every tactile body has a closed SDF without convexifying the frame.
"""
from pathlib import Path
import sys,json,argparse,hashlib
from dataclasses import replace
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics,Sdf,Gf
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from jepa_tactile.door import DoorConfig
parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',type=Path)
args=parser.parse_args();cfg=DoorConfig.load(args.config) if args.config else DoorConfig()
cfg.validate();gen=root/'assets/generated';gen.mkdir(exist_ok=True)

def extrude_polygon(poly,half_thickness):
    """Ear-clipped closed prism; input polygon is in local YZ, extrusion X."""
    p=np.array(poly,dtype=float)
    if np.cross(p,np.roll(p,-1,axis=0)).sum()<0:p=p[::-1]
    remaining=list(range(len(p)));triangles=[]
    def cross(a,b):return a[0]*b[1]-a[1]*b[0]
    while len(remaining)>3:
        for k,i in enumerate(remaining):
            a,b,c=remaining[k-1],i,remaining[(k+1)%len(remaining)]
            if cross(p[b]-p[a],p[c]-p[b])<=1e-12:continue
            others=[j for j in remaining if j not in (a,b,c)]
            if any(min(cross(p[b]-p[a],p[j]-p[a]),cross(p[c]-p[b],p[j]-p[b]),
                       cross(p[a]-p[c],p[j]-p[c]))>=-1e-12 for j in others):continue
            triangles.append([a,b,c]);remaining.pop(k);break
        else:raise ValueError('Cannot triangulate door profile')
    triangles.append(remaining)
    n=len(p);vertices=np.array([[-half_thickness,*q]for q in p]+[[half_thickness,*q]for q in p])
    faces=[[c,b,a]for a,b,c in triangles]+[[a+n,b+n,c+n]for a,b,c in triangles]
    for i in range(n):
        j=(i+1)%n;faces.extend([[i,j,j+n],[i,j+n,i+n]])
    return vertices,np.array(faces)

def sdf_mesh(stage,path,v,f,color):
    edges=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1)
    assert (np.unique(edges,axis=0,return_counts=True)[1]==2).all()
    assert np.einsum('ij,ij->i',v[f[:,0]],np.cross(v[f[:,1]],v[f[:,2]])).sum()>0
    m=UsdGeom.Mesh.Define(stage,path);m.CreatePointsAttr([Gf.Vec3f(*p)for p in v])
    m.CreateFaceVertexCountsAttr([3]*len(f));m.CreateFaceVertexIndicesAttr(f.ravel().tolist())
    m.CreateSubdivisionSchemeAttr('none');m.CreateDisplayColorAttr([color])
    UsdPhysics.CollisionAPI.Apply(m.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr('sdf')
    m.GetPrim().AddAppliedSchema('PhysxSDFMeshCollisionAPI')
    m.GetPrim().CreateAttribute('physxSDFMeshCollision:sdfResolution',Sdf.ValueTypeNames.Int).Set(256)
    return m

s=Usd.Stage.CreateNew(str(gen/'dextouch-door.usda'));r=UsdGeom.Xform.Define(s,'/Door').GetPrim();s.SetDefaultPrim(r)
UsdGeom.SetStageMetersPerUnit(s,1.);UsdGeom.SetStageUpAxis(s,UsdGeom.Tokens.z)
UsdPhysics.ArticulationRootAPI.Apply(r)
r.AddAppliedSchema('PhysxArticulationAPI');r.CreateAttribute('physxArticulation:enabledSelfCollisions',Sdf.ValueTypeNames.Bool).Set(False)
w,h,b=cfg.door_width,cfg.door_height,cfg.frame_width
positions={'Frame':(0,0,0),'Panel':(0,.003,.003),
           'Handle':(-cfg.door_thickness/2,w-cfg.handle_edge_inset,cfg.handle_height)}
for name,pos in positions.items():
    p=UsdGeom.Xform.Define(s,'/Door/'+name);p.AddTranslateOp().Set(Gf.Vec3d(*pos))
    UsdPhysics.RigidBodyAPI.Apply(p.GetPrim());UsdPhysics.MassAPI.Apply(p.GetPrim()).CreateMassAttr(
        cfg.door_mass if name=='Panel' else cfg.handle_mass if name=='Handle' else 10.)
frame=[(-b,-b),(w+b,-b),(w+b,h+b),(-b,h+b),(-b,-b)]
# U-frame with an open bottom; do not convex-hull the opening shut.
frame=[(-b,-b),(0,-b),(0,h),(w,h),(w,-b),(w+b,-b),(w+b,h+b),(-b,h+b)]
v,f=extrude_polygon(frame,.035);sdf_mesh(s,'/Door/Frame/geometry',v,f,(.055,.055,.055))
v,f=extrude_polygon([(0,0),(w-.006,0),(w-.006,h-.006),(0,h-.006)],cfg.door_thickness/2)
sdf_mesh(s,'/Door/Panel/geometry',v,f,(.30,.30,.30))
# A connected, concave L-lever prism. Build in XY then rotate the extrusion
# axis to Z. It is not a convex hull that fills the grasping space behind it.
outline=[(0,.015),(-.12,.015),(-.12,-.15),(-.08,-.15),(-.08,-.015),(0,-.015)]
v,f=extrude_polygon(outline,.015)
v=v[:,[1,2,0]]  # Cyclic permutation preserves orientation; profile becomes XY.
sdf_mesh(s,'/Door/Handle/geometry',v,f,(.8,.025,.025))
plate=UsdGeom.Cylinder.Define(s,'/Door/Panel/HandlePlate');plate.CreateAxisAttr('X')
plate.CreateRadiusAttr(.035);plate.CreateHeightAttr(.006)
plate.AddTranslateOp().Set(Gf.Vec3d(-cfg.door_thickness/2-.003,w-cfg.handle_edge_inset-.003,cfg.handle_height-.003))
plate.CreateDisplayColorAttr([(.03,.03,.03)])
anchor=UsdPhysics.FixedJoint.Define(s,'/Door/anchor');anchor.CreateBody1Rel().SetTargets(['/Door/Frame'])
hinge=UsdPhysics.RevoluteJoint.Define(s,'/Door/door_hinge');hinge.CreateBody0Rel().SetTargets(['/Door/Frame'])
hinge.CreateBody1Rel().SetTargets(['/Door/Panel']);hinge.CreateAxisAttr('Z')
hinge.CreateLocalPos0Attr(Gf.Vec3f(0,.003,.003));hinge.CreateLocalPos1Attr(Gf.Vec3f(0))
hinge.CreateLowerLimitAttr(0.);hinge.CreateUpperLimitAttr(float(np.rad2deg(cfg.door_max_angle)))
lever=UsdPhysics.RevoluteJoint.Define(s,'/Door/handle_hinge');lever.CreateBody0Rel().SetTargets(['/Door/Panel'])
lever.CreateBody1Rel().SetTargets(['/Door/Handle']);lever.CreateAxisAttr('X')
lever.CreateLocalPos0Attr(Gf.Vec3f(-cfg.door_thickness/2,w-cfg.handle_edge_inset-.003,cfg.handle_height-.003))
lever.CreateLocalPos1Attr(Gf.Vec3f(0));lever.CreateLowerLimitAttr(0.)
lever.CreateUpperLimitAttr(float(np.rad2deg(cfg.handle_max_angle)))
for j in (hinge,lever):
    d=UsdPhysics.DriveAPI.Apply(j.GetPrim(),'angular');d.CreateTypeAttr('force')
    d.CreateStiffnessAttr(0.);d.CreateDampingAttr(0.);d.CreateMaxForceAttr(10.)
s.GetRootLayer().Save()
for mode in ('xela','dextouch'):
    c=replace(cfg,observation_mode=mode);c.save(root/f'configs/door-{mode}.json')
(root/'configs/door-provenance.json').write_text(json.dumps({
    'paper':'https://arxiv.org/html/2401.12496v2','video':'https://lee-kangwon.github.io/dextouch/videos/training_opening.mp4',
    'published':{'handle_threshold_degrees':60,'door_threshold_degrees':50,'random_horizontal_half_range_m':.55,
                 'random_vertical_half_range_m':.20,'random_yaw':False,'robot_actions':22,'control_hz':10},
    'inferred':['Geometry/dimensions/mounting height','Door and handle masses','Spring/damping/friction',
                'Latch constraint and re-engagement','Initial robot pose','Reward weights and timeout'],
    'asset_parameters':{k:getattr(cfg,k)for k in ['door_width','door_height','door_thickness','frame_width',
        'handle_height','handle_edge_inset','door_mass','handle_mass','door_max_angle','handle_max_angle']},
    'asset_sha256':hashlib.sha256((gen/'dextouch-door.usda').read_bytes()).hexdigest(),
    'geometry':'Closed SDF meshes for frame, leaf and concave lever; exact author assets unavailable'},indent=2)+'\n')
print('Built door with two passive joints, closed frame/panel/lever SDF meshes and two observation profiles.')
