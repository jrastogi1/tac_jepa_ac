"""Reconstruct the video valve: rounded cross, vertical spindle and white cube.

No convex hull fills the gaps between spokes. Both bodies are closed SDF meshes.
Geometry/dynamics are inferred; the task thresholds/ranges are published.
"""
import argparse,hashlib,json,sys
from dataclasses import replace
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics,Sdf,Gf
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from jepa_tactile.valve import ValveConfig
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path)
args=p.parse_args();cfg=ValveConfig.load(args.config) if args.config else ValveConfig();cfg.validate()
gen=root/'assets/generated';gen.mkdir(exist_ok=True)


def triangulate(poly):
    p=np.asarray(poly);remaining=list(range(len(p)));tri=[]
    def cross(a,b):return a[0]*b[1]-a[1]*b[0]
    while len(remaining)>3:
        for k,i in enumerate(remaining):
            a,b,c=remaining[k-1],i,remaining[(k+1)%len(remaining)]
            if cross(p[b]-p[a],p[c]-p[b])<=1e-12:continue
            if any(min(cross(p[b]-p[a],p[j]-p[a]),cross(p[c]-p[b],p[j]-p[b]),
                       cross(p[a]-p[c],p[j]-p[c]))>=-1e-12 for j in remaining if j not in (a,b,c)):continue
            tri.append([a,b,c]);remaining.pop(k);break
        else:raise ValueError('Cannot triangulate valve profile')
    return np.array(tri+[remaining])


def cross_outline(radius):
    points=[];length=cfg.handle_axis_half_length
    for k in range(4):
        a=k*np.pi/2;direction=np.array([np.cos(a),np.sin(a)])
        for theta in np.linspace(a-np.pi/2,a+np.pi/2,17):
            points.append(length*direction+radius*np.array([np.cos(theta),np.sin(theta)]))
        # Re-entrant corner preserves the empty grasp region between lobes.
        points.append(radius*np.array([np.cos(a)-np.sin(a),np.sin(a)+np.cos(a)]))
    return np.array(points)


def handle_mesh():
    radius=cfg.handle_radius;zs=np.linspace(-radius*.998,radius*.998,21)
    rings=[cross_outline(np.sqrt(radius**2-z*z))for z in zs];n=len(rings[0])
    v=np.array([[x,y,z]for z,ring in zip(zs,rings)for x,y in ring]);f=[]
    f.extend(triangulate(rings[0])[:,::-1]);f.extend(triangulate(rings[-1])+(len(rings)-1)*n)
    for k in range(len(rings)-1):
        for i in range(n):
            a=k*n+i;b=k*n+(i+1)%n;c=b+n;d=a+n
            f.extend([[a,b,c],[a,c,d]])
    return v,np.array(f)


def mount_mesh():
    theta=np.linspace(0,2*np.pi,33)[:-1];xy=np.stack([np.cos(theta),np.sin(theta)],axis=-1)
    square=xy*(cfg.pedestal_width/2/np.abs(xy).max(axis=1))[:,None]
    circle=xy*cfg.stem_radius;n=len(theta)
    rings=[(square,0.),(square,cfg.pedestal_height),(circle,cfg.pedestal_height),
           (circle,cfg.pedestal_height+cfg.stem_height)]
    v=[[x,y,z]for ring,z in rings for x,y in ring];f=[]
    for k in range(3):
        for i in range(n):
            a=k*n+i;b=k*n+(i+1)%n;c=b+n;d=a+n;f.extend([[a,b,c],[a,c,d]])
    v.extend([[0,0,0],[0,0,rings[-1][1]]])
    for i in range(n):
        j=(i+1)%n;f.extend([[4*n,j,i],[4*n+1,3*n+i,3*n+j]])
    return np.array(v),np.array(f)


def mesh(stage,path,v,f,color):
    edges=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1)
    assert (np.unique(edges,axis=0,return_counts=True)[1]==2).all(),'Non-manifold mesh'
    assert np.einsum('ij,ij->i',v[f[:,0]],np.cross(v[f[:,1]],v[f[:,2]])).sum()>0,'Inward mesh'
    m=UsdGeom.Mesh.Define(stage,path);m.CreatePointsAttr([Gf.Vec3f(*x)for x in v])
    m.CreateFaceVertexCountsAttr([3]*len(f));m.CreateFaceVertexIndicesAttr(f.ravel().tolist())
    m.CreateSubdivisionSchemeAttr('none');m.CreateDisplayColorAttr([color])
    UsdPhysics.CollisionAPI.Apply(m.GetPrim());UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr('sdf')
    m.GetPrim().AddAppliedSchema('PhysxSDFMeshCollisionAPI')
    m.GetPrim().CreateAttribute('physxSDFMeshCollision:sdfResolution',Sdf.ValueTypeNames.Int).Set(256)


s=Usd.Stage.CreateNew(str(gen/'dextouch-valve.usda'));r=UsdGeom.Xform.Define(s,'/Valve').GetPrim();s.SetDefaultPrim(r)
UsdGeom.SetStageMetersPerUnit(s,1.);UsdGeom.SetStageUpAxis(s,'Z');UsdPhysics.ArticulationRootAPI.Apply(r)
r.AddAppliedSchema('PhysxArticulationAPI');r.CreateAttribute('physxArticulation:enabledSelfCollisions',Sdf.ValueTypeNames.Bool).Set(False)
for name,z,mass in [('Mount',0.,25.),('Handle',cfg.valve_height,cfg.valve_mass)]:
    body=UsdGeom.Xform.Define(s,'/Valve/'+name);body.AddTranslateOp().Set(Gf.Vec3d(0,0,z))
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim());UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(mass)
v,f=mount_mesh();mesh(s,'/Valve/Mount/geometry',v,f,(.85,.85,.85))
v,f=handle_mesh();mesh(s,'/Valve/Handle/geometry',v,f,(.65,.65,.65))
anchor=UsdPhysics.FixedJoint.Define(s,'/Valve/anchor');anchor.CreateBody1Rel().SetTargets(['/Valve/Mount'])
j=UsdPhysics.RevoluteJoint.Define(s,'/Valve/valve_joint');j.CreateBody0Rel().SetTargets(['/Valve/Mount'])
j.CreateBody1Rel().SetTargets(['/Valve/Handle']);j.CreateAxisAttr('Z')
j.CreateLocalPos0Attr(Gf.Vec3f(0,0,cfg.valve_height));j.CreateLocalPos1Attr(Gf.Vec3f(0))
# Continuous joint: initial yaw is not a hard stop; turns can cross +/-pi.
j.CreateLowerLimitAttr(float('-inf'));j.CreateUpperLimitAttr(float('inf'))
d=UsdPhysics.DriveAPI.Apply(j.GetPrim(),'angular');d.CreateTypeAttr('force')
d.CreateStiffnessAttr(0.);d.CreateDampingAttr(cfg.valve_damping);d.CreateMaxForceAttr(5.)
s.GetRootLayer().Save()
for mode in ('xela','dextouch'):replace(cfg,observation_mode=mode).save(root/f'configs/valve-{mode}.json')
keys=['pedestal_width','pedestal_height','stem_height','stem_radius','handle_axis_half_length','handle_radius','valve_mass']
report={'paper':'https://arxiv.org/html/2401.12496v2',
    'video':'https://lee-kangwon.github.io/dextouch/videos/training_rotating.mp4',
    'published':{'success_clockwise_degrees':135,'random_half_ranges_m':[.30,.30],
                 'initial_yaw_rad':[-float(np.pi),float(np.pi)],'robot_actions':22,'control_hz':10},
    'reference_visuals':['Rounded cross handle','Vertical spindle','White cube','Grounded arm and checker floor'],
    'inferred':['Dimensions/masses/friction/damping','Continuous joint with zero restoring stiffness',
                'Initial robot pose','Reward weights/timeout',
                'Mount translates with handle; initial yaw assigned to spindle joint'],
    'asset_parameters':{k:getattr(cfg,k)for k in keys},
    'asset_sha256':hashlib.sha256((gen/'dextouch-valve.usda').read_bytes()).hexdigest()}
(root/'configs/valve-provenance.json').write_text(json.dumps(report,indent=2)+'\n')
print('Built rounded cross valve, continuous passive spindle, closed SDF mount and two observation profiles.')
