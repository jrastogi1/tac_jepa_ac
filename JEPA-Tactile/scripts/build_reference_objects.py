"""Build selectable textured YCB objects identified in DexTouch Fig. 3.

The three nesting cup IDs cannot be established from the figure. They are
explicitly unresolved rather than silently replaced with guessed shapes.
"""
from pathlib import Path
import sys
import json
import os
import numpy as np
from scipy.spatial import ConvexHull
from pxr import Usd,UsdGeom,UsdPhysics,Sdf,Gf
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from jepa_tactile.manipulation import GraspTransportConfig
objects={"002_master_chef_can":.414,"004_sugar_box":.514,"005_tomato_soup_can":.349,
         "006_mustard_bottle":.603,"007_tuna_fish_can":.171,"008_pudding_box":.187,
         "010_potted_meat_can":.370,"019_pitcher_base":.178,"021_bleach_cleanser":1.131,
         "025_mug":.118,"036_wood_block":.729,"061_foam_brick":.028}
catalog={}
for name,mass in objects.items():
    src=root/f"assets/vendor/isaac/Props/YCB/Axis_Aligned/{name}.usd"
    if not src.exists(): raise FileNotFoundError(f"Run download_manipulation_assets.py --reference-set: {src}")
    stage=Usd.Stage.Open(str(src)); cache=UsdGeom.XformCache()
    meshes=[p for p in stage.Traverse(Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh)]
    if len(meshes)!=1: raise ValueError((name,len(meshes)))
    mesh=UsdGeom.Mesh(meshes[0]);t=np.array(cache.GetLocalToWorldTransform(mesh.GetPrim())).T
    points=np.array(mesh.GetPointsAttr().Get())@t[:3,:3].T+t[:3,3]
    # These Isaac axis-aligned scans use Y for the displayed upright direction.
    rotation=np.array([[1,0,0],[0,0,-1],[0,1,0]])
    points=points@rotation.T
    center=(points.min(0)+points.max(0))/2;points-=center
    hull=ConvexHull(points);faces=hull.simplices.copy()
    normal=np.cross(points[faces[:,1]]-points[faces[:,0]],points[faces[:,2]]-points[faces[:,0]])
    flip=np.einsum('ij,ij->i',normal,hull.equations[:,:3])<0
    faces[flip]=faces[flip][:,[0,2,1]]
    ids=np.unique(faces);lookup=np.full(len(points),-1);lookup[ids]=np.arange(len(ids));faces=lookup[faces]
    dst=root/f"assets/generated/ycb-{name}.usda"
    s=Usd.Stage.CreateNew(str(dst)); obj=UsdGeom.Xform.Define(s,"/Object").GetPrim();s.SetDefaultPrim(obj)
    UsdGeom.SetStageMetersPerUnit(s,1.);UsdGeom.SetStageUpAxis(s,UsdGeom.Tokens.z)
    UsdPhysics.RigidBodyAPI.Apply(obj);UsdPhysics.MassAPI.Apply(obj).CreateMassAttr(mass)
    visual=UsdGeom.Xform.Define(s,"/Object/Visual")
    xf=np.eye(4);xf[:3,:3]=rotation;xf[:3,3]=-center
    visual.AddTransformOp().Set(Gf.Matrix4d(xf.T.tolist()))
    source=UsdGeom.Xform.Define(s,"/Object/Visual/Source").GetPrim()
    source.GetReferences().AddReference(os.path.relpath(src,dst.parent))
    for p in list(Usd.PrimRange(source,Usd.TraverseInstanceProxies())):
        for api in (UsdPhysics.RigidBodyAPI,UsdPhysics.CollisionAPI,UsdPhysics.MeshCollisionAPI,UsdPhysics.MassAPI):
            if p.HasAPI(api): p.RemoveAPI(api)
    shape=UsdGeom.Mesh.Define(s,"/Object/geometry")
    shape.CreatePointsAttr([Gf.Vec3f(*p) for p in points[ids]])
    shape.CreateFaceVertexCountsAttr([3]*len(faces));shape.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
    shape.CreateSubdivisionSchemeAttr('none');shape.CreateVisibilityAttr('invisible')
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr('sdf')
    shape.GetPrim().AddAppliedSchema('PhysxSDFMeshCollisionAPI')
    shape.GetPrim().CreateAttribute('physxSDFMeshCollision:sdfResolution',Sdf.ValueTypeNames.Int).Set(128)
    s.GetRootLayer().Save()
    data={'id':name,'mass_kg':mass,'half_extents_m':((points.max(0)-points.min(0))/2).tolist(),
          'usd':str(dst.relative_to(root)),'source':str(src.relative_to(root)),
          'identification':'Visual identification from DexTouch Fig. 3; author IDs unconfirmed',
          'collision':'Watertight convex hull; cup/handle recesses not modeled',
          'orientation':'Source Y mapped to world Z; inferred upright convention'}
    catalog[name]=data
    (root/f'assets/generated/ycb-{name}.json').write_text(json.dumps(data,indent=2)+'\n')
    cfg=GraspTransportConfig(object_id=name,object_mass=mass)
    cfg.save(root/f'configs/grasp-{name}.json')
(root/'configs/dextouch-object-catalog.json').write_text(json.dumps({
    'objects':catalog,'unresolved':['Three nesting cup identities/geometry from Fig. 3'],
    'mass_source':'https://personalrobotics.cs.washington.edu/publications/calli2015ycb.pdf'},indent=2)+'\n')
print(f'Built {len(catalog)} selectable textured objects; three cup IDs remain unresolved.')
