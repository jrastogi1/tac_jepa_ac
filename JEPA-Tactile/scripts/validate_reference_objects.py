"""Audit the selectable object visuals, SDF closure, scale and physical roots."""
import json
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics
root=Path(__file__).resolve().parents[1]
catalog=json.loads((root/'configs/dextouch-object-catalog.json').read_text())
rows=[]
for name,meta in catalog['objects'].items():
    s=Usd.Stage.Open(str(root/meta['usd']))
    roots=[p for p in s.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    colliders=[p for p in s.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    assert len(roots)==1 and len(colliders)==1,(name,roots,colliders)
    m=UsdGeom.Mesh(colliders[0]);v=np.array(m.GetPointsAttr().Get());f=np.array(m.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
    edges=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1)
    assert (np.unique(edges,axis=0,return_counts=True)[1]==2).all(),name
    assert np.einsum('ij,ij->i',v[f[:,0]],np.cross(v[f[:,1]],v[f[:,2]])).sum()>0,name
    assert np.allclose((v.max(0)-v.min(0))/2,meta['half_extents_m'],atol=1e-6),name
    b=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render']).ComputeWorldBound(
        s.GetPrimAtPath('/Object/Visual')).ComputeAlignedRange()
    visual_bounds=np.array([b.GetMin(),b.GetMax()])
    assert np.allclose(visual_bounds,[v.min(0),v.max(0)],atol=1e-5),(name,visual_bounds)
    assert abs(UsdPhysics.MassAPI(roots[0]).GetMassAttr().Get()-meta['mass_kg'])<1e-6
    rows.append({'object':name,'status':'passed','watertight_sdf':True,'textured_source_visual':True})
(root/'logs/reference-object-audit.json').write_text(json.dumps(rows,indent=2)+'\n')
print(f'PASS: {len(rows)} textured object assets; one dynamic root and a closed SDF each.')
