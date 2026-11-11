"""Separate buried hardware taxel anchors from convex-CAD contact query points."""
import json
from pathlib import Path
import sys
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from jepa_tactile.layout import XelaLayout,SOURCE,origin
from jepa_tactile.compat import remove_prefix
layout=XelaLayout();patches={}
for p in layout.patches:
    link=next(v for v in layout.urdf.findall('link') if v.get('name')==p.name)
    collision=link.find('collision'); mesh=collision.find('geometry/mesh')
    source=SOURCE/'assets/xela'/remove_prefix(mesh.get('filename'),'package://xela_models/')
    raw=trimesh.load(source,process=False)
    vertices=raw.vertices*np.fromstring(mesh.get('scale','1 1 1'),sep=' ')
    t=p.body_from_patch@origin(collision.find('origin'))
    vertices=vertices@t[:3,:3].T+t[:3,3]
    hull=ConvexHull(vertices);a,b=hull.equations[:,:3],hull.equations[:,3]
    offsets=[]
    for point,r in zip(p.positions_body,p.rotations_body):
        assert (a@point+b).max()<2e-5,('Anchor outside its source collider',p.name)
        direction=a@r[:,2];limits=-(a@point+b)
        distance=float((limits[direction>1e-7]/direction[direction>1e-7]).min())
        assert -2e-5<=distance<=.005,(p.name,distance)
        offsets.append(max(0.,distance))
    surface=p.positions_body+p.rotations_body[:,:,2]*np.array(offsets)[:,None]
    residual=surface@a.T+b
    assert np.abs(residual.max(axis=1)).max()<2e-5
    patches[p.name]={'offsets_m':offsets,'surface_positions_body_m':surface.tolist()}
report={'method':'Outward normal intersection with each source patch convex collision hull',
        'hardware_anchors_unchanged':True,'calibration':'Geometric projection only; no measured force/magnetic calibration',
        'source_sha256':layout.manifest()['source_sha256'],
        'mesh_sha256':layout.manifest()['source_mesh_sha256'],'patches':patches}
(root/'configs/xela-contact-surfaces.json').write_text(json.dumps(report,indent=2)+'\n')
print('Projected',sum(len(p['offsets_m'])for p in patches.values()),'contact points; source anchors unchanged.')
