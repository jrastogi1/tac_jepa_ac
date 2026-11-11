"""Check every imported visual mesh against the source CAD in its body frame."""
import json
import argparse
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--render-only",action="store_true")
args=parser.parse_args()
sys.path.insert(0,str(root))
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from pxr import Usd,UsdGeom
from jepa_tactile.layout import XelaLayout, SOURCE, origin
from jepa_tactile.compat import remove_prefix

layout=XelaLayout()
source=layout.urdf
portable=ET.parse(root/"assets/generated/xela-allegro.urdf").getroot()
stage=Usd.Stage.Open(str(root/"assets/generated/xela-hand-render.usd"))
if args.render_only:
    from jepa_tactile.usd_scene import render_only
    render_only(stage)
    stage.Export(str(root/"assets/generated/xela-hand-display.usd"))
cache=UsdGeom.XformCache()
meshes=[p for p in stage.Traverse(Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh)]
expected={"visual":[],"collision":[]}; errors={"visual":[],"collision":[]}; missing=[]

def check_mesh(src_link, src_element, dst_element, body_prim, mount, role):
    src_mesh=src_element.find("geometry/mesh");dst_mesh=dst_element.find("geometry/mesh")
    if src_mesh is None: return
    key=Path(dst_mesh.get("filename")).stem
    expected[role].append(key)
    branch="/visuals/" if role=="visual" else "/collisions/"
    found=[p for p in meshes if "/"+key+"/" in str(p.GetPath()) and branch in str(p.GetPath())]
    if len(found)!=1:
        missing.append({"role":role,"link":src_link.get("name"),"key":key,"matches":len(found)})
        return
    actual=np.asarray(UsdGeom.Mesh(found[0]).GetPointsAttr().Get(),dtype=float)
    transform=np.array(cache.ComputeRelativeTransform(found[0],body_prim)[0]).T
    actual=actual@transform[:3,:3].T+transform[:3,3]
    cad_path=SOURCE/"assets/xela"/remove_prefix(src_mesh.get("filename"),"package://xela_models/")
    cad=trimesh.load(cad_path,process=False)
    ref=np.asarray(cad.vertices)*np.fromstring(src_mesh.get("scale","1 1 1"),sep=" ")
    transform=mount@origin(src_element.find("origin"))
    ref=ref@transform[:3,:3].T+transform[:3,3]
    error=max(cKDTree(ref).query(actual)[0].max(),cKDTree(actual).query(ref)[0].max())
    errors[role].append(float(error))

for src_link,dst_link in zip([l for l in source.findall("link") if l.get("name")!="world"],portable.findall("link")):
    expected_name=src_link.get("name")
    if expected_name[0].isdigit(): expected_name="xela_"+expected_name
    assert expected_name==dst_link.get("name")
    body=src_link.get("name");mount=np.eye(4)
    while body!="palm_link" and layout.joints[body].get("type")=="fixed":
        joint=layout.joints[body];mount=origin(joint.find("origin"))@mount
        body=joint.find("parent").get("link")
    bodies=[p for p in stage.Traverse() if p.GetName()==body and str(p.GetPath()).startswith("/World/Hand/")]
    assert len(bodies)==1,(body,[str(b.GetPath()) for b in bodies])
    for role in ("visual","collision"):
        for src_element,dst_element in zip(src_link.findall(role),dst_link.findall(role)):
            check_mesh(src_link,src_element,dst_element,bodies[0],mount,role)
all_errors=errors["visual"]+errors["collision"]
report={"expected_meshes":{k:len(v) for k,v in expected.items()},
        "checked_meshes":{k:len(v) for k,v in errors.items()},
        "missing_or_duplicated":missing,"max_mesh_vertex_error_m":max(all_errors,default=0.)}
(root/"logs/xela-mesh-audit.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))
assert not missing,missing
assert all(len(errors[k])==len(expected[k]) for k in expected)
assert max(all_errors)<2e-6,max(all_errors)
