"""Prepare isolated mass-frame alternatives from exported reference properties."""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--reference',type=Path,required=True)
p.add_argument('--baseline',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
reference=json.loads(a.reference.read_text())
baseline=json.loads(a.baseline.with_name('manifest.json').read_text())
for kind in ['principal-axes','com-only','resolved-mass','body-frame-inertia']:
 out=a.output/kind;out.mkdir(parents=True,exist_ok=False)
 robot=ET.fromstring(a.baseline.read_text())
 for link in robot.findall('link'):
  index=reference['body_names'].index(link.get('name'))
  inertial=link.find('inertial');origin=inertial.find('origin');tensor=inertial.find('inertia')
  if kind in ['com-only','resolved-mass','body-frame-inertia']:
   origin.set('xyz',' '.join(map(str,reference['hand']['get_coms'][index][:3])))
  if kind in ['principal-axes','resolved-mass']:
   origin.set('rpy',' '.join(map(str,Rotation.from_quat(reference['hand']['get_coms'][index][3:]).as_euler('xyz'))))
  if kind=='body-frame-inertia':
   origin.set('rpy','0 0 0');I=np.array(reference['hand']['get_inertias'][index]).reshape(3,3)
   for key,value in zip(['ixx','iyy','izz','ixy','ixz','iyz'],[I[0,0],I[1,1],I[2,2],I[0,1],I[0,2],I[1,2]]):tensor.set(key,str(value))
 ET.ElementTree(robot).write(out/'allegro.urdf',encoding='utf-8',xml_declaration=True)
 metadata=dict(baseline,experimental_variant=kind,
   reference_runtime_properties_sha256=hashlib.sha256(a.reference.read_bytes()).hexdigest(),
   baseline_urdf_sha256=hashlib.sha256(a.baseline.read_bytes()).hexdigest(),
   prepared_urdf_sha256=hashlib.sha256((out/'allegro.urdf').read_bytes()).hexdigest())
 metadata['description']='Isolated diagnostic alternative; resolved runtime properties are in the experiment runtime-properties.json, which supersedes inherited baseline body metadata.'
 (out/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
