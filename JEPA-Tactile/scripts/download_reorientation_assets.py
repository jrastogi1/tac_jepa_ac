"""Cache the pinned NVIDIA Allegro robot used by Isaac Lab 2.3.2."""
import hashlib,json,re,urllib.parse,urllib.request
from pathlib import Path
from pxr import Usd,Sdf
ROOT=Path(__file__).resolve().parents[1]
BASE='https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/'
pending=['Robots/WonikRobotics/AllegroHand/allegro_hand_instanceable.usd'];seen=set();manifest={}
while pending:
 relative=pending.pop()
 if relative in seen:continue
 seen.add(relative);path=ROOT/'assets/vendor/isaac'/relative;path.parent.mkdir(parents=True,exist_ok=True)
 url=BASE+urllib.parse.quote(relative,safe='/')
 if not path.exists():
  print('Downloading',relative,flush=True)
  with urllib.request.urlopen(url,timeout=90) as r:data=r.read(150000001)
  if len(data)>150000000:raise ValueError('Unexpected asset size')
  path.write_bytes(data)
 manifest[relative]=dict(url=url,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size)
 if path.suffix.lower() in ('.usd','.usda','.usdc'):
  layer=Sdf.Layer.FindOrOpen(str(path))
  for ref in re.findall(r'@([^@]+)@',layer.ExportToString()):
   if ref.startswith('mdl:') or ref.endswith('.mdl'):continue
   resolved=urllib.parse.urljoin(url,ref)
   if not resolved.startswith(BASE):raise ValueError('Unexpected dependency '+resolved)
   pending.append(urllib.parse.unquote(resolved[len(BASE):]))
(ROOT/'configs/reorientation-assets.json').write_text(json.dumps(dict(source=BASE,assets=manifest),indent=2)+'\n')
print('Cached',len(manifest),'assets')
