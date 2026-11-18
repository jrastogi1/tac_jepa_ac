"""Cache just the NVIDIA UR5e and one YCB object, with dependency hashes."""
import hashlib
import json
from pathlib import Path
import re
import urllib.parse
import urllib.request
import argparse
from pxr import Usd, UsdGeom, Sdf

root = Path(__file__).resolve().parents[1]
base = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/"
destination = root / "assets/vendor/isaac"
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--reference-set",action="store_true",help="Also cache the 12 confidently identified non-cup objects in Fig. 3")
args=parser.parse_args()
pending = ["Robots/UniversalRobots/ur5e/ur5e.usd",
           "Props/YCB/Axis_Aligned_Physics/005_tomato_soup_can.usd"]
if args.reference_set:
    names=["002_master_chef_can","004_sugar_box","005_tomato_soup_can","006_mustard_bottle",
           "007_tuna_fish_can","008_pudding_box","010_potted_meat_can","019_pitcher_base",
           "021_bleach_cleanser","025_mug","036_wood_block","061_foam_brick"]
    pending += [f"Props/YCB/Axis_Aligned/{name}.usd" for name in names]
seen = set()
manifest = {}
while pending:
    relative = pending.pop()
    if relative in seen:
        continue
    seen.add(relative)
    path = destination / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    url = base + urllib.parse.quote(relative, safe="/")
    if not path.exists():
        print("Downloading", relative, flush=True)
        with urllib.request.urlopen(url, timeout=90) as response:
            payload = response.read(150_000_001)
        if len(payload) > 150_000_000:
            raise RuntimeError("Unexpected large asset: " + relative)
        path.write_bytes(payload)
    manifest[relative] = {"url": url, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                          "bytes": path.stat().st_size}
    if path.suffix.lower() in (".usd", ".usda", ".usdc"):
        layer = Sdf.Layer.FindOrOpen(str(path))
        if layer is None:
            raise RuntimeError("Cannot read asset " + relative)
        for reference in re.findall(r"@([^@]+)@", layer.ExportToString()):
            # Exclude unused gripper variant and built-in MDL libraries.
            if "Robotiq" in reference or reference.startswith("mdl:") or reference.endswith(".mdl"):
                continue
            resolved = urllib.parse.urljoin(url, reference)
            if not resolved.startswith(base):
                raise ValueError("Unexpected external dependency: " + resolved)
            pending.append(urllib.parse.unquote(resolved[len(base):]))
(root / "configs/manipulation-assets.json").write_text(json.dumps({
    "source": base, "assets": manifest,
    "note": "Original NVIDIA assets; consult upstream asset licenses before redistribution. Unused Robotiq variant omitted."
}, indent=2) + "\n")
print(f"Cached {len(manifest)} files ({sum(x['bytes'] for x in manifest.values())/1e6:.1f} MB)")
