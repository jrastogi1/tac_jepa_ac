"""Record registry digest and compressed size before pulling Isaac Sim."""
import json
import argparse
from pathlib import Path
import urllib.request

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--version", default="5.1.0")
args = parser.parse_args()
token_url = "https://nvcr.io/proxy_auth?service=registry&scope=repository:nvidia/isaac-sim:pull"
with urllib.request.urlopen(token_url, timeout=60) as response:
    credentials = json.load(response)
request = urllib.request.Request(
    f"https://nvcr.io/v2/nvidia/isaac-sim/manifests/{args.version}",
    headers={
        "Authorization": "Bearer " + credentials["token"],
        "Accept": "application/vnd.docker.distribution.manifest.v2+json, application/vnd.oci.image.manifest.v1+json",
    },
)
with urllib.request.urlopen(request, timeout=60) as response:
    digest = response.headers.get("Docker-Content-Digest")
    manifest = json.load(response)
if "layers" not in manifest:
    raise RuntimeError("Expected a single-platform manifest; inspect platform selection before pulling")
report = {
    "image": f"nvcr.io/nvidia/isaac-sim:{args.version}",
    "digest": digest,
    "compressed_bytes": sum(layer["size"] for layer in manifest["layers"]),
    "layers": len(manifest["layers"]),
    "note": "Extraction, SIF output, caches, and working data need additional storage.",
}
name = "simulator-image.json" if args.version == "5.1.0" else f"simulator-image-{args.version}.json"
(root / "logs" / name).write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
