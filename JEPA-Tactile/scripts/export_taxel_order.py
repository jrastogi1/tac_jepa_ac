"""Export upstream sensor ordering without importing training dependencies."""
import ast
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
source = root / "external/tactile-jepa/tactile_ssl/data/xela/utils.py"
tree = ast.parse(source.read_text())
order = None
for node in tree.body:
    if isinstance(node, ast.Assign) and any(
        isinstance(target, ast.Name) and target.id == "XELA_FLATTEN_ORDER"
        for target in node.targets
    ):
        order = ast.literal_eval(node.value)
        break
if order is None or sum(order.values()) != 368:
    raise RuntimeError("Expected upstream Xela layout with 368 taxels")
offset = 0
patches = []
for link, count in order.items():
    patches.append({"sensor_link": link, "start": offset, "stop": offset + count, "taxels": count})
    offset += count
report = {
    "input_axes": ["batch", "time", "taxel", "magnetic_channel"],
    "history_frames": 10,
    "sample_hz": 100,
    "taxels": offset,
    "channels": 3,
    "patches": patches,
    "source": "external/tactile-jepa/tactile_ssl/data/xela/utils.py:XELA_FLATTEN_ORDER",
    "note": "Ordering only. Geometry, local frames, and force-to-magnetic calibration remain to be validated.",
}
dest = root / "configs/xela-taxel-order.json"
dest.write_text(json.dumps(report, indent=2) + "\n")
print(f"Exported {len(patches)} patches / {offset} taxels to {dest}")
