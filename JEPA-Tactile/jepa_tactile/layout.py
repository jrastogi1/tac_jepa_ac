"""Xela geometry from the pinned hardware description, in hardware taxel order.

Physical xacro positions are distinct from the approximate grid used by the
pretraining code for topology. Curved fingertips must retain individual normals.
"""
import ast
from dataclasses import dataclass
import hashlib
import re
import shutil
from pathlib import Path
import xml.etree.ElementTree as ET
from .compat import remove_prefix, remove_suffix

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "external/tactile-jepa"
URDF = SOURCE / "assets/xela/urdf/ahrcpcpn.urdf"
XACRO = SOURCE / "assets/xela/urdf/xela.xacro"


def arithmetic(text):
    """Only numeric arithmetic is needed for the checked-in taxel definitions."""
    text = remove_suffix(remove_prefix(text, "${"), "}")
    node = ast.parse(text, mode="eval")
    allowed = (ast.Expression, ast.Constant, ast.BinOp, ast.UnaryOp,
               ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub, ast.UAdd)
    if any(not isinstance(n, allowed) for n in ast.walk(node)):
        raise ValueError(f"Non-numeric expression: {text}")
    return float(eval(compile(node, "<taxel-coordinate>", "eval"), {"__builtins__": {}}))


def origin(element):
    t = np.eye(4)
    if element is not None:
        t[:3, 3] = np.fromstring(element.get("xyz", "0 0 0"), sep=" ")
        t[:3, :3] = Rotation.from_euler("xyz", np.fromstring(element.get("rpy", "0 0 0"), sep=" ")).as_matrix()
    return t


def upstream_order_and_grid():
    tree = ast.parse((SOURCE / "tactile_ssl/data/xela/utils.py").read_text())
    order = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == "XELA_FLATTEN_ORDER" for t in n.targets))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_sensor_grid")
    namespace = {"np": np}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "<upstream-grid>", "exec"), namespace)
    return order, namespace["get_sensor_grid"]


@dataclass
class Patch:
    name: str
    body: str
    start: int
    stop: int
    taxel_ids: list
    positions_body: np.ndarray
    rotations_body: np.ndarray
    physical_positions_patch: np.ndarray
    pretrain_positions_patch: np.ndarray
    body_from_patch: np.ndarray


class XelaLayout:
    def __init__(self):
        self.urdf = ET.parse(URDF).getroot()
        self.joints = {j.find("child").get("link"): j for j in self.urdf.findall("joint")}
        self.joint_names = [f"joint_{i}" for i in range(16)]
        order, grid = upstream_order_and_grid()
        macro_root = ET.parse(XACRO).getroot()
        ns = "{http://www.ros.org/wiki/xacro}"
        macros = {m.get("name"): m for m in macro_root.findall(ns + "macro")}
        self.patches = []
        offset = 0
        for name, count in order.items():
            macro_name = "sensoraftc" if "aftc" in name else "sensor4x4" if "4x4" in name else "sensor4x6"
            definitions = list(macros[macro_name].iter(ns + "taxel"))
            definitions.sort(key=lambda n: int(re.search(r"_(\d+)$", n.get("sequence")).group(1)))
            ids = [int(re.search(r"_(\d+)$", n.get("sequence")).group(1)) for n in definitions]
            if ids != list(range(1, count + 1)):
                raise ValueError(f"Invalid taxel numbering for {name}: {ids}")
            xyz = np.array([[arithmetic(n.get(k, "0")) for k in ("x", "y", "z")] for n in definitions])
            rpy = np.array([[arithmetic(n.get(k, "0")) for k in ("rx", "ry", "rz")] for n in definitions])
            rotations = Rotation.from_euler("xyz", rpy, degrees=True).as_matrix()
            body = name
            transform = np.eye(4)
            while body != "palm_link" and self.joints[body].get("type") == "fixed":
                joint = self.joints[body]
                transform = origin(joint.find("origin")) @ transform
                body = joint.find("parent").get("link")
            xx, yy, depth = grid(name)
            topology_grid = np.column_stack([xx.ravel(), yy.ravel(), np.full(count, depth)])
            self.patches.append(Patch(
                name, body, offset, offset + count, ids,
                xyz @ transform[:3, :3].T + transform[:3, 3],
                transform[:3, :3][None] @ rotations,
                xyz, topology_grid, transform,
            ))
            offset += count
        if offset != 368 or len(self.patches) != 18:
            raise ValueError("Expected 18 patches and 368 taxels")

    def fk(self, q):
        q = dict(zip(self.joint_names, np.asarray(q))) if not isinstance(q, dict) else q
        result = {"world": np.eye(4)}
        remaining = dict(self.joints)
        while remaining:
            progress = False
            for child, joint in list(remaining.items()):
                parent = joint.find("parent").get("link")
                if parent not in result:
                    continue
                t = origin(joint.find("origin"))
                if joint.get("type") != "fixed":
                    axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                    t[:3, :3] = t[:3, :3] @ Rotation.from_rotvec(axis * q[joint.get("name")]).as_matrix()
                result[child] = result[parent] @ t
                del remaining[child]
                progress = True
            if not progress:
                raise ValueError("Disconnected URDF graph")
        return result

    def manifest(self):
        meshes = {SOURCE / "assets/xela" / remove_prefix(m.get("filename"), "package://xela_models/")
                  for m in self.urdf.iter("mesh")}
        return {
            "units": "metres", "rotation_convention": "column vectors, body_from_taxel; local +Z outward",
            "taxels": 368, "patches": [{
                "name": p.name, "body": p.body, "start": p.start, "stop": p.stop,
                "hardware_taxel_ids": p.taxel_ids,
                "positions_body_m": p.positions_body.tolist(),
                "rotations_body_from_taxel": p.rotations_body.tolist(),
                "physical_positions_patch_m": p.physical_positions_patch.tolist(),
                "pretrain_approximate_grid_patch_m": p.pretrain_positions_patch.tolist(),
            } for p in self.patches],
            "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (URDF, XACRO)},
            "source_mesh_sha256": {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(meshes)},
            "usd_fixed_link_aliases": {link.get("name"):"xela_"+link.get("name")
                for link in self.urdf.findall("link") if link.get("name")[0].isdigit()},
            "validation_scope": "Pinned upstream hardware description; physical hardware metrology and force-to-magnetic calibration unavailable",
        }

    def portable_urdf(self, destination):
        """Resolve mesh package paths without changing any kinematics or geometry."""
        tree = ET.parse(URDF)
        # Remove only the identity world mount. The native importer cannot split
        # its visual layer for an empty world link; palm_link is the physical root.
        robot = tree.getroot()
        mount = next(j for j in robot.findall("joint") if j.find("child").get("link") == "palm_link")
        if mount.get("type") != "fixed" or not np.allclose(origin(mount.find("origin")),np.eye(4)):
            raise ValueError("Expected identity fixed world mount")
        robot.remove(mount)
        robot.remove(next(link for link in robot.findall("link") if link.get("name") == "world"))
        # The importer replaces a leading digit with '_': 0aftc, 1aftc, 2aftc,
        # and 3aftc would all collapse to the same fixed-link identifier.
        aliases = {link.get("name"): "xela_" + link.get("name")
                   for link in robot.findall("link") if link.get("name")[0].isdigit()}
        for link in robot.findall("link"):
            link.set("name", aliases.get(link.get("name"),link.get("name")))
        for joint in robot.findall("joint"):
            if joint.get("name")[0].isdigit(): joint.set("name","xela_"+joint.get("name"))
            for endpoint in (joint.find("parent"),joint.find("child")):
                endpoint.set("link",aliases.get(endpoint.get("link"),endpoint.get("link")))
        copied = {}
        for mesh_index, mesh in enumerate(tree.getroot().iter("mesh")):
            name = mesh.get("filename")
            path = SOURCE / "assets/xela" / remove_prefix(name, "package://xela_models/")
            if not path.is_file():
                raise FileNotFoundError(path)
            # Importer 2.4.30 uses mesh basenames as USD prim names; leading
            # digits (4x4/4x6) are invalid. Copy bytes under safe names only.
            mesh_dir = Path(destination).parent / "meshes"
            mesh_dir.mkdir(exist_ok=True)
            # Give each CAD occurrence an unambiguous, USD-safe audit key.
            safe = mesh_dir / (f"xela_{mesh_index}_" + re.sub(r"[^A-Za-z0-9_]", "_", path.stem) + path.suffix.lower())
            digest = hashlib.sha256(path.read_bytes()).digest()
            if safe in copied and copied[safe] != digest:
                raise ValueError(f"Mesh alias collision: {path}")
            copied[safe] = digest
            if not safe.exists() or hashlib.sha256(safe.read_bytes()).digest()!=digest:
                shutil.copyfile(path,safe)
            mesh.set("filename", str(safe))
        tree.write(destination, encoding="utf-8", xml_declaration=True)
