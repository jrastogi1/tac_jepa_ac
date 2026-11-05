"""Validate sourced geometry and adapter contracts independently of Isaac Sim."""
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import numpy as np
import torch
from jepa_tactile.layout import XelaLayout
from jepa_tactile.adapter import MagneticCalibration, TactileHistory, assemble_patches, tactile_force_xyz

layout = XelaLayout()
normals = []
for p in layout.patches:
    r = p.rotations_body
    assert np.allclose(r.transpose(0,2,1) @ r, np.eye(3), atol=1e-12)
    assert np.allclose(np.linalg.det(r), 1)
    assert np.unique(p.positions_body, axis=0).shape[0] == p.stop-p.start
    assert p.body in {"palm_link", *[f"link_{i}" for i in range(16)]}
    if "aftc" in p.name:
        assert np.unique(np.round(r[:,:,2],6), axis=0).shape[0] > 10
    normals.extend(r[:,:,2])
assert len(normals) == 368
torch.manual_seed(3)
patch_data = {p.name: torch.full((2,p.stop-p.start,3), float(i)) for i,p in reversed(list(enumerate(layout.patches)))}
ordered = assemble_patches(layout, patch_data)
for i,p in enumerate(layout.patches):
    assert (ordered[:,p.start:p.stop] == i).all()
assert torch.equal(tactile_force_xyz(torch.tensor([[3.]]),torch.tensor([[[1.,2.]]])),torch.tensor([[[1.,2.,3.]]]))
history = TactileHistory(2)
for t in range(10):
    window, ready = history.push(torch.full((2,368,3),float(t)),t*.01)
assert ready.all() and torch.equal(window[0,:,0,0],torch.arange(10.))
history.reset([0])
window, ready = history.push(torch.ones(2,368,3)*10,.1)
assert not ready[0] and ready[1] and history.count[0] == 1
assert torch.equal(window[1,:,0,0],torch.arange(1.,11.))
try:
    history.push(ordered,.115)
    raise AssertionError("Accepted a mistimed sample")
except ValueError:
    pass
try:
    MagneticCalibration()(ordered)
    raise AssertionError("Uncalibrated magnetic conversion must fail")
except RuntimeError:
    pass
force = torch.randn(30,368,3)
matrix, bias = torch.randn(368,3,3), torch.randn(368,3)
target = torch.einsum("sni,nij->snj",force,matrix)+bias
cal = MagneticCalibration.fit(force[:20],target[:20])
error = (cal(force[20:])-target[20:]).abs().max().item()
assert error < 3e-6, error
try:
    MagneticCalibration.fit(force*0,target)
    raise AssertionError("Rank-deficient calibration must fail")
except ValueError:
    pass
(root/"configs/xela-layout.json").write_text(json.dumps(layout.manifest(),indent=2)+"\n")
(root/"assets/generated").mkdir(parents=True,exist_ok=True)
layout.portable_urdf(root/"assets/generated/xela-allegro.urdf")
report = {
    "patches":18,"taxels":368,"layout_source":"Pinned xela.xacro hardware IDs and ahrcpcpn.urdf",
    "curved_taxel_normals":True,"patch_order_verified":True,"history_reset_verified":True,
    "synthetic_calibration_heldout_max_error":error,"measured_calibration_available":False,
    "pretrain_grid_is_physical_geometry":False,
}
(root/"logs/xela-unit-validation.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))
