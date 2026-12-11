"""Check the student input path with historical and fully blind masking."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from benchmarks.tactile_lewam.data import Replay
from benchmarks.tactile_lewam.flow_imitation import RUNTIME
from benchmarks.tactile_lewam.train import STUDENT_MASK, model_for
from benchmarks.tactile_pusht.source import save_json


def main(root, output):
    native = root / "pusht-lewam-curriculum"
    model = model_for(SimpleNamespace(root=root, runtime=RUNTIME),
                      native / "checkpoints/integration/multimodal/step-2000.pt").eval()
    replay = Replay(root / "replay", model, "train", True)
    replay.set_cache("visual", native / "teacher_cache/visual")
    replay.set_cache("teacher", native / "teacher_cache/multimodal")
    for seed in (42, 123, 456):
        torch.manual_seed(seed)
        first = torch.rand(16, device="cuda")
        torch.manual_seed(seed)
        torch.testing.assert_close(first, torch.rand(16, device="cuda"), rtol=0, atol=0)
    visible = []
    with torch.no_grad():
        for spatial, drop in STUDENT_MASK:
            probe = replay.batch(16, 123, spatial, drop)
            visible.append(int(probe["visible"].sum()))
        with patch.object(model, "visual", side_effect=AssertionError("blind student invoked visual encoder")):
            blind = replay.batch(16, 123, 1., 1.)
            assert blind["visual"] is None and not blind["visible"].any()
            assert blind["actions"].shape[-1] == 2 and torch.isfinite(blind["actions"]).all()
            assert torch.isfinite(model(blind)[0])
    assert visible[0] == 16 and visible[-1] == 0 and 0 < visible[3] < 16
    save_json(output / "mask-check.json", {"visible_samples_by_stage": visible,
              "peak_gpu_bytes": torch.cuda.max_memory_allocated()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    main(args.root, args.output)
