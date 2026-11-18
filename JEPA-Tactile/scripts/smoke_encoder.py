"""Validate checkpoint loading and tensor plumbing, not sensor calibration."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external/tactile-jepa"))
os.environ.setdefault("XFORMERS_DISABLED", "1")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from safetensors.torch import load_file

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--device", default="cpu")
args = parser.parse_args()
torch.set_num_threads(4)
torch.manual_seed(0)
checkpoint = ROOT / "checkpoints/tactile-jepa-xela/pretrain"
state = load_file(str(checkpoint / "encoder.safetensors"))
config = OmegaConf.load(checkpoint / "training_config.yaml")
encoder_config = OmegaConf.to_container(config.algorithm.encoder, resolve=True)
# The snapshot has null dataset statistics. The released weights retain them.
encoder_config["normalization"] = {
    "mean": state["xela_mean"].tolist(),
    "std": state["xela_std"].tolist(),
}
encoder = instantiate(OmegaConf.create(encoder_config))
encoder.load_state_dict(state, strict=True)
encoder.requires_grad_(False).eval().to(args.device)
mean = encoder.xela_mean.to(args.device)
std = encoder.xela_std.to(args.device)
assert torch.isfinite(std).all() and (std > 0).all(), "Invalid checkpoint normalization"
# Synthetic baseline-subtracted magnetic-domain values; these are not forces.
x = mean + 0.1 * std * torch.randn(2, 10, 368, 3, device=args.device)
with torch.inference_mode():
    tokens = encoder.forward_features(x)["x_norm_patchtokens"]
    repeated = encoder.forward_features(x)["x_norm_patchtokens"]
assert tokens.shape[:2] == (2, 368), tokens.shape
assert torch.isfinite(tokens).all()
assert torch.allclose(tokens, repeated), "Frozen eval encoder must be deterministic"
assert not torch.allclose(tokens[0], tokens[1]), "Different inputs produced identical outputs"
report = {
    "device": args.device,
    "torch": torch.__version__,
    "input_shape": list(x.shape),
    "output_shape": list(tokens.shape),
    "parameters": sum(p.numel() for p in encoder.parameters()),
    "normalization_mean": mean.tolist(),
    "normalization_std": std.tolist(),
    "strict_load": True,
    "finite": True,
    "deterministic": True,
    "scope": "Synthetic tensor smoke test only; real-data and force-to-magnetic calibration pending",
}
(ROOT / "logs").mkdir(exist_ok=True)
(ROOT / "logs/encoder-smoke.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
