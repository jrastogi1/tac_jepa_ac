"""Force-frame, hardware-order, history and optional magnetic-calibration adapter."""
import torch


def tactile_force_xyz(normal, shear):
    """TacSL components are signed [Fx,Fy,Fz] in each taxel's local frame."""
    if normal.shape != shear.shape[:-1] or shear.shape[-1] != 2:
        raise ValueError("Expected normal [...,N] and shear [...,N,2]")
    if not torch.isfinite(normal).all() or not torch.isfinite(shear).all():
        raise ValueError("Nonfinite tactile force")
    return torch.cat((shear, normal.unsqueeze(-1)), dim=-1)


def assemble_patches(layout, patch_forces):
    expected = {p.name for p in layout.patches}
    if set(patch_forces) != expected:
        raise ValueError(f"Patch mismatch: missing={expected-set(patch_forces)}, extra={set(patch_forces)-expected}")
    arrays = []
    for p in layout.patches:
        value = patch_forces[p.name]
        if value.ndim != 3 or value.shape[1:] != (p.stop-p.start, 3):
            raise ValueError(f"Bad shape for {p.name}: {value.shape}")
        if not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite force for {p.name}")
        arrays.append(value)
    return torch.cat(arrays, dim=1)


class TactileHistory:
    """A causal 100 Hz history. No padding or windows crossing episode resets."""
    def __init__(self, batch_size, device="cpu", frames=10, hz=100):
        self.values = torch.zeros(batch_size, frames, 368, 3, device=device)
        self.count = torch.zeros(batch_size, dtype=torch.long, device=device)
        self.frames = frames
        self.dt = 1.0 / hz
        self.last_time = None

    def reset(self, env_ids):
        self.values[env_ids] = 0
        self.count[env_ids] = 0

    def push(self, sample, timestamp):
        if sample.shape != self.values[:, 0].shape or not torch.isfinite(sample).all():
            raise ValueError("Expected finite [B,368,3] sample")
        if self.last_time is not None and abs(timestamp-self.last_time-self.dt) > 1e-6:
            raise ValueError("Samples must be on the configured 100 Hz grid")
        self.values = torch.roll(self.values, -1, dims=1)
        self.values[:, -1] = sample
        self.count = torch.clamp(self.count+1, max=self.frames)
        self.last_time = float(timestamp)
        return self.values.clone(), self.count == self.frames


class MagneticCalibration:
    """Per-taxel affine response fitted to paired forces and magnetic residuals.

    No calibration is synthesized from the encoder's normalization statistics.
    Raw ADC outlier filtering/baseline subtraction must occur before fitting.
    """
    def __init__(self, matrix=None, bias=None):
        if (matrix is None) != (bias is None):
            raise ValueError("Provide both calibration matrix and bias")
        if matrix is not None:
            if matrix.shape != (368,3,3) or bias.shape != (368,3):
                raise ValueError("Expected matrix [368,3,3] and bias [368,3]")
            if not torch.isfinite(matrix).all() or not torch.isfinite(bias).all():
                raise ValueError("Nonfinite calibration parameters")
        self.matrix, self.bias = matrix, bias

    def __call__(self, force):
        if self.matrix is None:
            raise RuntimeError("No measured force-to-magnetic calibration: encoder conversion is unavailable")
        if force.ndim < 2 or force.shape[-2:] != (368,3) or not torch.isfinite(force).all():
            raise ValueError("Expected finite [...,368,3] forces")
        matrix = self.matrix.to(force)
        bias = self.bias.to(force)
        return torch.einsum("...ni,nij->...nj", force, matrix) + bias

    @classmethod
    def fit(cls, force, magnetic_residual):
        if force.ndim != 3 or force.shape != magnetic_residual.shape or force.shape[1:] != (368,3):
            raise ValueError("Expected paired [samples,368,3] arrays")
        if not torch.isfinite(force).all() or not torch.isfinite(magnetic_residual).all():
            raise ValueError("Calibration samples must be finite")
        x = torch.cat([force.double(), torch.ones_like(force[..., :1])], dim=-1).transpose(0,1)
        y = magnetic_residual.double().transpose(0,1)
        if (torch.linalg.matrix_rank(x) < 4).any():
            raise ValueError("Calibration must excite all three axes of every taxel")
        coeff = torch.linalg.lstsq(x, y).solution
        return cls(coeff[:, :3].float(), coeff[:, 3].float())
