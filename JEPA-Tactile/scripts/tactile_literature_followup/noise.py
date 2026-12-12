"""World-frame SO(3) corruption for the relative-quaternion controller."""
import math

import torch
from torch.nn.functional import normalize


class OrientationNoise:
    """Maintain independent bias, OU state and delayed measurements per lane."""

    def __init__(self, calibration, rng, max_delay=4, dt=1 / 30):
        if max_delay < 0 or dt <= 0:
            raise ValueError('Invalid latency buffer or control period')
        self.rng = rng
        self.dt = dt
        self.buffer = calibration.unsqueeze(0).repeat(max_delay + 1, 1, 1)
        self.cursor = 0
        self.ou = calibration.new_zeros((len(calibration), 3))
        self.bias_axis = normalize(self.draw(), dim=-1)

    def draw(self):
        return torch.randn(self.ou.shape, dtype=self.ou.dtype,
                           device=self.ou.device, generator=self.rng)

    def step(self, orientation, calibration, reset, *, iid_deg=0., bias_deg=0.,
             ou_deg=0., correlation_s=.5, delay=0):
        """Apply fixed-angle bias, Gaussian/OU RMS angles, then left-compose."""
        if not 0 <= delay < len(self.buffer) or correlation_s <= 0:
            raise ValueError('Invalid latency or OU correlation time')
        self.buffer[:, reset] = calibration[reset]
        self.buffer[self.cursor] = torch.where(reset[:, None], calibration, orientation)
        measured = self.buffer[(self.cursor - delay) % len(self.buffer)]
        self.cursor = (self.cursor + 1) % len(self.buffer)

        self.bias_axis = torch.where(reset[:, None], normalize(self.draw(), dim=-1), self.bias_axis)
        alpha = math.exp(-self.dt / correlation_s)
        old = self.ou * alpha + math.sqrt(1 - alpha ** 2) * self.draw()
        self.ou = torch.where(reset[:, None], self.draw(), old)
        # A three-dimensional standard Gaussian has RMS norm sqrt(3).
        epsilon = (math.radians(bias_deg) * self.bias_axis
                   + math.radians(ou_deg) / math.sqrt(3) * self.ou
                   + math.radians(iid_deg) / math.sqrt(3) * self.draw())
        size = epsilon.norm(dim=-1, keepdim=True)
        scalar = torch.cos(size / 2)
        vector = .5 * torch.sinc(size / (2 * math.pi)) * epsilon
        real, imag = measured[:, :1], measured[:, 1:]
        return torch.cat((scalar * real - (vector * imag).sum(-1, keepdim=True),
                          scalar * imag + real * vector + torch.linalg.cross(vector, imag)), dim=-1)
