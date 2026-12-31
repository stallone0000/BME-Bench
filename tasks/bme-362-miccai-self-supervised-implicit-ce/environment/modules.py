from typing import Sequence
import torch
import torch.nn as nn


class PoolBank(nn.Module):
    def __init__(
        self,
        dim: int,
        center_ranges: Sequence[tuple],
        gamma_ranges: Sequence[tuple],
        amplitude_ranges: Sequence[tuple],
        clip: bool = True,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.dim = dim
        self.clip = clip
        if len(center_ranges) != len(gamma_ranges):
            raise ValueError("center_ranges and gamma_ranges must have the same length.")
        if not all(isinstance(r, Sequence) and len(r) == 2 for r in gamma_ranges):
            raise ValueError("gamma_ranges must be a sequence of (min, max) tuples.")
        if dim % len(gamma_ranges) != 0:
            raise ValueError("dim must be divisible by the number of gamma_ranges.")

        self.centers = center_ranges
        self.gamma_ranges = gamma_ranges
        self.amplitude_ranges = amplitude_ranges
        self.num_segments = len(center_ranges)
        self.segment_len = dim // self.num_segments

        if all(isinstance(c, (int, float)) for c in center_ranges):
            self.mu = torch.tensor(
                [c for c in center_ranges for _ in range(self.segment_len)],
                dtype=dtype,
                device=device,
            )
        elif all(isinstance(c, Sequence) and len(c) == 2 for c in center_ranges):
            self.mu = nn.Parameter(
                torch.stack(
                    [
                        torch.linspace(
                            center_ranges[i][0],
                            center_ranges[i][1],
                            int(dim // len(center_ranges)),
                            dtype=dtype,
                            device=device,
                        )
                        for i in range(len(center_ranges))
                    ],
                    dim=1,
                ).view(-1)
            )
        else:
            raise ValueError("center_ranges must contain scalars or (min, max) tuples.")

        self.gamma = nn.Parameter(
            torch.stack(
                [
                    torch.linspace(
                        gamma_ranges[i][0],
                        gamma_ranges[i][1],
                        self.segment_len,
                        dtype=dtype,
                        device=device,
                    )
                    for i in range(self.num_segments)
                ],
                dim=1,
            ).view(-1)
        )

        if amplitude_ranges is not None:
            if len(amplitude_ranges) != self.num_segments:
                raise ValueError("amplitude_ranges length must match center_ranges.")
            self.amplitude = nn.Parameter(
                torch.stack(
                    [
                        torch.linspace(
                            amplitude_ranges[i][0],
                            amplitude_ranges[i][1],
                            self.segment_len,
                            dtype=dtype,
                            device=device,
                        )
                        for i in range(self.num_segments)
                    ],
                    dim=1,
                ).view(-1)
            )
        else:
            self.amplitude = None

    def clip_params(self):
        with torch.no_grad():
            for segment in range(self.num_segments):
                start = segment * self.segment_len
                end = start + self.segment_len
                gamma_min, gamma_max = self.gamma_ranges[segment]
                self.gamma[start:end].clamp_(gamma_min, gamma_max)
                if self.amplitude is not None and self.amplitude_ranges is not None:
                    amp_min, amp_max = self.amplitude_ranges[segment]
                    self.amplitude[start:end].clamp_(amp_min, amp_max)
                center = self.centers[segment]
                if isinstance(center, tuple):
                    self.mu[start:end].clamp_(center[0], center[1])

    def forward(self, ppm_coords: torch.Tensor):
        lorentz_values = 1 / (1 + ((ppm_coords - self.mu) / self.gamma) ** 2)
        if self.amplitude is not None:
            lorentz_values = self.amplitude * lorentz_values
        return lorentz_values


    @classmethod
    def spatial(cls, tissue, calibration):
        """Broadcast physical parameter fields over a query axis, retaining gradients."""
        bank = cls(4, [0.] * 4, [(1., 1.)] * 4, None)
        del bank.gamma
        bank.mu = tissue[..., 4:5] + torch.cat([tissue.new_zeros(1), calibration[:, 0]])
        bank.gamma = torch.cat([tissue[..., 5:6], calibration[:, 1].expand_as(tissue[..., 1:4])], -1) / 2
        bank.amplitude = tissue[..., :4]
        return bank


def spectrum(tissue, offsets, calibration):
    bank = PoolBank.spatial(tissue, calibration)
    return 1 - bank(offsets[:, None, None, None]).sum(-1)


def acquire(z, m0, poses):
    from interpolate import nd_linear_interp
    grid = torch.stack(torch.meshgrid(*(torch.arange(n, dtype=z.dtype)
                                      for n in m0.shape), indexing="ij"), -1)
    return torch.stack([nd_linear_interp(frame * m0, grid - pose)
                        for frame, pose in zip(z, poses)])
