"""Spherical anatomical lead coordinates (theta: frontal plane, phi: horizontal plane) for 8-lead ECG."""

import numpy as np

# Physical spherical coordinates (theta_deg, phi_deg) for non-redundant 8-lead ECG:
# Order: I, II, V1, V2, V3, V4, V5, V6
LEAD_SPHERICAL_ANGLES_DEG = np.array(
    [
        [0.0, 0.0],     # I
        [60.0, 0.0],    # II
        [0.0, 115.0],   # V1
        [0.0, 90.0],    # V2
        [0.0, 75.0],    # V3
        [0.0, 60.0],    # V4
        [0.0, 30.0],    # V5
        [0.0, 0.0],     # V6
    ],
    dtype=np.float64,
)


def get_lead_angles_rad():
    """Return physical lead angles (8, 2) in radians."""
    return LEAD_SPHERICAL_ANGLES_DEG * (np.pi / 180.0)


def compute_lead_spherical_encoding(num_freqs=4):
    """Compute multi-frequency Fourier positional features (8, 4 * num_freqs) from spherical lead angles."""
    angles = get_lead_angles_rad()
    theta = angles[:, 0:1]
    phi = angles[:, 1:2]
    blocks = []
    for i in range(int(num_freqs)):
        freq = float(2 ** i)
        blocks.extend(
            [
                np.sin(freq * theta),
                np.cos(freq * theta),
                np.sin(freq * phi),
                np.cos(freq * phi),
            ]
        )
    return np.concatenate(blocks, axis=-1)
