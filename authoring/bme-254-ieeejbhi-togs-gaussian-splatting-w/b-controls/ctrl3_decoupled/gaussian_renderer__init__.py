#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
import numpy as np
import math


def opacity_at(pc, view_time):
    opacity = pc.get_opacity
    time_opacity = pc.get_time_opacity
    view_time2 = view_time * (time_opacity.shape[1] - 1)
    x2 = math.ceil(view_time2)
    x1 = int(view_time2)
    y1 = time_opacity[:, x1]
    y2 = time_opacity[:, x2]
    offset = y1 + (view_time2 - x1) * (y2 - y1)
    opacity = opacity + offset[:, None]
    return opacity[:, 0]


def project(pc, cameras, side):
    """Calibrated pinhole projection. Return centers and covariance terms."""
    W = cameras[:, :3, :3]
    t = pc.get_xyz @ W.transpose(0, 2, 1) + cameras[:, None, :3, 3]
    ratio = t[..., :2] / t[..., 2:]
    mag = cameras[:, None, 3, :1] / t[..., 2:]
    uv = (side - 1) / 2 + ratio * cameras[:, None, 3, :1]
    J = np.empty((*ratio.shape, 3))
    J[..., :2] = np.eye(2)
    J[..., 2] = -ratio
    T = (mag[..., None] * J) @ W[:, None]
    def push(s):
        return T @ pc.get_covariance(np.array(s)) @ T.swapaxes(-1, -2)
    return uv, push([1, 0, 0]) + .3 * np.eye(2), push([0, 1, 1])


def prepare(scan, uv, axial, radial):
    """Decoupled naive acquisition state: precompute linear footprints at R=1, D=0."""
    F, H, W = scan["image"].shape
    K = scan["knots"].shape[0]
    times = scan["time"]
    W_t = np.zeros((F, K), dtype=np.float64)
    for f, t in enumerate(times):
        v = float(t) * (K - 1)
        x1 = int(v)
        x2 = math.ceil(v)
        frac = v - x1
        if x1 == x2:
            W_t[f, x1] = 1.0
        else:
            W_t[f, x1] = 1.0 - frac
            W_t[f, x2] = frac
    return {
        "uv": np.asarray(uv, dtype=np.float64),
        "cov1": np.asarray(axial, dtype=np.float64) + np.asarray(radial, dtype=np.float64),
        "W_t": W_t,
        "H": H,
    }
