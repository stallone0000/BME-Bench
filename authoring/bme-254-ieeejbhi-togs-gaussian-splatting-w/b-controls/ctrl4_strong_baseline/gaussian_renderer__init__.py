#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
import ctypes
import math
import os
import subprocess
import tempfile
import numpy as np


_LIB_CACHE = None


def _get_lib():
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "strong_kernel.cpp")
    so_path = os.path.join(tempfile.gettempdir(), f"strong_baseline_v2_{os.getpid()}.so")
    subprocess.run(
        ["g++", "-O3", "-shared", "-fPIC", "-std=c++17", src, "-o", so_path],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    lib = ctypes.CDLL(so_path)
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_ip = ctypes.POINTER(ctypes.c_int64)
    lib.eval_huber_fg.argtypes = [
        c_dp, c_dp, c_dp, c_dp, c_ip, c_dp, c_dp, c_dp, c_dp,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double,
        c_dp, c_dp, c_dp, c_dp,
    ]
    lib.eval_huber_fg.restype = ctypes.c_double
    _LIB_CACHE = lib
    return lib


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
    """Prepare acquisition arrays and interpolation matrix for strong baseline."""
    F, H, _ = scan["image"].shape
    K = scan["knots"].shape[0]
    W_t = np.zeros((F, K), dtype=np.float64)
    for f, t in enumerate(scan["time"]):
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
        "lib": _get_lib(),
        "uv": np.ascontiguousarray(uv, dtype=np.float64),
        "axial": np.ascontiguousarray(axial, dtype=np.float64),
        "radial": np.ascontiguousarray(radial, dtype=np.float64),
        "W_t": W_t,
        "H": int(H),
    }
