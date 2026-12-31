"""Pristine, tamper-proof replay geometry (independent re-implementation of the
upstream constant-curvature routines and controller interpolation).

Conventions (CONTRACT.md): bends in rad, Clarke = 3*bend (mm), offset 3 mm,
section length 62.5 mm, 17 samples per section, tip_at_origin=False.
"""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

SEG_LEN = 62.5
OFFSET = 3.0
NSAMP = 17


def seg_transform(length, cx, cy, offset=OFFSET):
    theta = np.sqrt(cx ** 2 + cy ** 2) / offset
    T = np.eye(4)
    if np.isclose(theta, 0.0):
        T[2, 3] = length
        return T
    phi = np.arctan2(cy, cx)
    ct, st = np.cos(theta), np.sin(theta)
    cp, sp = np.cos(phi), np.sin(phi)
    T[:3, :3] = [[cp * cp * (ct - 1) + 1, sp * cp * (ct - 1), cp * st],
                 [sp * cp * (ct - 1), cp * cp * (1 - ct) + ct, sp * st],
                 [-cp * st, -sp * st, ct]]
    T[:3, 3] = [cp * (1 - ct) * length / theta,
                sp * (1 - ct) * length / theta,
                length * st / theta]
    return np.nan_to_num(T)


def local_fk(bends):
    """bends (6,) rad -> (tip 4x4 in base frame, 51 raw shape points (51,3))."""
    clarke = 3.0 * np.asarray(bends, dtype=np.float64)
    cur = np.eye(4)
    pts = []
    for i in range(3):
        cx, cy = clarke[2 * i], clarke[2 * i + 1]
        for j in range(NSAMP):
            t = j / (NSAMP - 1)
            pts.append((cur @ seg_transform(SEG_LEN * t, cx * t, cy * t))[:3, 3])
        cur = cur @ seg_transform(SEG_LEN, cx, cy)
    return cur, np.array(pts)


def body49(raw):
    """Drop the last sample of the first two sections -> 49 points base->tip."""
    keep = [k for k in range(3 * NSAMP) if k not in (NSAMP - 1, 2 * NSAMP - 1)]
    return raw[keep]


def expand(path, bends, rotations):
    """Return Q (M,6), tip poses (M,4,4), base poses (M,4,4) on the motor clock."""
    path = np.asarray(path, float)
    bends = np.asarray(bends, float)
    N = len(path)
    knots = np.tile(np.eye(4), (N, 1, 1))
    knots[:, :3, :3] = rotations
    knots[:, :3, 3] = path
    poses = []
    alphas = np.linspace(0, 1, 5)[1:-1]
    for a, b in zip(knots, knots[1:]):
        poses.append(a)
        sl = Slerp([0, 1], Rotation.concatenate([Rotation.from_matrix(a[:3, :3]),
                                                 Rotation.from_matrix(b[:3, :3])]))
        for al in alphas:
            T = np.eye(4)
            T[:3, :3] = sl(al).as_matrix()
            T[:3, 3] = (1 - al) * a[:3, 3] + al * b[:3, 3]
            poses.append(T)
    poses.append(knots[-1])
    poses = np.array(poses)
    M = len(poses)
    sparse = np.arange(N) * 4
    Q = np.stack([np.interp(np.arange(M), sparse, c) for c in bends.T], axis=1)
    bases = np.tile(np.eye(4), (M, 1, 1))
    for k in range(M):
        tipT, _ = local_fk(Q[k])
        bases[k] = poses[k] @ np.linalg.inv(tipT)
    return Q, poses, bases


def interp_bends(bends, M):
    N = len(bends)
    sparse = np.arange(N) * 4
    return np.stack([np.interp(np.arange(M), sparse, c) for c in np.asarray(bends, float).T], axis=1)


def world_state(base, bends):
    tipT, raw = local_fk(bends)
    pts = body49(raw) @ base[:3, :3].T + base[:3, 3]
    return base @ tipT, pts
