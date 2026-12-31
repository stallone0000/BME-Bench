#!/bin/bash
set -eu
cd /workspace
cat > standalone.py <<'PY'
"""Independent batch export on arrays rest, K, frames. No edits to the engine."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.interpolate import RBFInterpolator


def reconstruct(rest, K, frames):
    out, maps = [], []
    x = np.zeros(6)
    for tracks in frames:
        rim = np.any((rest[:,:2]==rest[:,:2].min(0))|(rest[:,:2]==rest[:,:2].max(0)),axis=1)
        ok = rim & (tracks[:,3]>0)
        def err(p):
            q = (rest[ok]-p[3:])@Rotation.from_rotvec(p[:3]).as_matrix()
            return (K[:2]*q[:,:2]/q[:,2,None]+K[2:4]-tracks[ok,:2]).ravel()
        x = least_squares(err,x,loss='soft_l1',f_scale=.4).x
        T = np.eye(4)
        T[:3,:3] = Rotation.from_rotvec(x[:3]).as_matrix()
        T[:3,3] = x[3:]
        visible = tracks[:,2]>0
        z = tracks[visible,2:3]
        p = np.c_[(tracks[visible,:2]-K[2:4])/K[:2]*z,z]@T[:3,:3].T+x[3:]
        d = p-rest[visible]
        keep = np.linalg.norm(d,axis=1)<6
        interp = RBFInterpolator(rest[visible][keep,:2],d,smoothing=12.)
        out.append(T)
        maps.append(rest+interp(rest[:,:2]))
    return out,maps


if __name__=='__main__':
    import smoke
    T,P = reconstruct(smoke.p,smoke.s.tracker.K,[smoke.tracks])
    np.savez('trajectory.npz',pose=T,surface=P)
PY
python3 standalone.py
