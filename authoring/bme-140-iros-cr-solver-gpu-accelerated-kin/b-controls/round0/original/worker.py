"""Run the public API only. All scores computed by the parent from commands."""
import sys
import os
from pathlib import Path
import numpy as np

sys.path.insert(0, os.getcwd())
from arm.tdcr_robot import TDCRRobot
from arm.traj_optimizer import TrajOptimizer


def emit(arr, shape, stream):
    if not isinstance(arr, np.ndarray) or arr.dtype != np.float64 or arr.shape != shape:
        raise ValueError(f'expected float64 array of shape {shape}')
    if not np.isfinite(arr).all():
        raise ValueError('nonfinite result')
    stream.write(arr.tobytes(order='C'))


with open('results.bin','wb') as stream:
    for path in sorted(Path('.').glob('input*.npz')):
        with np.load(path,allow_pickle=False) as pack:
            c = dict(pack)
        for v in c.values():
            v.flags.writeable = False
        n = len(c['position'])
        shape = (n,4,2)
        x = TrajOptimizer(dict(c)).optimize_tip_traj_follow()
        emit(x, shape, stream)
        q = TDCRRobot.respond(x,c)
        emit(q, c['bias'].shape, stream)
        probe = np.linspace(c['start'],c['goal'],n)
        emit(TDCRRobot.respond(probe,c), c['bias'].shape, stream)
        emit(TDCRRobot.calculate_tendon_lengths(x), (n,4,3), stream)
        poses = TDCRRobot.forward_kinematics(q)
        emit(poses[...,:3,3], (3,n,37,3), stream)
        emit(poses[...,-1,:3,:3], (3,n,3,3), stream)
