import numpy as np
from standalone_front import measure
from phantom import H, SCALE


def reconstruct(trace, cal, study):
    y, d = measure(trace, cal)
    a = H.T[None, None]/d.transpose(0, 2, 1)[:, :, None]**2
    result = np.zeros((len(y), 5, 5))
    result[:, :4] = np.linalg.solve(a@H+np.eye(5)*.01,
        a@(y/SCALE[:4]).transpose(0, 2, 1)[..., None])[..., 0]
    return result
