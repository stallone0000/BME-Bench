"""Fixed two-stage leaflet acquisition interface."""
import numpy as np
from surface_mesh_analysis import registration as reg


def track(md, faces, uv, candidates, covariance, ids, anchors, cloud):
    data = (md, faces, uv, candidates, covariance, ids, anchors)
    initial, state = reg.initialize(*data)
    check(md, initial)
    radius = np.ptp(md[:,0])/21
    patches, ownership = reg.Registration(initial, cloud, radius).patches()
    final = reg.refine(*data, initial, state, patches, ownership)
    check(md, final)
    return initial, final


def check(md, x):
    if (type(x) is not np.ndarray or x.dtype != np.float64 or x.shape != md.shape
            or not np.isfinite(x).all() or abs(x).max() > 100):
        raise ValueError("Expected bounded finite float64 vertices")
