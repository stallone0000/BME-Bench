from types import SimpleNamespace
import numpy as np
import consistency
import inheritance


def run(raw):
    bits, changes, marker = inheritance.marker_table(raw)
    panel = SimpleNamespace(**vars(raw), bits=bits, changes=changes, marker=marker)
    evidence = consistency.measure(panel, *consistency.residuals(raw))
    origin, interval, event = inheritance.infer(panel, evidence)
    t,n,_ = marker.shape
    result = []
    for a, shape in zip((origin,interval,event), [(t,n,2),(t,n,2),(t,n,13)]):
        a = np.asarray(a, dtype=np.float64)
        if a.shape != shape or not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
            raise ValueError(f"Expected finite probabilities of shape {shape}")
        result.append(a)
    origin,interval,event = result
    if np.max(np.abs(event.sum(axis=-1)-1)) > 1e-7:
        raise ValueError("Event probabilities must sum to one")
    if interval[0].any():
        raise ValueError("No interval at chromosome start")
    if np.any(event[~raw.valid,0] != 1) or np.any(event[~raw.valid,1:] != 0):
        raise ValueError("An uncallable trio must be masked")
    lo = np.abs(np.diff(origin,axis=0))
    hi = 1 - np.abs(origin[:-1]+origin[1:]-1)
    if np.any(interval[1:] < lo-1e-7) or np.any(interval[1:] > hi+1e-7):
        raise ValueError("Incompatible crossover and inheritance probabilities")
    return tuple(result)
