import numpy as np
from renderer import lift
import tracking
import mapping


def reconstruct(depth, rgb, K, prior):
    arrays = [lift(d, c, K) for d, c in zip(depth, rgb)]
    args = tuple(np.stack(a) for a in zip(*arrays)) + (K,)
    poses, state = tracking.track(*args, prior)
    if not isinstance(poses, np.ndarray) or poses.dtype.kind != "f" or poses.shape != prior.shape or not np.isfinite(poses).all():
        raise ValueError("Expected finite floating trajectory")
    result = mapping.update(*args, poses, state)
    if not isinstance(result, tuple) or len(result) != 3:
        raise TypeError('Expected (poses, depth, rgb)')
    packet = []
    for a, shape in zip(result, [prior.shape, depth.shape[1:], rgb.shape[1:]]):
        if not isinstance(a, np.ndarray) or a.shape != shape or a.dtype.kind != 'f':
            raise ValueError(f'Expected floating array of shape {shape}')
        packet.append(a.astype(np.float64))
    return tuple(packet)
