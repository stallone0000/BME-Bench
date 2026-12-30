"""Fixed two-resolution inference interface."""
import numpy as np
from model.geometry import rest_mesh, lift
from model.networks import CineWarper
from model.mesh_operations import MeshOperations


def checked(value, shape):
    if not isinstance(value, np.ndarray) or value.dtype.kind != 'f' or value.shape != shape:
        raise ValueError(f'expected a floating array shaped {shape}')
    result = np.array(value, dtype=np.float64, copy=True, order='C')
    if not np.isfinite(result).all():
        raise ValueError('nonfinite output')
    return result


def run(data):
    _, labels, low, high, edges, _ = rest_mesh()
    x = data['xyz']
    n = len(x) - len(edges)
    phase = data['phase']
    u = CineWarper().forward(x[:n].copy(), low, labels[:n].copy(), phase,
                             data['quality'], data['basis'], data['period'])
    u = checked(u, phase.shape)
    initial = lift(u, edges)
    correction = MeshOperations().refine(x, high, labels, initial.copy(), data['normal'],
                                          data['distance'], data['weight'], data['slab'])
    return u, initial + checked(correction, initial.shape)
