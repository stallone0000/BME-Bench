"""Apache-2.0. Modified for arrays of triangles and a phase stack."""

from typing import List
import numpy as np
import register_to_atlas as solver
from registration_stats import get_1d_mahalanobis_distance


def metric_tensor(nodes: np.ndarray) -> np.ndarray:
    """
    Calculate the metric tensor for a given set of nodes.

    Parameters
    ----------
    nodes : np.ndarray
        Array of shape (..., 3, 3) representing the coordinates of the nodes.

    Returns
    -------
    g : np.ndarray
        Array of shape (..., 3, 3) representing the metric tensor.

    """
    e = 1e-9
    g_1 = nodes[..., 1, :] - nodes[..., 0, :]
    g_2 = nodes[..., 2, :] - nodes[..., 0, :]

    g_3 = np.cross(g_1, g_2)
    g_3n = np.linalg.norm(g_3, axis=-1, keepdims=True)
    g_3n = np.maximum(g_3n, e)
    g_3 /= g_3n

    v = np.stack((g_1, g_2, g_3), axis=-2)
    g = v @ v.swapaxes(-1, -2)

    return g


def local_cartesian(nodes: np.ndarray) -> np.ndarray:
    """
    Calculate the local Cartesian coordinate system for a given set of nodes.

    Parameters
    ----------
    nodes : np.ndarray
        Array of shape (..., 3, 3) representing the coordinates of the nodes.

    Returns
    -------
    es : np.ndarray
        Array of shape (..., 3, 3) representing the local Cartesian coordinate system.

    """
    e1 = nodes[..., 1, :] - nodes[..., 0, :]
    e1 /= np.linalg.norm(e1, axis=-1, keepdims=True)

    v = nodes[..., 2, :] - nodes[..., 0, :]
    e2 = v - np.sum(v * e1, axis=-1, keepdims=True) * e1
    e2 /= np.linalg.norm(e2, axis=-1, keepdims=True)

    e3 = np.cross(e1, e2)
    e3 /= np.linalg.norm(e3, axis=-1, keepdims=True)

    es = np.stack((e1, e2, e3), axis=-2)

    return es


def scale_points(points: np.ndarray, scale: List[float]) -> np.ndarray:
    """
    Scale the given points by the specified scale factors.

    Parameters
    ----------
    points : np.ndarray
        The input array of points to be scaled.
    scale : List[float]
        The list of scale factors to apply to each dimension of the points.

    Returns
    -------
    scaled_points : np.ndarray
        The array of scaled points.

    """
    scaled_points = []
    for i in range(len(points)):
        new_points = []
        for d in range(len(points[i])):
            new_points.append(points[i][d] * scale[d])
        scaled_points.append(new_points)

    scaled_points = np.asarray(scaled_points)
    return scaled_points


def deform_points(
    points: np.ndarray, dvf: np.ndarray, scale: List[float]
) -> np.ndarray:
    """
    Deform the given points using the specified displacement vector field and
    scale factors (physical space).

    Parameters
    ----------
    points : np.ndarray
        The input array of points to be deformed.
    dvf : np.ndarray
        The displacement vector field (DVF) representing the deformation to be
        applied to the points.
    scale : List[float]
        The list of scale factors to apply to each dimension of the points.

    Returns
    -------
    deformed_points : np.ndarray
        The array of deformed points.

    """
    deformed_points = []
    for i in range(len(points)):
        new_points = []
        for d in range(len(points[i])):
            new_points.append(points[i][d] + (dvf[i][d] * scale[d]))
        deformed_points.append(new_points)

    deformed_points = np.asarray(deformed_points)

    return deformed_points


def compute_strains(case):
    coords = scale_points(case["points"], case["spacing"])
    els = case["faces"]
    dvf = np.asarray(solver.reconstruct(case), dtype=float)
    if dvf.shape != case["atlas"].shape:
        raise ValueError("dvf shape")
    deformed = np.array([deform_points(coords, d, case["spacing"]) for d in dvf])
    nodes = coords[els]
    es = local_cartesian(nodes)
    basis = (nodes[:, 1:] - nodes[:, :1]) @ es[:, :2].swapaxes(-1, -2)
    Gij = metric_tensor(nodes)
    gij = metric_tensor(deformed[:, els])
    E = solver.calculate_principal_strains_covariant(Gij, gij, basis)
    strain = es[:, :2].swapaxes(-1, -2) @ E @ es[:, :2]
    Epr = np.linalg.eigvalsh(E)
    distance = get_1d_mahalanobis_distance(Epr[..., 1], case["mean"], case["std"])
    return dict(x=deformed, strain=strain, distance=distance)
