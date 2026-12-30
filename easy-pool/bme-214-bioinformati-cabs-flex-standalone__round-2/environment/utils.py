from __future__ import annotations
import numpy as np
from typing import List, Tuple


def ranges(data: List[int]) -> List[Tuple[int, int]]:
    """Convert list of integers to ranges."""
    result = []
    if not data:
        return result
    idata = iter(data)
    first = prev = next(idata)
    for following in idata:
        if following - prev == 1:
            prev = following
        else:
            result.append((first, prev + 1))
            first = prev = following
    result.append((first, prev + 1))
    return result


def kabsch(
    target: np.ndarray,
    query: np.ndarray,
    weights: np.ndarray = None,
    concentric: bool = False,
) -> np.ndarray:
    """
    Function for the calculation of the best fit rotation.

    Arguments:
        target: a N x 3 np.array with coordinates of the reference structure
        query: a N x 3 np.array with coordinates of the fitted structure
        weights: a N-length list with weights - floats from [0:1]
        concentric: True/False specifying if target and query are centered at origin

    IMPORTANT: If weights are not None centering at origin should account for them.
    proper procedure: A -= np.average(A, 0, WEIGHTS)

    Returns rotation matrix as 3 x 3 np.array
    """

    if not concentric:
        t = target - np.average(target, axis=0, weights=weights)
        q = query - np.average(query, axis=0, weights=weights)
    else:
        t = target
        q = query

    c = np.dot(weights * t.T, q) if weights is not None else np.dot(t.T, q)
    v, s, w = np.linalg.svd(c)
    d = np.identity(3)
    if np.linalg.det(c) < 0:
        d[2, 2] = -1

    return np.dot(np.dot(w.T, d), v.T)
