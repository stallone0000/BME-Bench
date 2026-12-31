import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import cdist
from typing import Tuple, Optional, Dict
def compute_shape_distance_fast(curve1: np.ndarray, curve2: np.ndarray,
                            metric: str = 'average') -> float:
    """
    Optimized computation of average distance between two curves.

    Optimized for the 'average' metric case (which is always used).

    Args:
        curve1: Nx3 array of points
        curve2: Mx3 array of points
        metric: 'average' (other metrics not optimized)

    Returns:
        distance: Average shape distance
    """
    # FAST PATH: For same-sized curves, use direct point-to-point distance
    # if len(curve1) == len(curve2):
    #     # Direct point-to-point distance (much faster for equal-sized curves)
    #     return float(np.mean(np.linalg.norm(curve1 - curve2, axis=1)))

    # GENERAL CASE: Different sized curves
    # Use squared distances for efficiency, only sqrt at the end

    if len(curve1) * len(curve2) > 150:  # Use cdist for larger problems
        # Compute pairwise distances using optimized cdist
        pairwise_dists = cdist(curve1, curve2, metric='euclidean')

        # Get minimum distances for each point
        distances1to2 = np.min(pairwise_dists, axis=1)
        distances2to1 = np.min(pairwise_dists, axis=0)
    else:
        # For small problems, broadcasting with squared distances
        # Compute squared distances first (faster than norm)
        diff = curve1[:, np.newaxis, :] - curve2[np.newaxis, :, :]
        dists_squared = np.sum(diff * diff, axis=2)

        # Take sqrt and find minimums
        distances1to2 = np.sqrt(np.min(dists_squared, axis=1))
        distances2to1 = np.sqrt(np.min(dists_squared, axis=0))

    # Return average of all min distances
    return float((np.mean(distances1to2) + np.mean(distances2to1)) / 2)


