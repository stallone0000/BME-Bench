"""Cross-segment alignment. Extend register for uncurated epochs."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from .alignment import simulate_drift

def find_optimal_assignment(
    amplitude_vectors1, 
    amplitude_vectors2, 
    *, 
    probe_geometry, 
    max_drift
):
    """
    Find the optimal alignment between clusters from two adjacent segments.

    This function:
    - Simulates vertical drift in opposite directions on each segment.
    - Computes all-to-all Euclidean distances between adjusted amplitude vectors.
    - Uses the Hungarian algorithm to solve the minimum-cost assignment problem.
    - Returns the assignment that minimizes total cost across all tested shifts.

    Parameters
    ----------
    amplitude_vectors1 : ndarray of shape (num_units, recording_channels), dtype=float32
        Amplitude-based representations of clusters in the first segment.
    amplitude_vectors2 : ndarray of shape (num_units, recording_channels), dtype=float32
        Amplitude-based representations of clusters in the second segment.
    probe_geometry : ndarray of shape (recording_channels, 2), dtype=float32
        2D (x, y) coordinates for each electrode.
    max_drift : float
        Maximum tested vertical shift (in micrometers) between segments.

    Returns
    -------
    optimal_assignment : ndarray of shape (num_units,), dtype=intp
        Mapping from clusters in the first segment to clusters in the second.
        Clusters with no valid match are assigned -1.
    """

    # Stores the best cluster assignment
    optimal_assignment = None 
    optimal_cost = np.inf

    # Search over a range of symmetric drift displacements
    for drift_step in np.arange(-max_drift, max_drift + 1, 5):
        # Apply vertical drift: one segment up, the other down
        shifted_v1 = simulate_drift(
            amplitude_vectors1, 
            probe_geometry = probe_geometry, 
            step = drift_step / 2
        )
        shifted_v2 = simulate_drift(
            amplitude_vectors2, 
            probe_geometry = probe_geometry, 
            step = -drift_step / 2
        )

        # Compute pairwise cost matrix (Euclidean distances)
        cost_matrix = cdist(
            shifted_v1, 
            shifted_v2, 
            metric = 'euclidean'
        )

        # Solve optimal one-to-one assignment via Hungarian algorithm
        row_indices, col_indices = linear_sum_assignment(cost_matrix)

        # Compute total assignment cost
        total_cost = cost_matrix[row_indices, col_indices].sum()

        # Update best assignment if lower cost is found
        if total_cost < optimal_cost:
            optimal_cost = total_cost
            optimal_assignment = -np.ones(cost_matrix.shape[0], dtype = 'intp')
            optimal_assignment[row_indices] = col_indices

    return optimal_assignment

def register(x, waves, sites, positions, snippets):
    return 0.0
