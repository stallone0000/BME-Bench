# Modified for array-based tracing. Diagnostic logging and mesh I/O removed.
import numpy as np


def _finite_point(value):
    point = np.asarray(value, dtype=float).reshape(-1)
    if point.shape[0] != 3 or not np.all(np.isfinite(point)):
        return None
    return point


def _unit_vector(value):
    vector = _finite_point(value)
    if vector is None:
        return None
    norm = float(np.linalg.norm(vector))
    if norm < 1e-12:
        return None
    return vector / norm


def orient_caps(caps, current_point, old_point, direction):
    """
    Note: direction is local, old_point can be from previous subvolume
    Return a sorted list of cap ids based on angle compared to direction

    Args:
        caps: list of cap points
        current_point: current location
        old_point: previous location
        direction: direction of exploration
    Returns:
        sort_index: sorted list of cap ids
        source_id: id of source cap
    """

    source_dist = 100000
    target = []
    poly = []
    angles = []
    for i in range(len(caps)):
        target = target + caps[i].tolist()
        poly.append(caps[i].tolist())
        vector = caps[i] - current_point
        vector = vector/np.linalg.norm(vector)
        angle = 360/(2*np.pi)*np.arccos(np.clip(np.dot(direction, vector), -1, 1))
        angles.append(angle)

    for i in range(len(caps)):
        cap_dist = np.linalg.norm(caps[i] - old_point)
        if cap_dist < source_dist:
            source_id = i
            source_dist = cap_dist
    target[source_id*3:source_id*3+3] = []

    s = np.array(angles)
    sort_index = np.argsort(s).tolist()
    sort_index.remove(source_id)


    return sort_index, source_id


def get_next_points(tree, segmentation, patches, meta):
    """Propose the next (parent step index, xyz centre, radius mm), or stop."""
    return None
