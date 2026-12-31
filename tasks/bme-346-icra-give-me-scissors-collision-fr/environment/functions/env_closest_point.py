import numpy as np
from numba import njit, prange

def calculate_capsules(transforms, radius=0.25):
    capsule_p1s = []
    capsule_p2s = []
    capsule_radii = []
    for i in range(len(transforms)-1):
        T1 = transforms[i]
        T2 = transforms[i + 1]
        p1 = T1.t
        p2 = T2.t
        length = np.linalg.norm(p2 - p1)
        if length < 1e-6:
            continue
        capsule_p1s.append(p1)
        capsule_p2s.append(p2)
        capsule_radii.append(radius)
    return np.array(capsule_p1s), np.array(capsule_p2s), np.array(capsule_radii)

@njit(cache=False)
def points_in_capsules(points, capsule_p1s, capsule_p2s, capsule_radii):
    """
    Numba-accelerated point and capsule containment relationship calculation
    """
    n_points = len(points)
    n_capsules = len(capsule_p1s)
    in_any_capsule = np.zeros(n_points, dtype=np.bool_)

    for i in prange(n_points):
        point = points[i]
        for j in range(n_capsules):
            p1 = capsule_p1s[j]
            p2 = capsule_p2s[j]
            radius = capsule_radii[j]

            direction = p2 - p1
            length_squared = np.sum(direction**2)
            length = np.sqrt(length_squared)
            if length < 1e-6:
                continue
            direction = direction / length
            ap = point - p1
            t = np.dot(ap, direction)
            t_clamped = max(0, min(length, t))
            closest_point = p1 + t_clamped * direction
            distance_squared = np.sum((point - closest_point)**2)
            distance = np.sqrt(distance_squared)
            if distance <= radius:
                in_any_capsule[i] = True
                break
    return in_any_capsule


def reconstruct(reference, clouds, anchor):
    """Return world obstacle centres, in track order."""
    raise NotImplementedError
