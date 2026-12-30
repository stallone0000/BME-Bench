"""Exact pixel-ray intersections and geometric barriers."""

import numpy as np
from numba import njit
from scipy.optimize import LinearConstraint, minimize


@njit
def intersections(points, faces, intrinsic, pixels, count):
    hit = np.full(count, -1, np.int64)
    z = np.full(count, np.inf)
    bary = np.zeros((count, 3))
    projected = np.empty((len(points), 2))
    for i in range(len(points)):
        projected[i, 0] = intrinsic[0, 0] * points[i, 0] / points[i, 2] + intrinsic[0, 2]
        projected[i, 1] = intrinsic[1, 1] * points[i, 1] / points[i, 2] + intrinsic[1, 2]
    height, width = pixels.shape
    for f in range(len(faces)):
        a, b, c = faces[f]
        if min(points[a, 2], points[b, 2], points[c, 2]) <= 0.:
            continue
        ax, ay = projected[a]
        bx, by = projected[b]
        cx, cy = projected[c]
        det = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(det) < 1e-12:
            continue
        x0 = max(0, int(np.ceil(min(ax, bx, cx) - 1e-8)))
        x1 = min(width - 1, int(np.floor(max(ax, bx, cx) + 1e-8)))
        y0 = max(0, int(np.ceil(min(ay, by, cy) - 1e-8)))
        y1 = min(height - 1, int(np.floor(max(ay, by, cy) + 1e-8)))
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                index = pixels[y, x]
                if index < 0:
                    continue
                wb = ((x - ax) * (cy - ay) - (y - ay) * (cx - ax)) / det
                wc = ((bx - ax) * (y - ay) - (by - ay) * (x - ax)) / det
                wa = 1. - wb - wc
                if min(wa, wb, wc) < -1e-10:
                    continue
                da, db, dc = wa / points[a, 2], wb / points[b, 2], wc / points[c, 2]
                depth = 1. / (da + db + dc)
                if depth < z[index]:
                    z[index] = depth
                    hit[index] = f
                    bary[index, 0] = depth * da
                    bary[index, 1] = depth * db
                    bary[index, 2] = depth * dc
    return hit, bary, z


def interpolate(values, triangles, weights):
    return np.einsum('ij,ij...->i...', weights, values[triangles])


def mesh_edges(faces):
    return np.unique(np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)


def safe_coefficients(fit):
    """Keep the submitted mesh inside the local geometric limits."""
    v, f = fit.vertices, fit.faces
    edges = mesh_edges(f)
    first, second = edges.T
    rest_edges = np.linalg.norm(v[first] - v[second], axis=1)
    i, j, k = f.T

    def normal(x):
        return np.cross(x[j] - x[i], x[k] - x[i])

    def volume(x):
        q = x - x.mean(axis=0)
        return np.einsum('ij,ij->i', q[i], np.cross(q[j], q[k]))

    rest_normal = normal(v)
    rest_normal_length = np.linalg.norm(rest_normal, axis=1)
    rest_volume = volume(v)
    lower = np.repeat([.5200001, .5900001, .3200001], [len(edges), len(f), len(f)])
    upper = np.repeat([1.6399999, np.inf, 2.0999999], [len(edges), len(f), len(f)])

    def geometry(d):
        x = v + fit.basis @ d
        edges = np.linalg.norm(x[first] - x[second], axis=1) / rest_edges
        normals = normal(x)
        dot = np.einsum('ij,ij->i', normals, rest_normal)
        cosine = dot / (rest_normal_length * np.linalg.norm(normals, axis=1))
        return np.concatenate((edges, cosine, volume(x) / rest_volume))

    def safe(value):
        return np.all((value >= lower) & (value <= upper))

    effective = fit.effective.copy()
    value = geometry(effective)
    if safe(value):
        return effective - fit.lag

    # Make the smallest local motion correction that restores the offending barriers.
    flat_basis = fit.basis.reshape(-1, len(effective))
    metric = flat_basis.T @ flat_basis / len(v) + .01 * np.eye(len(effective))
    if fit.active == 16:
        metric[16:, 16:] += .15 * np.eye(6)
    for _ in range(4):
        nearby = (value < lower + .018) | (value > upper - .018)
        if not np.all(np.isfinite(value[nearby])):
            break
        gradients = np.column_stack([
            (geometry(effective + epsilon)[nearby] - geometry(effective - epsilon)[nearby]) / 2e-5
            for epsilon in 1e-5 * np.eye(len(effective))])
        constraints = LinearConstraint(gradients, lower[nearby] + 1e-5 - value[nearby],
                                        upper[nearby] - 1e-5 - value[nearby])
        result = minimize(lambda delta: .5 * delta @ metric @ delta, np.zeros(len(effective)),
                          jac=lambda delta: metric @ delta, constraints=constraints,
                          method='SLSQP', options={'maxiter': 50, 'ftol': 1e-12})
        if not result.success:
            break
        effective += result.x
        value = geometry(effective)
        if safe(value) and np.all(np.abs(effective - fit.lag) <= 4.):
            return effective - fit.lag

    # The rest mesh supplies a feasible fallback for the dimensionless geometry tests.
    effective = fit.effective
    lo, hi = 0., 1.
    for _ in range(35):
        mid = (lo + hi) * .5
        if safe(geometry(mid * effective)):
            lo = mid
        else:
            hi = mid
    return lo * effective - fit.lag
