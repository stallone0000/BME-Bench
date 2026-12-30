"""Descriptor decoding and hard correspondences for weighted Procrustes."""

import numpy as np
from numba import njit
from scipy.optimize import linprog
from scipy.spatial import cKDTree


@njit
def descriptor_hits(similarity, faces, incident, inverse):
    count = len(similarity)
    triangles = np.empty(count, np.int64)
    weights = np.empty((count, 3))
    scores = np.empty(count)
    for j in range(count):
        dots = similarity[j]
        top = np.full(5, -1, np.int64)
        for i in range(len(dots)):
            for k in range(5):
                if top[k] == -1 or dots[i] > dots[top[k]]:
                    for q in range(4, k, -1):
                        top[q] = top[q - 1]
                    top[k] = i
                    break
        best = 0.
        first = incident[top[0], 0]
        triangles[j] = first
        for k in range(3):
            weights[j, k] = 1. if faces[first, k] == top[0] else 0.
        for i in top:
            if i < 0:
                continue
            for f in incident[i]:
                if f < 0:
                    break
                a, b, c = faces[f]
                for subset in range(7):
                    values = inverse[f, subset]
                    p = values[0, 0] * dots[a] + values[0, 1] * dots[b] + values[0, 2] * dots[c]
                    q = values[1, 0] * dots[a] + values[1, 1] * dots[b] + values[1, 2] * dots[c]
                    r = values[2, 0] * dots[a] + values[2, 1] * dots[b] + values[2, 2] * dots[c]
                    if min(p, q, r) < 0 or p + q + r <= 0:
                        continue
                    score = p * dots[a] + q * dots[b] + r * dots[c]
                    if score > best:
                        best = score
                        triangles[j] = f
                        weights[j, 0] = p / (p + q + r)
                        weights[j, 1] = q / (p + q + r)
                        weights[j, 2] = r / (p + q + r)
        scores[j] = np.sqrt(max(0., best))
    return triangles, weights, scores


def decode(frame):
    faces, src = frame['F'], frame['src']
    neighbors = [[] for _ in src]
    for j, face in enumerate(faces):
        for i in face:
            neighbors[i].append(j)
    incident = np.full((len(src), max(map(len, neighbors))), -1, dtype=np.int64)
    for i, items in enumerate(neighbors):
        incident[i, :len(items)] = items
    desc = src[faces]
    gram = desc @ desc.transpose(0, 2, 1)
    inverse = np.zeros((len(faces), 7, 3, 3))
    for subset in range(1, 8):
        ids = [i for i in range(3) if subset & (1 << i)]
        inverse[:, subset - 1, np.ix_(ids, ids)[0], np.ix_(ids, ids)[1]] = (
            np.linalg.inv(gram[:, ids][:, :, ids]))
    return descriptor_hits(np.ascontiguousarray(frame['dst'] @ src.T), faces, incident, inverse)


def similarity_fit(x, y, weights):
    weights = weights / weights.sum()
    mx, my = weights @ x, weights @ y
    dx, dy = x - mx, y - my
    u, sv, vh = np.linalg.svd((dy * weights[:, None]).T @ dx)
    sign = np.linalg.det(u @ vh)
    u[:, -1] *= sign
    r = u @ vh
    scale = np.clip(np.sum(weights * np.sum(dx * dx, axis=1)) /
                    max(sv[0] + sv[1] + sign * sv[2], 1e-10), .5, 2.)
    return r, my * scale - mx @ r.T, scale


def initial_alignment(x, y, scores):
    rng = np.random.default_rng(35279)
    best = np.inf
    # Small consensus fits find the densely supported descriptor-to-mesh mapping.
    for ids in rng.integers(len(x), size=(380, 4)):
        r, t, s = similarity_fit(x[ids], y[ids], np.ones(len(ids)))
        error = np.sum((x @ r.T + t - s * y) ** 2, axis=1)
        cost = np.minimum(error, 49.) @ scores
        if cost < best:
            best = cost
            w = scores / (1. + error / 16.)**2
    for width in (6., 4., 3., 2.5, 2.5, 2.5):
        r, t, s = similarity_fit(x, y, w)
        error = np.sum((x @ r.T + t - s * y)**2, axis=1)
        w = scores / (1. + error / width**2)**2
    return r, t, s


def rigid_placement(frame, fit):
    """Choose hard correspondences whose weighted Procrustes pose fits the full mesh."""
    x = fit.vertices + fit.basis @ fit.effective
    r_object, _, _ = similarity_fit(fit.vertices, x, np.ones(len(x)))
    r = fit.r @ r_object
    t = fit.t + (x.mean(axis=0) - fit.vertices.mean(axis=0) @ r_object.T) @ fit.r.T
    y = frame['target']
    material_error = np.linalg.norm(fit.match_points @ fit.r.T + fit.t - fit.s * y, axis=1)
    eligible = material_error < max(10., np.quantile(material_error, .45) * 2.5)
    if np.sum(eligible) < 30:
        eligible[:] = True
    valid = np.flatnonzero(eligible)
    tree = cKDTree(fit.vertices)
    candidate_count = min(8, len(fit.vertices))
    fallback = None
    for offset in (0., -.0015, .0015, -.004, .004, -.009, .009):
        scale = np.clip(fit.s + offset, .5, 2.)
        object_targets = (scale * y - t) @ r
        _, nearest = tree.query(object_targets, k=candidate_count)
        for attempt in range(3):
            if attempt == 0:
                idx = nearest[:, 0]
            elif attempt == 1:
                rng = np.random.default_rng(3482)
                idx = nearest[np.arange(len(y)), rng.integers(min(4, candidate_count), size=len(y))]
            else:
                idx = fit.match_triangles[np.arange(len(y)), np.argmax(fit.match_weights, axis=1)]
            source = fit.vertices[idx] @ r.T
            errors = scale * y - t - source
            balance = np.concatenate((errors, np.cross(source, errors) / 45.), axis=1)
            cost = np.linalg.norm(errors[valid], axis=1)
            if fallback is None:
                fallback = scale, idx, np.exp(-np.minimum(np.linalg.norm(errors, axis=1), 40.)**2 / 30.)
            result = linprog(cost / (2. * max(np.median(cost), 1.)) - 1.,
                             A_eq=balance[valid].T, b_eq=np.zeros(6),
                             bounds=(0., 1.), method='highs-ds')
            if not result.success:
                continue
            if np.unique(idx[valid[result.x > 1e-8]]).size < 12 or result.x.sum() < 1.:
                continue
            weight = np.zeros(len(y))
            weight[valid] = np.clip(result.x, 0., 1.)
            w = weight / weight.sum()
            centered_x = source - w @ source
            centered_y = y - w @ y
            condition = np.linalg.cond(centered_y.T @ (centered_x * w[:, None]))
            if condition < 1e5:
                return scale, idx, weight
    scale, idx, w = fallback
    if np.unique(idx[w > 0]).size < 12:
        idx = fit.match_triangles[np.arange(len(y)), np.argmax(fit.match_weights, axis=1)]
    return scale, idx, w / w.max()


