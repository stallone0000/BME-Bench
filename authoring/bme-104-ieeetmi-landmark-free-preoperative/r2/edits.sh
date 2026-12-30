set -eu
# item_11
cat > models/registration.py <<'PY'
"""Causal estimation of pose, sensor calibration and material motion."""

import numpy as np
from numba import njit
from scipy.optimize import linprog
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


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
        best = -1.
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
    for ids in rng.integers(len(x), size=(160, 4)):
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


def cross_derivative(points):
    jac = np.zeros((len(points), 3, 3))
    x, y, z = points.T
    jac[:, 0, 1], jac[:, 0, 2] = z, -y
    jac[:, 1, 0], jac[:, 1, 2] = -z, x
    jac[:, 2, 0], jac[:, 2, 1] = y, -x
    return jac


def noise_level(residual, minimum, maximum):
    center = np.median(residual)
    sigma = 1.4826 * np.median(np.abs(residual - center))
    return np.clip(sigma, minimum, maximum)


def robust_weights(residual, cutoff):
    return 1. / (1. + (residual / cutoff)**2)**2


class SurfaceFit:
    def __init__(self, frame, decoded):
        self.frame = frame
        self.vertices, self.faces = frame['V'], frame['F']
        self.sample = frame['sample']
        self.lag = .65 * frame['memory']
        self.active = 22 if int(frame['epoch']) < 2 else 16
        self.basis = np.concatenate((frame['bulk'], frame['local'] * frame['gate'][:, None, None]), axis=2)
        rows, cols = np.nonzero(frame['depth'] > 0)
        self.pixels = np.full(frame['depth'].shape, -1, np.int64)
        self.pixels[rows, cols] = np.arange(len(rows))
        k = frame['K']
        u, v = (cols - k[0, 2]) / 90., (rows - k[1, 2]) / 66.
        self.sensor = np.column_stack((
            u + .18 * np.sin(12 * u), v + .18 * np.sin(11 * v),
            u * v + .12 * np.cos(9 * (u - v)),
            u*u + v*v + .16 * np.sin(10 * (u + v))))
        self.rays = np.column_stack(((cols - k[0, 2]) / k[0, 0],
                                     (rows - k[1, 2]) / k[1, 1], np.ones(len(rows))))
        self.depth = frame['cloud'][:, 2]
        face, weights, scores = decoded
        self.match_triangles = self.faces[face]
        self.match_weights = weights
        self.match_quality = np.clip((scores - .87) / .08, .03, 1.)
        self.match_points = interpolate(self.vertices, self.match_triangles, weights)
        self.source_desc, self.target_desc = frame['src'], frame['dst']
        arg = 6 * frame['material']
        self.sine, self.cosine = np.sin(arg), np.cos(arg)
        self.lower, self.upper = self.command_limits()
        self.reference_depth = np.median(self.depth)
        self.command = np.zeros(22)
        if self.active == 16:
            compliance = np.linalg.solve(frame['past_load'][:2], frame['past_coeff'][:2, 16:])
            self.command[16:] = frame['load'] @ np.clip(compliance, -1.05, 1.05)
        self.effective = self.command + self.lag
        self.phase = np.zeros(3)
        self.sin_cos = np.zeros(6)
        self.bias = np.zeros(4)

    def command_limits(self):
        lower = np.full(self.active, -1.14)
        upper = np.full(self.active, 1.14)
        if self.active == 22:
            load = self.frame['load']
            limit = 1.05 * np.abs(load).sum()
            lower[16:], upper[16:] = -limit, limit
            if int(self.frame['epoch']) == 1:
                previous_load = self.frame['past_load'][0]
                inverse = np.linalg.inv(np.stack((previous_load, load)))
                previous = self.frame['past_coeff'][0, 16:]
                for a, b in inverse:
                    if abs(b) > 1e-8:
                        bounds = np.stack(((-1.08 - a * previous) / b, (1.08 - a * previous) / b))
                        lower[16:] = np.maximum(lower[16:], bounds.min(axis=0))
                        upper[16:] = np.minimum(upper[16:], bounds.max(axis=0))
        return lower + self.lag[:self.active], upper + self.lag[:self.active]

    def shape(self, mode):
        x = self.vertices + self.basis @ self.effective
        if mode == 'none':
            return x, self.basis[:, :, :self.active]
        if mode == 'linear':
            e = self.sine * self.sin_cos[:3] + self.cosine * self.sin_cos[3:]
            fields = np.concatenate((self.sine[:, :, None] * np.eye(3),
                                     self.cosine[:, :, None] * np.eye(3)), axis=2)
        else:
            e = .055 * (self.sine * np.cos(self.phase) + self.cosine * np.sin(self.phase))
            fields = (.055 * (self.cosine * np.cos(self.phase) -
                               self.sine * np.sin(self.phase)))[:, :, None] * np.eye(3)
        return x + e, np.concatenate((self.basis[:, :, :self.active], fields), axis=2)

    def jacobian(self, points, fields):
        jac = np.zeros((len(points), 3, 11 + fields.shape[2]))
        jac[:, :, :3] = cross_derivative(points - self.t) / 45.
        jac[:, :, 3:6] = np.eye(3)
        jac[:, :, 11:] = np.einsum('ij,njk->nik', self.r, fields)
        return jac

    def fixed_landmarks(self, points, fields, cutoff):
        loc = interpolate(points, self.match_triangles, self.match_weights)
        interpolated = interpolate(fields, self.match_triangles, self.match_weights)
        jac = self.jacobian(loc, interpolated)
        rays = self.rays[self.sample]
        error = loc[:, :2] - loc[:, 2, None] * rays[:, :2]
        jac = jac[:, :2] - jac[:, 2, None] * rays[:, :2, None]
        w = np.sqrt(self.match_quality * robust_weights(np.linalg.norm(error, axis=1), cutoff))
        return (error * w[:, None]).ravel(), (jac * w[:, None, None]).reshape(-1, jac.shape[-1])

    def render(self, points):
        return intersections(points, self.faces, self.frame['K'], self.pixels, len(self.depth))

    def surface_terms(self, points, fields, min_cutoff, descriptor):
        hits, bary, z = self.render(points)
        ids = np.flatnonzero(hits >= 0)
        triangles = self.faces[hits[ids]]
        face = points[triangles]
        a, b = face[:, 1] - face[:, 0], face[:, 2] - face[:, 0]
        normal = np.cross(a, b)
        rays = self.rays[ids]
        incidence = np.einsum('ni,ni->n', normal, rays)
        ray_normal = normal / incidence[:, None]
        loc = rays * z[ids, None]
        jac = self.jacobian(loc, interpolate(fields, triangles, bary[ids]))
        zj = np.einsum('ni,nik->nk', ray_normal, jac)
        zj[:, 6] -= self.depth[ids] / self.reference_depth
        zj[:, 7:11] += self.sensor[ids]
        residual = z[ids] + self.sensor[ids] @ self.bias - self.s * self.depth[ids]
        sigma = noise_level(residual, .007, 3.) if len(residual) else 1.
        cutoff = max(min_cutoff, 4.5 * sigma)
        wr = np.sqrt(robust_weights(residual, cutoff)) / max(.013, sigma)
        if not descriptor:
            return residual * wr, zj * wr[:, None]

        # Differentiate the normalized descriptor on the rendered triangle.
        available = hits[self.sample] >= 0
        sample_ids = np.flatnonzero(available)
        idx = np.searchsorted(ids, self.sample[available])
        desc = self.source_desc[triangles[idx]]
        blend = np.einsum('ij,ijd->id', bary[ids[idx]], desc)
        length = np.linalg.norm(blend, axis=1)
        unit = blend / length[:, None]
        delta = unit - self.target_desc[sample_ids]
        norm = np.linalg.norm(delta, axis=1)
        keep = norm < .32
        idx, delta, unit, length, desc, norm = (
            value[keep] for value in (idx, delta, unit, length, desc, norm))
        if len(idx) < 12:
            return residual * wr, zj * wr[:, None]
        da, db = a[idx], b[idx]
        n = normal[idx]
        square = np.einsum('ni,ni->n', n, n)
        dual = np.stack((np.cross(db, n), np.cross(n, da)), axis=1) / square[:, None, None]
        move = rays[idx, :, None] * (zj[idx] -
                   calibration_columns(self.depth[ids[idx]], self.sensor[ids[idx]],
                                       self.reference_depth, zj.shape[1]))[:, None] - jac[idx]
        bary_jac = dual @ move
        deriv = (desc[:, 1:] - desc[:, :1]) / length[:, None, None]
        deriv -= np.einsum('nkd,nd->nk', deriv, unit)[:, :, None] * unit[:, None]
        # Compress the 32 descriptor rows into their two-dimensional tangent space.
        chol = np.linalg.cholesky(deriv @ deriv.transpose(0, 2, 1))
        whitening = np.linalg.solve(chol, np.einsum('nkd,nd->nk', deriv, delta)[..., None])[..., 0]
        sigma_desc = np.clip(np.median(norm) / 5.5, .010, .027)
        wd = np.sqrt(robust_weights(norm, .38)) / sigma_desc
        return (np.concatenate((residual * wr, (whitening * wd[:, None]).ravel())),
                np.concatenate((zj * wr[:, None],
                                ((chol.transpose(0, 2, 1) @ bary_jac) *
                                 wd[:, None, None]).reshape(-1, jac.shape[-1]))))

    def step(self, error, jac, mode, factor=1.):
        # A small diagonal prior stabilizes the early, partially aligned iterates.
        prior = np.full(jac.shape[1], .035)
        prior[11:11+self.active] = .45 if mode == 'none' else .8
        if mode == 'linear':
            prior[-6:] = 12.
        elif mode == 'phase':
            prior[-3:] = .35
        anchor = np.zeros(jac.shape[1])
        anchor[11:11+self.active] = self.effective[:self.active] - self.lag[:self.active]
        if mode == 'linear':
            anchor[-6:] = self.sin_cos
        hessian = jac.T @ jac
        hessian.flat[::len(hessian)+1] += prior**2
        gradient = jac.T @ error + prior**2 * anchor
        step = -np.linalg.solve(hessian, gradient) * factor

        current = np.r_[self.bias, self.effective[:self.active]]
        lower = np.r_[np.full(4, -.85), self.lower]
        upper = np.r_[np.full(4, .85), self.upper]
        bounded = np.arange(7, 11+self.active)
        # Refit the unbounded variables after pinning commands or sensor terms at a face of the box.
        constrained = np.zeros(len(step), dtype=bool)
        for _ in range(5):
            proposed = current + step[bounded]
            clipped = np.clip(proposed, lower, upper)
            new = (np.abs(clipped - proposed) > 1e-10) & ~constrained[bounded]
            if not np.any(new):
                break
            ids = bounded[new]
            constrained[ids] = True
            step[ids] = clipped[new] - current[new]
            free = ~constrained
            step[free] = np.linalg.solve(hessian[np.ix_(free, free)],
                                        -factor * gradient[free] -
                                        hessian[np.ix_(free, constrained)] @ step[constrained])
        step[bounded] = np.clip(current + step[bounded], lower, upper) - current
        step_limit = max(np.linalg.norm(step[:3]) / 5., np.linalg.norm(step[3:6]) / 12.,
                         abs(step[6]) / 12., np.max(np.abs(step[11:11+self.active])) / 1.1, 1.)
        step /= step_limit
        self.r = Rotation.from_rotvec(step[:3] / 45.).as_matrix() @ self.r
        self.t += step[3:6]
        self.s = np.clip(self.s + step[6] / self.reference_depth, .69, 1.41)
        self.bias += step[7:11]
        self.effective[:self.active] += step[11:11+self.active]
        if mode == 'linear':
            self.sin_cos += step[-6:]
        elif mode == 'phase':
            self.phase += np.clip(step[-3:], -.8, .8)
        return np.max(np.abs(step))

    def fit(self, initial=None, thorough=True):
        if initial is None:
            self.r, self.t, self.s = initial_alignment(
                self.match_points, self.frame['target'], self.match_quality)
        else:
            self.s, r, t = initial
            self.r, self.t = r.copy(), t.copy()
        for iteration in range(13 if thorough else 10):
            x, fields = self.shape('none')
            points = x @ self.r.T + self.t
            r0, j0 = self.fixed_landmarks(points, fields, 4. if iteration < 4 else 1.5)
            r1, j1 = self.surface_terms(points, fields, .18 if iteration < 5 else .075, False)
            weight = 1.7 if iteration < 6 else 2.5
            self.step(np.r_[r0 * weight, r1], np.concatenate((j0 * weight, j1)), 'none')
        if thorough:
            for iteration in range(12):
                x, fields = self.shape('linear')
                points = x @ self.r.T + self.t
                rr, jj = self.surface_terms(points, fields, .065, True)
                r0, j0 = self.fixed_landmarks(points, fields, .75)
                self.step(np.r_[rr, r0 * .8], np.concatenate((jj, j0 * .8)), 'linear')
            self.phase = np.arctan2(self.sin_cos[3:], self.sin_cos[:3])
            for _ in range(18):
                x, fields = self.shape('phase')
                points = x @ self.r.T + self.t
                rr, jj = self.surface_terms(points, fields, .065, True)
                if self.step(rr, jj, 'phase', factor=.85) < 1e-5:
                    break
        return self


def calibration_columns(depth, sensor, reference_depth, columns):
    result = np.zeros((len(depth), columns))
    result[:, 6] = -depth / reference_depth
    result[:, 7:11] = sensor
    return result
PY
# item_13
cat >> models/registration.py <<'PY'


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


def safe_coefficients(fit):
    """Keep the submitted mesh inside the local geometric limits."""
    v, f = fit.vertices, fit.faces
    edges = np.unique(np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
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

    def safe(d):
        x = v + fit.basis @ d
        ratio = np.linalg.norm(x[first] - x[second], axis=1) / rest_edges
        if np.any((ratio < .5200001) | (ratio > 1.6399999)):
            return False
        normals = normal(x)
        dot = np.einsum('ij,ij->i', normals, rest_normal)
        if np.any(dot < .5900001 * rest_normal_length * np.linalg.norm(normals, axis=1)):
            return False
        ratio = volume(x) / rest_volume
        return np.all((ratio >= .3200001) & (ratio <= 2.0999999))

    effective = fit.effective
    if not safe(effective):
        lo, hi = 0., 1.
        for _ in range(35):
            mid = (lo + hi) * .5
            if safe(mid * effective):
                lo = mid
            else:
                hi = mid
        effective = lo * effective
    return effective - fit.lag
PY
python3 - <<'PY'
from pathlib import Path
p = Path('models/matching.py')
s = p.read_text().replace('import numpy as np\n','').replace('from torch import nn','from torch import nn\n\nfrom .registration import SurfaceFit, decode, rigid_placement')
s = s.replace('raise NotImplementedError("complete Matching.forward")','fit = SurfaceFit(frame, decode(frame)).fit(thorough=False)\n        return rigid_placement(frame, fit)')
p.write_text(s)
p = Path('models/deform.py')
s = p.read_text().replace('import numpy as np','import numpy as np\nfrom scipy.spatial.transform import Rotation\n\nfrom .registration import SurfaceFit, decode, safe_coefficients')
s = s.replace('raise NotImplementedError("complete Deformation.register")','''fit = SurfaceFit(frame, decode(frame)).fit(initial)
        coeff = safe_coefficients(fit)
        angles = Rotation.from_matrix(fit.r @ initial[1].T).as_euler('XYZ')
        points = (fit.vertices + fit.basis @ (coeff + fit.lag)) @ fit.r.T + fit.t
        translation = fit.t.copy()
        translation[2] += max(0., 105.000001 - points[:, 2].min())
        return float(fit.s), angles, translation - initial[2], coeff[:6], coeff[6:]''')
p.write_text(s)
PY
# item_23
python3 - <<'PY'
from pathlib import Path
p=Path('models/registration.py')
s=p.read_text()
s=s.replace("        self.bias = np.zeros(4)","""        self.bias = np.zeros(4)
        self.initialize_outline()""")
s=s.replace('    def command_limits(self):','''    def initialize_outline(self):
        mask = self.frame['mask']
        inside, outside = [], []
        for axis in range(2):
            for shift in (-1, 1):
                changed = mask & ~np.roll(mask, shift, axis=axis)
                boundary = [slice(None), slice(None)]
                boundary[axis] = 0 if shift == 1 else -1
                changed[tuple(boundary)] = False
                inside.append(np.argwhere(changed)[:, ::-1])
                delta = np.zeros(2, dtype=int)
                delta[1-axis] = shift
                outside.append(inside[-1] - delta)
        self.outline_inside = np.concatenate(inside)
        self.outline_outside = np.concatenate(outside)
        self.outline_pixels = np.arange(mask.size).reshape(mask.shape)

        f = self.faces
        edges = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        order = np.lexsort(edges.T)
        paired = order.reshape(-1, 2)
        pairs = edges[paired]
        paired = paired[np.all(pairs[:, 0] == pairs[:, 1], axis=1)]
        self.outline_edges = edges[paired[:, 0]]
        self.outline_faces = paired // 3
        self.outline_opposite = f[paired[:, 0] // 3, (paired[:, 0] + 2) % 3]

        # Propagate winding through edge adjacency so concave folds are treated consistently.
        forward = f[:, [0, 1, 2]].ravel() == edges[:, 0]
        adjacent = [[] for _ in f]
        for (a, b), (first, second) in zip(self.outline_faces, paired):
            sign = 1 if forward[first] != forward[second] else -1
            adjacent[a].append((b, sign))
            adjacent[b].append((a, sign))
        self.winding = np.zeros(len(f))
        for root in range(len(f)):
            if self.winding[root]:
                continue
            self.winding[root] = 1.
            pending = [root]
            while pending:
                first = pending.pop()
                for second, sign in adjacent[first]:
                    if not self.winding[second]:
                        self.winding[second] = self.winding[first] * sign
                        pending.append(second)

    def outline_terms(self, points, fields):
        k = self.frame['K']
        pixels = points[:, :2] / points[:, 2, None] * np.diag(k)[:2] + k[:2, 2]
        face = points[self.faces]
        orientation = np.einsum('ni,ni->n', face[:, 0],
                                np.cross(face[:, 1] - face[:, 0], face[:, 2] - face[:, 0]))
        facing = orientation * self.winding > 0
        first, second = self.outline_faces.T
        contour = facing[first] != facing[second]
        edges = self.outline_edges[contour]
        if not len(edges) or not len(self.outline_inside):
            return np.empty(0), np.empty((0, 11 + fields.shape[2]))
        starts, ends = pixels[edges[:, 0]], pixels[edges[:, 1]]
        segments = ends - starts
        squared = np.sum(segments**2, axis=1)
        normals = segments[:, ::-1] * [-1., 1.] / np.sqrt(np.maximum(squared, 1e-12))[:, None]
        third = pixels[self.outline_opposite[contour]]
        normals *= np.where(np.sum(normals * (third - starts), axis=1) > 0., 1., -1.)[:, None]
        inner, outer = self.outline_inside, self.outline_outside
        centers = (inner + outer) * .5
        delta = centers[:, None, :] - starts
        along = np.einsum('nei,ei->ne', delta, segments) / np.maximum(squared, 1e-12)
        closest = delta - np.clip(along, 0., 1.)[:, :, None] * segments
        distance = np.sum(closest**2, axis=2)
        compatible = (inner - outer) @ normals.T > .32
        distance[~compatible] = np.inf
        match = np.argmin(distance, axis=1)
        pairs = np.flatnonzero(distance[np.arange(len(inner)), match] < .68**2)
        choice = match[pairs]
        n = normals[choice]
        location = starts[choice] + np.clip(along[pairs, choice], 0., 1.)[:, None] * segments[choice]
        probe = np.rint(location - 1.45 * n).astype(int)
        height, width = self.outline_pixels.shape
        is_in = ((probe[:, 0] >= 0) & (probe[:, 0] < width) &
                 (probe[:, 1] >= 0) & (probe[:, 1] < height))
        hit, _, _ = intersections(points, self.faces, k, self.outline_pixels, height * width)
        back = np.zeros(len(probe), dtype=bool)
        back[is_in] = hit[probe[is_in, 1] * width + probe[is_in, 0]] != -1
        coords = np.concatenate((inner[pairs[~back]], outer[pairs[~back]]))
        sign = np.repeat([1., -1.], np.sum(~back))
        choice = np.tile(choice[~back], 2)
        delta = coords - starts[choice]
        distance = np.sum(delta * normals[choice], axis=1)
        along = np.sum(delta * segments[choice], axis=1) / np.maximum(squared[choice], 1e-12)
        use = (sign * distance < 0.) & (along > .02) & (along < .98) & (np.abs(distance) < .4)
        if not np.any(use):
            return np.empty(0), np.empty((0, 11 + fields.shape[2]))
        edge = edges[choice[use]]
        fraction = along[use]
        j = self.jacobian(points, fields)
        proj = (j[:, :2] - points[:, :2, None] / points[:, 2, None, None] * j[:, 2, None])
        proj *= np.diag(k)[None, :2, None] / points[:, 2, None, None]
        move = (1. - fraction[:, None, None]) * proj[edge[:, 0]] + fraction[:, None, None] * proj[edge[:, 1]]
        jac = -np.einsum('ni,nik->nk', normals[choice[use]], move)
        weight = 17. * np.sqrt(robust_weights(distance[use], .18))
        return distance[use] * weight, jac * weight[:, None]

    def command_limits(self):''')
s=s.replace("                if self.step(rr, jj, 'phase', factor=.85) < 1e-5:", """                outline_error, outline_jac = self.outline_terms(points, fields)
                if self.step(np.r_[rr, outline_error], np.concatenate((jj, outline_jac)),
                             'phase', factor=.85) < 1e-5:""")
p.write_text(s)
PY
# item_26
cp models/registration.py registration_with_outline.py
python3 - <<'PY'
from pathlib import Path
p=Path('models/registration.py')
s=p.read_text()
s=s.replace("        self.initialize_outline()\n","")
start=s.index('    def initialize_outline(self):')
end=s.index('    def command_limits(self):',start)
s=s[:start]+s[end:]
s=s.replace("""                outline_error, outline_jac = self.outline_terms(points, fields)
                if self.step(np.r_[rr, outline_error], np.concatenate((jj, outline_jac)),
                             'phase', factor=.85) < 1e-5:""","""                if self.step(rr, jj, 'phase', factor=.85) < 1e-5:""")
s=s.replace('def surface_terms(self, points, fields, min_cutoff, descriptor):','def surface_terms(self, points, fields, min_cutoff, descriptor, precise=False):')
s=s.replace("""        wr = np.sqrt(robust_weights(residual, cutoff)) / max(.013, sigma)""","""        if precise and sigma < .04:
            inliers = np.abs(residual) < max(.025, 3. * sigma)
            sigma = np.clip(np.sqrt(np.mean(residual[inliers]**2)), .006, .019)
            probability = np.exp(-.5 * (residual / sigma)**2)
            wr = np.sqrt(probability / (probability + .001)) / sigma
        else:
            wr = np.sqrt(robust_weights(residual, cutoff)) / max(.013, sigma)""")
s=s.replace("""        wd = np.sqrt(robust_weights(norm, .38)) / sigma_desc""","""        wd = (np.ones(len(norm)) if precise else np.sqrt(robust_weights(norm, .38))) / sigma_desc""")
s=s.replace("""            for _ in range(18):
                x, fields = self.shape('phase')
                points = x @ self.r.T + self.t
                rr, jj = self.surface_terms(points, fields, .065, True)
                if self.step(rr, jj, 'phase', factor=.85) < 1e-5:
                    break""","""            for iteration in range(24):
                x, fields = self.shape('phase')
                points = x @ self.r.T + self.t
                rr, jj = self.surface_terms(points, fields, .065, True, precise=iteration >= 8)
                if self.step(rr, jj, 'phase', factor=.85) < 1e-5 and iteration >= 8:
                    break""")
p.write_text(s)
PY
# item_29
python3 - <<'PY'
from pathlib import Path
p=Path('models/registration.py')
s=p.read_text().replace('    def fit(self, initial=None, thorough=True):','''    def approximate_tissue(self):
        """Approximate the resolved part of the sinusoidal residual in the output model."""
        x = self.vertices + self.basis @ self.effective
        tissue = .055 * (self.sine * np.cos(self.phase) + self.cosine * np.sin(self.phase))
        center = x.mean(axis=0)
        rotation = cross_derivative(x - center) / 45.
        translation = np.broadcast_to(np.eye(3), rotation.shape)
        jac = np.concatenate((rotation, translation, self.basis[:, :, :16]), axis=2)
        bed = self.frame['material'][:, 0] < -.5
        vertex_weight = np.ones(len(x))
        if np.any(bed):
            vertex_weight[bed] += .50 * len(x) / np.sum(bed)
        left, right = mesh_edges(self.faces).T
        original_length = np.linalg.norm(self.vertices[left] - self.vertices[right], axis=1)
        edge = x[left] - x[right]
        length = np.linalg.norm(edge, axis=1)
        unit_edge = edge / length[:, None]
        strain_jac = np.einsum('ni,nik->nk', unit_edge, jac[left] - jac[right]) / original_length[:, None]
        strain_goal = (np.linalg.norm(edge + tissue[left] - tissue[right], axis=1) - length) / original_length
        weight = 9. * np.sqrt(len(x) / len(left))
        a = np.vstack(((jac * np.sqrt(vertex_weight)[:, None, None]).reshape(-1, jac.shape[-1]),
                       weight * strain_jac))
        b = np.r_[(np.sqrt(vertex_weight)[:, None] * tissue).ravel(), weight * strain_goal]
        hessian = a.T @ a
        hessian.flat[::len(hessian)+1] += .03 * len(x)
        delta = .85 * np.linalg.solve(hessian, a.T @ b)
        self.effective[:16] += delta[6:]
        r = self.r @ Rotation.from_rotvec(delta[:3] / 45.).as_matrix()
        self.t += (center + delta[3:6]) @ self.r.T - center @ r.T
        self.r = r

    def fit(self, initial=None, thorough=True):''')
s=s.replace('def safe_coefficients(fit):','''def mesh_edges(faces):
    return np.unique(np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)


def safe_coefficients(fit):''')
s=s.replace("    edges = np.unique(np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)","    edges = mesh_edges(f)")
p.write_text(s)
p=Path('models/deform.py')
s=p.read_text().replace('        coeff = safe_coefficients(fit)','        fit.approximate_tissue()\n        coeff = safe_coefficients(fit)')
p.write_text(s)
PY
# item_36
python3 - <<'PY'
from pathlib import Path
p=Path('models/registration.py')
s=p.read_text()
source=Path('registration_with_outline.py').read_text()
start=source.index('    def initialize_outline')
end=source.index('    def command_limits',start)
s=s.replace('    def command_limits',source[start:end]+'    def command_limits')
s=s.replace('            for iteration in range(24):','            self.initialize_outline()\n            for iteration in range(24):')
s=s.replace("                if self.step(rr, jj, 'phase', factor=.85) < 1e-5 and iteration >= 8:", """                outline_error, outline_jac = self.outline_terms(points, fields)
                if self.step(np.r_[rr, outline_error], np.concatenate((jj, outline_jac)),
                             'phase', factor=.85) < 1e-5 and iteration >= 8:""")
s=s.replace('weight = 17. * np.sqrt(robust_weights(distance[use], .18))','weight = 38. * np.sqrt(robust_weights(distance[use], .19))')
p.write_text(s)
PY
# item_40
python3 - <<'PY'
from pathlib import Path
p=Path('models/registration.py')
s=p.read_text().replace('from scipy.optimize import linprog','from scipy.optimize import LinearConstraint, linprog, minimize')
s=s.replace('size=(160, 4)','size=(380, 4)')
s=s.replace("        prior[11:11+self.active] = .45 if mode == 'none' else .8","        prior[11:11+self.active] = .45 if mode == 'none' else 1.45")
s=s.replace("        eligible[:] = True","        eligible[:] = True")
s=s.replace("""    scale, idx, w = fallback
    if np.unique(idx[w > 0]).size < 12:
        idx = fit.match_triangles[np.arange(len(y)), np.argmax(fit.match_weights, axis=1)]
    return scale, idx, w / w.max()""","""    scale, idx, w = fallback
    if np.unique(idx[w > 0]).size < 12:
        idx = fit.match_triangles[np.arange(len(y)), np.argmax(fit.match_weights, axis=1)]
    return scale, idx, w / w.max()""")
a=s.index('    rest_normal = normal(v)',s.index('def safe_coefficients'))
s=s[:a]+'''    rest_normal = normal(v)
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
'''
p.write_text(s)
p=Path('models/matching.py')
s=p.read_text().replace('fit(thorough=False)','fit()')
p.write_text(s)
PY
# item_47
python3 - <<'PY'
from pathlib import Path
p=Path('models/registration.py')
s=p.read_text()
s=s.replace('from scipy.spatial import cKDTree','from scipy.special import ndtr\nfrom scipy.spatial import cKDTree')
s=s.replace('    def fixed_landmarks(self, points, fields, cutoff):','    def fixed_landmarks(self, points, fields, cutoff, use_range=False):')
old='''        jac = self.jacobian(loc, interpolated)
        rays = self.rays[self.sample]
        error = loc[:, :2] - loc[:, 2, None] * rays[:, :2]
        jac = jac[:, :2] - jac[:, 2, None] * rays[:, :2, None]
        w = np.sqrt(self.match_quality * robust_weights(np.linalg.norm(error, axis=1), cutoff))
        return (error * w[:, None]).ravel(), (jac * w[:, None, None]).reshape(-1, jac.shape[-1])'''
new='''        jac = self.jacobian(loc, interpolated)
        rays = self.rays[self.sample]
        error = loc[:, :2] - loc[:, 2, None] * rays[:, :2]
        tangent = jac[:, :2] - jac[:, 2, None] * rays[:, :2, None]
        w = np.sqrt(self.match_quality * robust_weights(np.linalg.norm(error, axis=1), cutoff))
        if use_range:
            depth = self.depth[self.sample]
            sensor = self.sensor[self.sample]
            axial = loc[:, 2] + sensor @ self.bias - self.s * depth
            axial_jac = jac[:, 2] + calibration_columns(depth, sensor, self.reference_depth, jac.shape[-1])
            wr = .6 * w * np.sqrt(robust_weights(axial, cutoff))
            return (np.r_[(error * w[:, None]).ravel(), axial * wr],
                    np.vstack(((tangent * w[:, None, None]).reshape(-1, jac.shape[-1]),
                               axial_jac * wr[:, None])))
        return (error * w[:, None]).ravel(), (tangent * w[:, None, None]).reshape(-1, jac.shape[-1])'''
assert old in s
s=s.replace(old,new)
s=s.replace("""        current = np.r_[self.bias, self.effective[:self.active]]
        lower = np.r_[np.full(4, -.85), self.lower]
        upper = np.r_[np.full(4, .85), self.upper]
        bounded = np.arange(7, 11+self.active)""","""        current = np.r_[self.s * self.reference_depth, self.bias, self.effective[:self.active]]
        lower = np.r_[.7 * self.reference_depth, np.full(4, -.85), self.lower]
        upper = np.r_[1.4 * self.reference_depth, np.full(4, .85), self.upper]
        bounded = np.arange(6, 11+self.active)""")
s=s.replace("""        self.r = Rotation.from_rotvec(step[:3] / 45.).as_matrix() @ self.r
        self.t += step[3:6]
        self.s = np.clip(self.s + step[6] / self.reference_depth, .69, 1.41)""","""        self.apply_step(step, mode)
        return np.max(np.abs(step))

    def apply_step(self, step, mode):
        self.r = Rotation.from_rotvec(step[:3] / 45.).as_matrix() @ self.r
        self.t += step[3:6]
        self.s = np.clip(self.s + step[6] / self.reference_depth, .7, 1.4)""")
s=s.replace("""        return np.max(np.abs(step))

    def approximate_tissue""","""
    def condition_on_bounds(self):
        x, fields = self.shape('phase')
        residual, jac = self.surface_terms(x @ self.r.T + self.t, fields, .065, True, precise=True)
        hessian = jac.T @ jac
        prior = np.full(len(hessian), .05)
        prior[11:11+self.active] = 1.45
        hessian.flat[::len(hessian)+1] += prior**2
        gradient = jac.T @ residual
        gradient[11:11+self.active] += 1.45**2 * (self.effective[:self.active] - self.lag[:self.active])
        covariance = np.linalg.inv(hessian)
        shift = -covariance @ gradient
        values = np.r_[self.s * self.reference_depth, self.bias, self.effective[:self.active]]
        lower = np.r_[.7 * self.reference_depth, np.full(4, -.85), self.lower] - values
        upper = np.r_[1.4 * self.reference_depth, np.full(4, .85), self.upper] - values
        sigma = np.sqrt(covariance.diagonal()[6:11+self.active])
        proximity = np.minimum(shift[6:11+self.active] - lower, upper - shift[6:11+self.active]) / sigma
        if np.min(proximity) > 2.5:
            return
        # Approximate posterior means near known bounds by truncating the local Gaussian.
        for k in np.argsort(proximity):
            j = k + 6
            sd = np.sqrt(covariance[j, j])
            lo, hi = (np.array([lower[k], upper[k]]) - shift[j]) / sd
            if lo < -4. and hi > 4.:
                continue
            prob = ndtr(-lo) - ndtr(-hi) if lo > 0. else ndtr(hi) - ndtr(lo)
            if prob < 1e-12:
                continue
            pl, ph = np.exp(-.5 * np.array([lo, hi])**2) / np.sqrt(2. * np.pi)
            m = (pl - ph) / prob
            v = (lo * pl - hi * ph) / prob - m*m
            direction = covariance[:, j] / sd
            shift += m * direction
            covariance += np.clip(v, -.999, 0.) * np.outer(direction, direction)
        if np.max(np.abs(shift[:6])) < .45 and np.max(np.abs(shift[11:11+self.active])) < .35:
            shift[6:11+self.active] = np.clip(shift[6:11+self.active], lower, upper)
            self.apply_step(shift, 'phase')

    def approximate_tissue""")
s=s.replace('    def fit(self, initial=None, thorough=True):','    def fit(self, initial=None, *, outline=True, alternate=False):')
s=s.replace('        for iteration in range(13 if thorough else 10):','        for iteration in range(16 if alternate else 13):')
s=s.replace('            r0, j0 = self.fixed_landmarks(points, fields, 4. if iteration < 4 else 1.5)','            r0, j0 = self.fixed_landmarks(points, fields, 4. if iteration < 4 else 1.5,\n                                         use_range=iteration < 6 or alternate)')
s=s.replace('            weight = 1.7 if iteration < 6 else 2.5','            weight = (4. if alternate else 1.7) if iteration < 6 else 2.5')
start=s.index('        if thorough:')
end=s.index('        return self',start)
s=s[:start]+'''        for iteration in range(12):
            x, fields = self.shape('linear')
            points = x @ self.r.T + self.t
            rr, jj = self.surface_terms(points, fields, .065, True)
            r0, j0 = self.fixed_landmarks(points, fields, .75)
            self.step(np.r_[rr, r0 * .8], np.concatenate((jj, j0 * .8)), 'linear')
        self.phase = np.arctan2(self.sin_cos[3:], self.sin_cos[:3])
        if outline:
            self.initialize_outline()
        for iteration in range(24):
            x, fields = self.shape('phase')
            points = x @ self.r.T + self.t
            rr, jj = self.surface_terms(points, fields, .065, True, precise=iteration >= 8)
            if outline and iteration >= 6:
                outline_error, outline_jac = self.outline_terms(points, fields)
                rr, jj = np.r_[rr, outline_error], np.concatenate((jj, outline_jac))
            if self.step(rr, jj, 'phase', factor=.85) < 1e-5 and iteration >= 8:
                break
        self.condition_on_bounds()
''' + s[end:]
s=s.replace("fit = SurfaceFit(frame, decode(frame)).fit()","fit = SurfaceFit(frame, decode(frame)).fit(outline=False)")
p.write_text(s)
p=Path('models/matching.py')
s=p.read_text().replace('fit = SurfaceFit(frame, decode(frame)).fit()', 'fit = SurfaceFit(frame, decode(frame)).fit(outline=False)')
p.write_text(s)
PY
# item_49
python3 - <<'PY'
from pathlib import Path
p=Path('models/registration.py')
s=p.read_text()
s=s.replace("""        delta = centers[:, None, :] - starts
        along = np.einsum('nei,ei->ne', delta, segments) / np.maximum(squared, 1e-12)
        closest = delta - np.clip(along, 0., 1.)[:, :, None] * segments
        distance = np.sum(closest**2, axis=2)
        compatible = (inner - outer) @ normals.T > .32
        distance[~compatible] = np.inf
        match = np.argmin(distance, axis=1)
        pairs = np.flatnonzero(distance[np.arange(len(inner)), match] < .68**2)
        choice = match[pairs]
        n = normals[choice]
        location = starts[choice] + np.clip(along[pairs, choice], 0., 1.)[:, None] * segments[choice]""","""        pairs, choice, positions = [], [], []
        for start in range(0, len(inner), 256):
            chunk = slice(start, start + 256)
            delta = centers[chunk, None, :] - starts
            along = np.einsum('nei,ei->ne', delta, segments) / np.maximum(squared, 1e-12)
            along = np.clip(along, 0., 1.)
            closest = delta - along[:, :, None] * segments
            distance = np.sum(closest**2, axis=2)
            compatible = (inner[chunk] - outer[chunk]) @ normals.T > .32
            distance[~compatible] = np.inf
            match = np.argmin(distance, axis=1)
            ids = np.flatnonzero(distance[np.arange(len(match)), match] < .68**2)
            pairs.append(start + ids)
            choice.append(match[ids])
            positions.append(along[ids, match[ids]])
        pairs, choice, positions = map(np.concatenate, (pairs, choice, positions))
        n = normals[choice]
        location = starts[choice] + positions[:, None] * segments[choice]""")
s=s.replace('            sigma = np.clip(np.sqrt(np.mean(residual[inliers]**2)), .006, .019)','            if np.any(inliers):\n                sigma = np.clip(np.sqrt(np.mean(residual[inliers]**2)), .006, .019)')
s=s.replace('    def condition_on_bounds(self):','''    def quality(self):
        x, _ = self.shape('phase')
        hit, bary, z = self.render(x @ self.r.T + self.t)
        axial = np.abs(z + self.sensor @ self.bias - self.depth * self.s)
        depth_support = np.sum(axial < .085)
        hits = hit[self.sample]
        desc = interpolate(self.source_desc, self.faces[hits], bary[self.sample])
        length = np.linalg.norm(desc, axis=1)
        cosine = np.einsum('ij,ij->i', desc, self.target_desc) / np.maximum(length, 1e-12)
        jointly_supported = np.sum((cosine > .96) & (axial[self.sample] < .085))
        return depth_support, jointly_supported

    def condition_on_bounds(self):''')
s=s.replace('        r1, j1 = self.surface_terms(points, fields, .18 if iteration < 5 else .075, False)','        r1, j1 = self.surface_terms(points, fields, .18 if iteration < 5 else .075, False)')
s=s.replace('\ndef calibration_columns', '''
def estimate_surface(frame, initial=None, *, outline=True):
    decoded = decode(frame)
    fit = SurfaceFit(frame, decoded).fit(initial, outline=outline)
    depth_support, joint_support = fit.quality()
    if depth_support < .66 * len(frame['cloud']) or joint_support < min(235, .5 * len(frame['sample'])):
        other = SurfaceFit(frame, decoded).fit(outline=outline, alternate=True)
        other_depth, other_joint = other.quality()
        if other_depth + other_joint > depth_support + joint_support:
            return other
    return fit


def calibration_columns''')
p.write_text(s)
for name in ('matching.py','deform.py'):
    p=Path('models')/name
    s=p.read_text().replace('SurfaceFit, decode','estimate_surface').replace('SurfaceFit(frame, decode(frame)).fit(outline=False)','estimate_surface(frame, outline=False)').replace('SurfaceFit(frame, decode(frame)).fit(initial)','estimate_surface(frame, initial)')
    p.write_text(s)
PY
# item_54
python3 - <<'PY'
from pathlib import Path
p=Path('models/registration.py')
s=p.read_text()
desc_start=s.index('@njit\ndef descriptor_hits')
ray_start=s.index('@njit\ndef intersections')
interp_start=s.index('def interpolate',ray_start)
cross_start=s.index('def cross_derivative',interp_start)
outline_start=s.index('    def initialize_outline')
outline_terms_start=s.index('    def outline_terms',outline_start)
limits_start=s.index('    def command_limits',outline_terms_start)
rigid_start=s.index('def rigid_placement')
safety_start=s.index('def mesh_edges',rigid_start)
ray=s[ray_start:cross_start]
safety=s[safety_start:]
Path('models/mesh.py').write_text('''"""Exact pixel-ray intersections and geometric barriers."""

import numpy as np
from numba import njit
from scipy.optimize import LinearConstraint, minimize


'''+ray+safety)
desc=s[desc_start:ray_start]+s[rigid_start:safety_start]
Path('models/correspondence.py').write_text('''"""Descriptor decoding and hard correspondences for weighted Procrustes."""

import numpy as np
from numba import njit
from scipy.optimize import linprog
from scipy.spatial import cKDTree


'''+desc)
outline=s[outline_start:limits_start]
outline=outline.replace('    def initialize_outline(self):\n        mask = self.frame[\'mask\']','''    def __init__(self, frame):
        self.faces = frame['F']
        self.k = frame['K']
        mask = frame['mask']''')
outline=outline.replace("    def outline_terms(self, points, fields):\n        k = self.frame['K']",'''    def terms(self, points, fields, point_jacobian):
        k = self.k''')
outline=outline.replace('j = self.jacobian(points, fields)','j = point_jacobian(points, fields)')
outline=outline.replace('17. *', '38. *')
outline=outline.replace('np.sqrt(robust_weights(distance[use], .19))','(1. + (distance[use] / .19)**2)**-1')
outline=outline.replace('outline_', '')
Path('models/silhouette.py').write_text('''"""Subpixel silhouette constraints from supported mask boundaries."""

import numpy as np

from .mesh import intersections


class Silhouette:
'''+outline.rstrip()+'\n')
s='''"""Causal estimation of pose, sensor calibration and material motion."""

import numpy as np
from scipy.special import ndtr
from scipy.spatial.transform import Rotation

from .correspondence import decode, initial_alignment
from .mesh import intersections, interpolate, mesh_edges
from .silhouette import Silhouette


'''+s[cross_start:outline_start]+s[limits_start:rigid_start]
s=s.replace('        if outline:\n            self.initialize_outline()','        silhouette = Silhouette(self.frame) if outline else None')
s=s.replace('            if outline and iteration >= 6:\n                outline_error, outline_jac = self.outline_terms(points, fields)','            if silhouette is not None and iteration >= 6:\n                outline_error, outline_jac = silhouette.terms(points, fields, self.jacobian)')
p.write_text(s.rstrip()+'\n')
p=Path('models/matching.py')
s=p.read_text().replace('from .registration import estimate_surface, rigid_placement','from .correspondence import rigid_placement\nfrom .registration import estimate_surface')
p.write_text(s)
p=Path('models/deform.py')
s=p.read_text().replace('from .registration import estimate_surface, safe_coefficients','from .mesh import safe_coefficients\nfrom .registration import estimate_surface')
p.write_text(s)
PY
# item_60
python3 - <<'PY'
from pathlib import Path
p=Path('models/silhouette.py')
s=p.read_text().replace('self.faces = paired // 3','self.adjacent_faces = paired // 3').replace('zip(self.faces, paired)','zip(self.adjacent_faces, paired)').replace('first, second = self.faces.T','first, second = self.adjacent_faces.T')
p.write_text(s)
PY
# item_63
python3 - <<'PY'
from pathlib import Path
p=Path('models/silhouette.py')
s=p.read_text()
s=s.replace("""        back = np.zeros(len(probe), dtype=bool)
        back[is_in] = hit[probe[is_in, 1] * width + probe[is_in, 0]] != -1
        coords = np.concatenate((inner[pairs[~back]], outer[pairs[~back]]))
        sign = np.repeat([1., -1.], np.sum(~back))
        choice = np.tile(choice[~back], 2)""","""        back = np.zeros(len(probe), dtype=bool)
        back[is_in] = hit[probe[is_in, 1] * width + probe[is_in, 0]] != -1
        coords = inner[pairs]
        missing = hit[coords[:, 1] * width + coords[:, 0]] == -1
        keep = ~back & missing
        coords, choice = coords[keep], choice[keep]""")
s=s.replace('(sign * distance < 0.)','(distance < 0.)').replace('(np.abs(distance) < .4)','(distance > -.55)').replace('weight = 38. * (1. + (distance[use] / .19)**2)**-1','weight = 24. / (1. + (distance[use] / .24)**2)')
s=s.replace('        inner, outer = self.inside, self.outside','''        # The mask only guarantees the covered pixels. Exterior pixels may be occluded.
        inner, outer = self.inside, self.outside''')
p.write_text(s)
p=Path('models/registration.py')
s=p.read_text().replace("np.clip(np.sqrt(np.mean(residual[inliers]**2)), .006, .019)", "np.clip(np.sqrt(np.mean(residual[inliers]**2)), .0025, .019)")
s=s.replace('np.median(norm) / 5.5, .010, .027','np.median(norm) / 5.5, .003, .027')
p.write_text(s)
PY
# item_68
python3 - <<'PY'
from pathlib import Path
p=Path('models/correspondence.py')
s=p.read_text()
s=s.replace('        best = -1.\n        for i in top:', '''        best = 0.
        first = incident[top[0], 0]
        triangles[j] = first
        for k in range(3):
            weights[j, k] = float(faces[first, k] == top[0])
        for i in top:''')
p.write_text(s)
PY
# item_74
sed -i 's/float(faces\[first, k\] == top\[0\])/1. if faces[first, k] == top[0] else 0./' models/correspondence.py
