"""Causal estimation of pose, sensor calibration and material motion."""

import numpy as np
from scipy.special import ndtr
from scipy.spatial.transform import Rotation

from .correspondence import decode, initial_alignment
from .mesh import intersections, interpolate, mesh_edges
from .silhouette import Silhouette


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

    def fixed_landmarks(self, points, fields, cutoff, use_range=False):
        loc = interpolate(points, self.match_triangles, self.match_weights)
        interpolated = interpolate(fields, self.match_triangles, self.match_weights)
        jac = self.jacobian(loc, interpolated)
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
        return (error * w[:, None]).ravel(), (tangent * w[:, None, None]).reshape(-1, jac.shape[-1])

    def render(self, points):
        return intersections(points, self.faces, self.frame['K'], self.pixels, len(self.depth))

    def surface_terms(self, points, fields, min_cutoff, descriptor, precise=False):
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
        if precise and sigma < .04:
            inliers = np.abs(residual) < max(.025, 3. * sigma)
            if np.any(inliers):
                sigma = np.clip(np.sqrt(np.mean(residual[inliers]**2)), .0025, .019)
            probability = np.exp(-.5 * (residual / sigma)**2)
            wr = np.sqrt(probability / (probability + .001)) / sigma
        else:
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
        sigma_desc = np.clip(np.median(norm) / 5.5, .003, .027)
        wd = (np.ones(len(norm)) if precise else np.sqrt(robust_weights(norm, .38))) / sigma_desc
        return (np.concatenate((residual * wr, (whitening * wd[:, None]).ravel())),
                np.concatenate((zj * wr[:, None],
                                ((chol.transpose(0, 2, 1) @ bary_jac) *
                                 wd[:, None, None]).reshape(-1, jac.shape[-1]))))

    def step(self, error, jac, mode, factor=1.):
        # A small diagonal prior stabilizes the early, partially aligned iterates.
        prior = np.full(jac.shape[1], .035)
        prior[11:11+self.active] = .45 if mode == 'none' else 1.45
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

        current = np.r_[self.s * self.reference_depth, self.bias, self.effective[:self.active]]
        lower = np.r_[.7 * self.reference_depth, np.full(4, -.85), self.lower]
        upper = np.r_[1.4 * self.reference_depth, np.full(4, .85), self.upper]
        bounded = np.arange(6, 11+self.active)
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
        self.apply_step(step, mode)
        return np.max(np.abs(step))

    def apply_step(self, step, mode):
        self.r = Rotation.from_rotvec(step[:3] / 45.).as_matrix() @ self.r
        self.t += step[3:6]
        self.s = np.clip(self.s + step[6] / self.reference_depth, .7, 1.4)
        self.bias += step[7:11]
        self.effective[:self.active] += step[11:11+self.active]
        if mode == 'linear':
            self.sin_cos += step[-6:]
        elif mode == 'phase':
            self.phase += np.clip(step[-3:], -.8, .8)

    def quality(self):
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

    def approximate_tissue(self):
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

    def fit(self, initial=None, *, outline=True, alternate=False):
        if initial is None:
            self.r, self.t, self.s = initial_alignment(
                self.match_points, self.frame['target'], self.match_quality)
        else:
            self.s, r, t = initial
            self.r, self.t = r.copy(), t.copy()
        for iteration in range(16 if alternate else 13):
            x, fields = self.shape('none')
            points = x @ self.r.T + self.t
            r0, j0 = self.fixed_landmarks(points, fields, 4. if iteration < 4 else 1.5,
                                         use_range=iteration < 6 or alternate)
            r1, j1 = self.surface_terms(points, fields, .18 if iteration < 5 else .075, False)
            weight = (4. if alternate else 1.7) if iteration < 6 else 2.5
            self.step(np.r_[r0 * weight, r1], np.concatenate((j0 * weight, j1)), 'none')
        for iteration in range(12):
            x, fields = self.shape('linear')
            points = x @ self.r.T + self.t
            rr, jj = self.surface_terms(points, fields, .065, True)
            r0, j0 = self.fixed_landmarks(points, fields, .75)
            self.step(np.r_[rr, r0 * .8], np.concatenate((jj, j0 * .8)), 'linear')
        self.phase = np.arctan2(self.sin_cos[3:], self.sin_cos[:3])
        silhouette = Silhouette(self.frame) if outline else None
        for iteration in range(24):
            x, fields = self.shape('phase')
            points = x @ self.r.T + self.t
            rr, jj = self.surface_terms(points, fields, .065, True, precise=iteration >= 8)
            if silhouette is not None and iteration >= 6:
                outline_error, outline_jac = silhouette.terms(points, fields, self.jacobian)
                rr, jj = np.r_[rr, outline_error], np.concatenate((jj, outline_jac))
            if self.step(rr, jj, 'phase', factor=.85) < 1e-5 and iteration >= 8:
                break
        self.condition_on_bounds()
        return self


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


def calibration_columns(depth, sensor, reference_depth, columns):
    result = np.zeros((len(depth), columns))
    result[:, 6] = -depth / reference_depth
    result[:, 7:11] = sensor
    return result
