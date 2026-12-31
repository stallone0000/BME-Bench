"""Joint inverse model for a single rotational subtraction study."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.linalg import solve
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, diags
from threadpoolctl import threadpool_limits


_POINTER = ct.c_void_p


def address(array):
    return array.ctypes.data


@lru_cache(maxsize=1)
def kernels():
    source = Path(__file__).with_suffix(".cpp")
    with tempfile.TemporaryDirectory(prefix="angiogram-") as folder:
        library = Path(folder) / "reconstruction.so"
        subprocess.run(
            ["g++", "-O3", "-DNDEBUG", "-fopenmp", "-std=c++17", "-shared",
             "-fPIC", "-I/usr/include/eigen3", str(source), "-o", str(library)],
            check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        )
        lib = ct.CDLL(str(library))
    lib.study_new.argtypes = [ct.c_int]*5 + [_POINTER]*6
    lib.study_new.restype = _POINTER
    for name, count in (("study_free", 1), ("study_render", 3), ("study_setup", 6),
                        ("study_adjoint", 4), ("study_normal", 4), ("study_precondition", 3)):
        method = getattr(lib, name)
        method.argtypes = [_POINTER]*count
        method.restype = None
    lib.line_votes.argtypes = [ct.c_int]*3 + [_POINTER]*6
    lib.line_votes.restype = None
    return lib


class AdditiveArtifacts:
    """Profile out the broad field and fit narrow signed detector ridges."""

    def __init__(self, side):
        y, x = np.indices((side, side), dtype=np.float64).reshape(2, -1)
        self.x = x - (side-1)/2
        self.y = y - (side-1)/2
        self.side = side
        fx = (x+.5)/side
        fy = (y+.5)/side
        basis = [np.ones_like(x), 2*fx-1, 2*fy-1, (2*fx-1)*(2*fy-1)]
        penalty = [.02, .05, .05, .15]
        for i in range(9):
            for j in range(9):
                if 0 < i*i+j*j <= 64:
                    basis.append(np.cos(np.pi*i*fx)*np.cos(np.pi*j*fy))
                    penalty.append(.12*(i*i+j*j)**1.55)
        self.basis = np.ascontiguousarray(np.column_stack(basis), dtype=np.float32)
        self.penalty = np.array(penalty)
        self.angles = np.arange(90)*np.pi/90
        self.offset = side
        self.bins = 2*side+2
        distance = (np.cos(self.angles[:, None])*self.x
                    + np.sin(self.angles[:, None])*self.y + self.offset)
        self.index = np.ascontiguousarray(np.floor(distance), dtype=np.int32)
        self.frac = np.ascontiguousarray(distance-self.index)

    def field_system(self, image, weight):
        weighted = self.basis.T * weight.astype(np.float32)
        normal = (weighted @ self.basis).astype(np.float64)
        normal.flat[::len(normal)+1] += self.penalty
        rhs = weighted @ image.astype(np.float32)
        return weighted, normal, rhs

    def background(self, image, weight, lines, system):
        weighted, normal, rhs = system
        if not lines:
            coeff = solve(normal, rhs, assume_a="pos", check_finite=False)
            return self.basis @ coeff
        line_basis = np.column_stack(lines).astype(np.float32)
        cross = weighted @ line_basis
        weighted_lines = line_basis.T * weight.astype(np.float32)
        line_normal = weighted_lines @ line_basis
        line_normal.flat[::len(lines)+1] += .15
        extended = np.block([[normal, cross], [cross.T, line_normal]])
        rhs = np.r_[rhs, weighted_lines @ image.astype(np.float32)]
        coeff = solve(extended, rhs, assume_a="pos", check_finite=False)
        return self.basis @ coeff[:len(normal)] + line_basis @ coeff[len(normal):]

    def ridge(self, image, weight):
        accum = np.zeros((len(self.angles), self.bins))
        count = np.zeros_like(accum)
        kernels().line_votes(len(self.angles), len(image), self.bins,
                             address(self.index), address(self.frac), address(image),
                             address(weight), address(accum), address(count))
        smooth = gaussian_filter1d(accum, .65, axis=1)
        support = gaussian_filter1d(count, .65, axis=1)
        score = np.abs(smooth)/np.sqrt(np.maximum(support, 10))
        score[support < 9] = 0
        angle_id, bin_id = np.unravel_index(np.argmax(score), score.shape)
        angle = self.angles[angle_id]
        offset = bin_id-self.offset

        axis_score = 0.
        axis_line = None
        for coord in (self.x, self.y):
            pixel = (coord+(self.side-1)/2).astype(np.intp)
            norm = np.bincount(pixel, weights=weight)
            values = np.bincount(pixel, weights=weight*image)
            ranked = np.abs(values)/np.sqrt(np.maximum(norm, 12))
            index = np.argmax(ranked)
            if ranked[index] > axis_score:
                axis_score = ranked[index]
                axis_line = pixel == index
        if axis_score < .21 and score[angle_id, bin_id] < .18:
            return None

        def profile(params):
            theta, position, width = params
            c, s = np.cos(theta), np.sin(theta)
            d = (c*x + s*y - position)/width
            line = np.exp(-.5*d*d)
            derivatives = np.stack((line*d*(s*x-c*y)/width, line*d/width, line*d*d/width))
            den = (w*line) @ line + .12
            amplitude = (wy @ line)/den
            return -den*amplitude**2, -2*amplitude*(derivatives @ (wy-amplitude*w*line))

        near = np.abs(np.cos(angle)*self.x+np.sin(angle)*self.y-offset)<5.5
        x, y = self.x[near], self.y[near]
        w = weight[near]
        wy = w*image[near]
        solution = minimize(profile, [angle, offset, .68], jac=True,
                            method="L-BFGS-B",
                            bounds=[(angle-.060, angle+.060), (offset-1.25, offset+1.25), (.45, .90)],
                            options={"maxiter": 14, "ftol": 1e-7})
        if axis_score**2 >= -solution.fun*.98:
            line = axis_line.astype(np.float64)
        else:
            theta, position, width = solution.x
            d = (np.cos(theta)*self.x+np.sin(theta)*self.y-position)/width
            line = np.exp(-.5*d*d)
        amplitude = (weight*image) @ line / (weight*line @ line + .12)
        return line if abs(amplitude) >= .039 else None

    def fit(self, image, footprint, prev, previous_field, detect, early):
        weight = 1/(1+(footprint/(.057 if early else .086))**2)
        weight = np.ascontiguousarray(np.maximum(weight, .012))
        lines = [] if detect else prev
        model = previous_field
        if detect:
            system = self.field_system(image, weight)
            model = self.background(image, weight, lines, system)
            for _ in range(3):
                covered = np.maximum.reduce(lines) if lines else 0.
                resid = np.clip(image-model, -.20, .20)
                line = self.ridge(resid, np.ascontiguousarray(weight*(1-covered**2)))
                if line is None:
                    break
                lines.append(line)
                model = self.background(image, weight, lines, system)
        residual = image-model
        weight *= np.minimum(1, .048/np.maximum(abs(residual), 1e-12))
        return self.background(image, weight, lines, self.field_system(image, weight)), lines


class Acquisition:
    def __init__(self, scan, uv, axial, radial):
        self.image = np.ascontiguousarray(scan["image"].reshape(len(uv), -1))
        self.f, self.n = uv.shape[:2]
        self.k = len(scan["knots"])
        self.h = scan["image"].shape[-1]
        self.branch = scan["branch"]
        self.b = int(self.branch[-1])+1
        self.groups = np.split(np.arange(self.n), np.flatnonzero(np.diff(self.branch))+1)
        self.np = self.n*self.k
        self.geom = self.np+self.b
        self.size = self.geom+4*self.f
        self.arrays = tuple(np.ascontiguousarray(a) for a in
                            (uv, axial, radial, scan["base"], scan["time"], scan["branch"]))

    def regularizer(self):
        """Difference operators on a branch, and weak detector calibration priors."""
        spatial, spatial2, mixed, temporal, temporal3 = [], [], [], [], []
        for group in self.groups:
            p = (group[:, None]*self.k + np.arange(self.k))
            spatial.extend(zip(p[:-1].ravel(), p[1:].ravel()))
            spatial2.extend(zip(p[:-2].ravel(), p[1:-1].ravel(), p[2:].ravel()))
            mixed.extend(zip(p[:-1, :-1].ravel(), p[1:, :-1].ravel(),
                             p[:-1, 1:].ravel(), p[1:, 1:].ravel()))
            temporal.extend(zip(p[:, :-2].ravel(), p[:, 1:-1].ravel(), p[:, 2:].ravel()))
            temporal3.extend(zip(p[:, :-3].ravel(), p[:, 1:-2].ravel(),
                                 p[:, 2:-1].ravel(), p[:, 3:].ravel()))
        g = np.arange(self.geom, self.size).reshape(-1, 4)
        calibration = list(zip(g[:-1].ravel(), g[1:].ravel()))

        def operator(indices, coefficients):
            if len(indices) == 0:
                return csr_matrix((0, self.size))
            indices = np.array(indices)
            count, order = indices.shape
            return csr_matrix((np.tile(coefficients, count),
                               (np.arange(count).repeat(order), indices.ravel())),
                              shape=(count, self.size))

        return (operator(spatial, [-1, 1]), operator(spatial2, [1, -2, 1]),
                operator(mixed, [1, -1, -1, 1]), operator(temporal, [1, -2, 1]),
                operator(temporal3, [-1, 3, -3, 1]), operator(calibration, [-1, 1]))

    def estimate(self):
        p = np.zeros((self.n, self.k))
        r = np.ones(self.b)
        d = np.zeros((self.f, 2))
        if not np.any(self.image):
            return p, r, d
        lib = kernels()
        handle = lib.study_new(self.f, self.n, self.k, self.h, self.b,
                               *map(address, self.arrays))
        try:
            with threadpool_limits(limits=1, user_api="blas"):
                result = self._optimize(lib, handle)
        finally:
            lib.study_free(handle)
        return (result[:self.np].reshape(self.n, self.k), result[self.np:self.geom],
                result[self.geom:].reshape(self.f, 4)[:, :2].copy())

    def _optimize(self, lib, handle):
        size = self.size
        x = np.r_[np.full(self.np, .045), np.ones(self.b),
                  np.tile([0., 0., .20, .20], self.f)]
        target = np.r_[np.zeros(self.np), x[self.np:]]
        lower = np.r_[np.zeros(self.np), np.full(self.b, .6),
                      np.tile([-2., -2., .02, .02], self.f)]
        upper = np.r_[np.full(self.np, .8), np.full(self.b, 1.4),
                      np.tile([2., 2., .46, .46], self.f)]
        artifact = AdditiveArtifacts(self.h)
        trial = np.empty_like(self.image)
        pred = np.empty_like(self.image)
        # Static support gives streak finding a view of the bare detector.
        support = x.copy()
        support[:self.np] = .17
        lib.study_render(handle, address(support), address(pred))
        support = pred.copy()
        lib.study_render(handle, address(x), address(pred))
        operators = self.regularizer()
        lines = [[] for _ in range(self.f)]
        additive = np.zeros_like(self.image)
        groups = [np.r_[(group[:, None]*self.k+np.arange(self.k)).ravel(), self.np+b]
                  for b, group in enumerate(self.groups)]
        diagonal = np.empty(size)
        frames = self.image.reshape(self.f, self.h, self.h)
        footprint = support.reshape(frames.shape)
        bare = np.maximum(footprint[:, :, 1:], footprint[:, :, :-1]) < .035
        # The median absolute difference of independent standard Gaussians is 0.95387255.
        differences = abs(np.diff(frames, axis=2))
        noise = np.array([
            np.median(delta[mask] if mask.sum() > 150 else delta)/.95387255
            for delta, mask in zip(differences, bare)
        ])
        noise = np.clip(noise, .018, .026)
        precision = (.022/noise[:, None])**2

        for iteration in range(11):
            early = iteration < 3
            detect = iteration in (0, 3, 7)
            for t in range(self.f):
                footprint = support[t] if early else np.maximum(.25*support[t], pred[t])
                additive[t], lines[t] = artifact.fit(self.image[t]-pred[t], footprint,
                                                       lines[t], additive[t], detect, early)
            residual = self.image-additive-pred
            threshold = (.11 if iteration == 0 else (.075 if iteration < 3 else 2.3*noise[:, None]))
            weight = precision*np.minimum(1., threshold/np.maximum(abs(residual), 1e-12))

            # Reweight curvature to retain sharp passage fronts and focal attenuation.
            offsets = x[:self.np].reshape(self.n, self.k)
            nearby_peak = np.maximum.reduce((offsets[:, :-2], offsets[:, 1:-1], offsets[:, 2:])).ravel()
            quiet_curvature = .09/(1+(nearby_peak/.065)**4)
            temporal_curvature = abs(operators[3] @ x)
            spatial_curvature = abs(operators[1] @ x)
            diffusion = abs(operators[0] @ x)
            calibration_diff = abs(operators[-1] @ x)
            intensity_penalty = .003 + .032/(1+(x[:self.np]/.038)**2)
            ridge = np.r_[intensity_penalty, np.full(self.b, .008),
                          np.tile([.001, .001, .013, .018], self.f)]
            prior = diags(ridge).tocsr()
            strengths = (
                .15 + .26/(1+(diffusion/.018)**2),
                2.0 + 3.0/(1+(spatial_curvature/.018)**2),
                .07,
                .002 + (.042+quiet_curvature)/(1+(temporal_curvature/.029)**2),
                .0006,
                np.tile([.005, .005, .065, .085], self.f-1)
                / np.sqrt(1+(calibration_diff/np.tile([.45, .45, .10, .10], self.f-1))**2),
            )
            for op, strength in zip(operators, strengths):
                prior += op.T @ op.multiply(np.broadcast_to(strength, (op.shape[0],))[:, None])
            damping = np.r_[np.full(self.np, .16 if iteration == 0 else .012),
                            np.full(self.b, .27 if iteration == 0 else .020),
                            np.tile([.06, .06, .085, .085], self.f)
                            * (2 if iteration == 0 else .35)]
            block_prior = prior + diags(damping)
            blocks = np.concatenate([block_prior[g][:, g].toarray().ravel() for g in groups])
            channel_diag = np.ascontiguousarray(block_prior.diagonal()[self.geom:])
            lib.study_setup(handle, address(x), address(weight), address(blocks),
                            address(channel_diag), address(diagonal))
            gradient = np.empty(size)
            lib.study_adjoint(handle, address(x), address(residual), address(gradient))
            gradient += ridge*target-prior @ x

            step = self._quadratic_step(lib, handle, x, gradient, block_prior,
                                        diagonal, lower, upper, 17 if early else 22)
            center = prior @ x - ridge*target
            old_value = self._loss(residual, threshold, precision)
            for scale in (1., .5, .25, .125):
                candidate = np.clip(x+scale*step, lower, upper)
                lib.study_render(handle, address(candidate), address(trial))
                delta = candidate-x
                new_value = self._loss(self.image-additive-trial, threshold, precision)
                new_value += center @ delta + .5*(delta @ (prior @ delta))
                if new_value < old_value:
                    change = np.max(abs(delta))
                    x = candidate
                    pred, trial = trial, pred
                    break
            else:
                lib.study_render(handle, address(x), address(pred))
                change = 0.
            if iteration >= 8 and change < .002:
                break
        return x

    @staticmethod
    def _loss(residual, threshold, precision):
        a = np.abs(residual)
        capped = np.minimum(a, threshold)
        return np.sum(precision*capped*(a-.5*capped))

    @staticmethod
    def _quadratic_step(lib, handle, x, gradient, prior, diagonal, lower, upper, iterations):
        """Projected, preconditioned conjugate directions for the local quadratic."""
        lo, hi = lower-x, upper-x
        step = np.zeros_like(x)
        residual = gradient.copy()
        normal = np.empty_like(x)
        z = np.empty_like(x)
        last_direction = np.zeros_like(x)
        last_energy = 1.
        last_free = np.zeros_like(x, dtype=bool)
        for j in range(iterations):
            free = ~(((step <= lo+1e-10) & (residual < 0.))
                     | ((step >= hi-1e-10) & (residual > 0.)))
            projected = np.where(free, residual, 0.)
            if np.max(abs(projected)/np.sqrt(diagonal)) < .0014:
                break
            lib.study_precondition(handle, address(projected), address(z))
            z[~free] = 0.
            energy = projected @ z
            unchanged = np.array_equal(last_free, free)
            direction = z + (energy/last_energy if unchanged else 0.)*last_direction
            # A preconditioned direction can point outside the feasible box.
            direction[((step <= lo+1e-10) & (direction < 0.))
                      | ((step >= hi-1e-10) & (direction > 0.))] = 0.
            slope = direction @ residual
            if slope <= 0.:
                direction = projected/diagonal
                slope = direction @ residual
            lib.study_normal(handle, address(x), address(direction), address(normal))
            normal += prior @ direction
            curvature = direction @ normal
            alpha = slope/max(curvature, 1e-15)
            new_step = np.clip(step+alpha*direction, lo, hi)
            hit = np.any((step+alpha*direction < lo) | (step+alpha*direction > hi))
            if hit:
                delta = new_step-step
                lib.study_normal(handle, address(x), address(delta), address(normal))
                residual -= normal+prior @ delta
                last_free.fill(False)
            else:
                residual -= alpha*normal
                last_free = free
            step = new_step
            last_direction = direction
            last_energy = max(energy, 1e-15)
        return step
