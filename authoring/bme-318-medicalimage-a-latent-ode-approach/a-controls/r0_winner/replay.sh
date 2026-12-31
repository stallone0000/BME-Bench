set -eu
python3 - <<'PY'
from pathlib import Path
p=Path('modules.py')
s=p.read_bytes()
marker=b'# --- posterior extension ---\n'
p.write_bytes(s[:s.index(marker)+len(marker)])
PY
cat >> modules.py <<'PY'
from scipy.linalg import null_space, solve
from threadpoolctl import threadpool_limits


class _AcquisitionFit:
    """Joint mesh and clock fit with local Gaussian nuisance terms."""

    def __init__(self, case):
        self.bank = case["bank"]
        self.times = case["times"]
        self.mean = case["mean"].ravel()
        self.nt = len(self.times)
        sine = np.sin(2 * np.pi * self.times)
        cosine = np.cos(2 * np.pi * self.times)
        self.clock_basis = np.stack((np.ones(self.nt), sine), axis=-1)
        self.pose_basis = np.column_stack((self.clock_basis, cosine))
        self.zero_sum = null_space(np.ones((1, R)))

        # The local coordinates are the eight field coefficients in each
        # chamber, then translations in mm and rotation in units of 1/40 rad.
        ed = case["ed"][:, :N].reshape(2, R, A, 3).transpose(1, 0, 2, 3)
        fields = case["fields"][:N].reshape(R, A, 3, 8)
        design = np.zeros((R, 2, A, 3, 20))
        design[:, 0, :, :, :8] = fields
        design[:, 1, :, :, 8:16] = fields
        design[..., 16:19] = np.eye(3)
        design[..., 19] = ed[..., [1, 0, 2]] * [-.025, .025, 0.]
        self.design = design.reshape(R, 2*A*3, 20)
        obs = case["xyz"].reshape(self.nt, 2, R, A, 3).transpose(2, 0, 1, 3, 4)
        self.visible = np.isfinite(obs[..., 0])
        self.obs = np.where(self.visible[..., None], obs - ed[:, None], 0.)
        self.obs = self.obs.reshape(R, self.nt, 2*A*3)

        self.pose_index = 48 + np.arange(R*12).reshape(R, 12)
        self.local_index = np.column_stack((
            np.broadcast_to(np.arange(48), (R, 48)), self.pose_index,
            120 + np.arange(R*2).reshape(R, 2),
        ))
        self.gauge = np.zeros((132, 130))
        self.gauge[:120, :120] = np.eye(120)
        self.gauge[120:, 120:] = np.kron(self.zero_sum, np.eye(2))
        code_sd = np.broadcast_to(case["scale"], (2, 8, 3)).copy()
        code_sd[:, :3, :] *= [[2.4, 1.6, 1.6], [2., 1.6, 1.6], [1.5, 1.3, 1.3]]
        self.prior = np.r_[1 / code_sd.ravel()**2,
                           np.tile(np.repeat([3., 3., 3., 1.8], 3), R)**-2,
                           np.tile([.052, .037], R-1)**-2]
        self.center = np.r_[self.mean, np.zeros(82)]

        self.linear_jac = np.zeros((R, self.nt, 20, 62))
        feature = np.arange(16)
        self.linear_jac[:, :, 16 + np.arange(4)[:, None],
                        48 + np.arange(12).reshape(4, 3)] = self.pose_basis[:, None, :]
        self.features = feature

    def model(self, x, jacobian=False):
        clocks = self.zero_sum @ x[120:].reshape(R-1, 2)
        phases = self.times + clocks @ self.clock_basis.T
        fraction = (phases % 1.) * P
        knot = fraction.astype(int)
        start = self.bank[knot % P]
        slope = self.bank[(knot + 1) % P] - start
        drive = start + (fraction - knot)[..., None] * slope
        coeff = x[:48].reshape(16, 3)
        motion = drive @ coeff.T
        pose = self.pose_basis @ x[48:120].reshape(R, 4, 3).transpose(0, 2, 1)
        model = np.concatenate((motion, pose), axis=-1)
        if not jacobian:
            return model
        jac = self.linear_jac
        jac[:, :, self.features[:, None],
            np.arange(48).reshape(16, 3)] = drive[:, :, None, :]
        jac[:, :, :16, 60:] = (P * slope @ coeff.T)[..., None] * self.clock_basis[:, None, :]
        return model, jac

    def raw_statistics(self, weights):
        weighted = self.design[:, None] * np.repeat(weights.reshape(R, self.nt, 2*A), 3, axis=-1)[..., None]
        transpose = self.design[:, None].swapaxes(-1, -2)
        return transpose @ weighted, (weighted.swapaxes(-1, -2) @ self.obs[..., None])[..., 0]

    def statistics(self, weights, model, jump_prior):
        precision, rhs = self.raw_statistics(weights)

        # Integrate one independent radial offset per contour.
        radial = [0, 8]
        radial_columns = precision[..., radial].copy()
        radial_variance = 1. / (precision[..., radial, radial] + .65**-2)
        radial_projection = radial_columns * radial_variance[..., None, :]
        precision -= radial_projection @ radial_columns.swapaxes(-1, -2)
        radial_rhs = rhs[..., radial]
        rhs -= (radial_projection @ radial_rhs[..., None])[..., 0]

        # A mixture for the frame translation preserves relative shape even
        # when the slice tracker jumps. Use the current fit to assign its
        # posterior probability, and marginalize both translation hypotheses.
        trans = slice(16, 19)
        columns = precision[..., trans].copy()
        covariance = np.linalg.inv(precision[..., trans, trans] + np.eye(3) / 4.**2)
        projection = columns @ covariance
        residual = rhs - (precision @ model[..., None])[..., 0]
        shift = (covariance @ residual[..., trans, None])[..., 0]
        gain = np.sum(residual[..., trans] * shift, axis=-1)
        _, logdet = np.linalg.slogdet(covariance / 4.**2)
        logits = np.log(jump_prior / (1. - jump_prior)) + .5 * (logdet + gain)
        probability = 1. / (1. + np.exp(-np.clip(logits, -50., 50.)))

        local_model = model.copy()
        local_model[..., trans] += probability[..., None] * shift
        radial_fit = radial_variance * (radial_rhs - (
            radial_columns.swapaxes(-1, -2) @ local_model[..., None])[..., 0])
        local_model[..., radial] += radial_fit

        weighted_projection = probability[..., None, None] * projection
        precision -= weighted_projection @ columns.swapaxes(-1, -2)
        rhs -= (weighted_projection @ rhs[..., trans, None])[..., 0]
        return precision, rhs, local_model

    def optimize(self, x, precision, rhs, steps):
        def loss_change(diff, residual):
            return float(np.sum(diff * ((precision @ diff[..., None])[..., 0] + 2 * residual)))

        for _ in range(steps):
            fitted, jac = self.model(x, jacobian=True)
            residual = (precision @ fitted[..., None])[..., 0] - rhs
            local_grad = np.sum((jac.swapaxes(-2, -1) @ residual[..., None])[..., 0], axis=1)
            local_hess = np.sum(jac.swapaxes(-2, -1) @ (precision @ jac), axis=1)
            grad = np.zeros(132)
            hess = np.zeros((132, 132))
            for indices, gradient, hessian in zip(self.local_index, local_grad, local_hess):
                grad[indices] += gradient
                hess[np.ix_(indices, indices)] += hessian
            grad = self.gauge.T @ grad + self.prior * (x - self.center)
            hess = self.gauge.T @ hess @ self.gauge
            hess.flat[::131] += self.prior
            update = solve(hess, -grad, assume_a="pos", check_finite=False)
            delta_clock = self.zero_sum @ update[120:].reshape(R-1, 2)
            step = min(1., .035 / max(1.e-12, np.max(np.abs(delta_clock))))
            current_prior = self.prior * (x - self.center)
            while step >= 1./128:
                change = step * update
                trial = x + change
                if np.max(np.abs(self.zero_sum @ trial[120:].reshape(R-1, 2))) < .145:
                    cost_delta = loss_change(self.model(trial) - fitted, residual)
                    cost_delta += np.dot(change, 2 * current_prior + self.prior * change)
                    if cost_delta < 0.:
                        x = trial
                        break
                step *= .5
            if step < 1./128 or np.linalg.norm(step * update) < .001:
                break
        return x

    def fit(self):
        x = self.center.copy()
        noise = .60
        weights = self.visible / noise**2
        # Begin with a loose pose likelihood, then identify abrupt errors
        # against the fitted smooth pose and contour motion.
        for iteration in range(16):
            precision, rhs, _ = self.statistics(weights, self.model(x), .06 if iteration else .015)
            updated = self.optimize(x, precision, rhs, 7 if iteration < 3 else 4)
            _, _, local_model = self.statistics(weights, self.model(updated), .06)
            residual = (self.obs - (self.design[:, None] @ local_model[..., None])[..., 0])
            residual = residual.reshape(R, self.nt, 2, A, 3)
            length_sq = np.sum(residual**2, axis=-1)
            if iteration >= 2 and np.any(self.visible):
                measured_noise = np.sqrt(np.median(length_sq[self.visible]) / 2.366)
                noise = np.clip(measured_noise * 1.055, .39, .85)
            # Gaussian inlier likelihood with a broad component for displaced
            # arcs. A nearby large, aligned residual raises the local odds.
            adjacency = np.zeros_like(length_sq)
            for direction in (-1, 1):
                neighbor = np.roll(residual, direction, axis=-2)
                aligned = np.sum(residual * neighbor, axis=-1)
                adjacency = np.maximum(adjacency, np.where(
                    np.roll(self.visible, direction, axis=-1), aligned, 0.))
            logits = (-8.0 + .5 * length_sq * (noise**-2 - 4.**-2)
                      + np.clip(adjacency / (2.5 * noise**2) - 1.5, 0., 3.5))
            outlier = 1. / (1. + np.exp(-np.clip(logits, -50., 50.)))
            weights = self.visible * ((1. - outlier) / noise**2 + outlier / 4.**2)
            if iteration >= 6 and np.linalg.norm(updated - x) < .004:
                x = updated
                break
            x = updated
        return x[:48].reshape(2, 8, 3), self.zero_sum @ x[120:].reshape(R-1, 2)


def _valid_code(case, code):
    """Keep the fitted cine inside the volume and face-orientation limits."""
    times = np.arange(32) / 32.
    faces = topology()

    def valid(chamber, coefficients):
        mesh = decode(case["ed"][chamber:chamber+1], case["fields"],
                      case["bank"], coefficients[None], times)[:, 0]
        a, b, c = mesh[:, faces].transpose(2, 0, 1, 3)
        volume = np.sum(a * np.cross(b, c), axis=(1, 2)) / 6000.
        area = np.cross(b - a, c - a)
        ef = 1. - volume.min() / volume[0]
        return (volume.min() >= 12. and .10 <= ef <= .86
                and np.all(np.sum(area * area[0], axis=-1) > .04 * np.sum(area[0]**2, axis=-1)))

    for chamber in range(2):
        if valid(chamber, code[chamber]):
            continue
        nominal = case["mean"][chamber]
        for scale in (1., .85, .7, .55, .4, .3, .2, 1.2, 1.4):
            anchor = scale * nominal
            if valid(chamber, anchor):
                break
        else:
            continue
        lower, upper = 0., 1.
        for _ in range(22):
            middle = (lower + upper) / 2.
            if valid(chamber, anchor + middle * (code[chamber] - anchor)):
                lower = middle
            else:
                upper = middle
        code[chamber] = anchor + lower * (code[chamber] - anchor)
    return code


class PosteriorEncoder(nn.Module):
    def forward(self, case):
        """Estimate synchronized ventricular motion and centered slice clocks."""
        with threadpool_limits(limits=1, user_api="blas"):
            code, clocks = _AcquisitionFit(case).fit()
            return _valid_code(case, code), clocks
PY

python3 - <<'PY'
from pathlib import Path
p=Path('modules.py')
s=p.read_text().replace('        self.design = design.reshape(R, 2*A*3, 20)','''        self.design = design.reshape(R, 2*A*3, 20)
        self.edge_design = (design - np.roll(design, -1, axis=2)).reshape(R, 2*A*3, 20)''').replace('        self.obs = self.obs.reshape(R, self.nt, 2*A*3)','''        self.edge_obs = (self.obs - np.roll(self.obs, -1, axis=3)).reshape(R, self.nt, 2*A*3)
        self.obs = self.obs.reshape(R, self.nt, 2*A*3)''')
start=s.index('    def raw_statistics(')
end=s.index('        # Integrate',start)
s=s[:start]+'''    def raw_statistics(self, weights, edges):
        def accumulate(design, observations, precision):
            weighted = design[:, None] * np.repeat(precision.reshape(R, self.nt, 2*A), 3, axis=-1)[..., None]
            transpose = design[:, None].swapaxes(-1, -2)
            return transpose @ weighted, (weighted.swapaxes(-1, -2) @ observations[..., None])[..., 0]

        precision, rhs = accumulate(self.design, self.obs, weights)
        if edges is not None:
            edge_precision, edge_rhs = accumulate(self.edge_design, self.edge_obs, edges)
            precision += edge_precision
            rhs += edge_rhs
        return precision, rhs

    def statistics(self, weights, edges, model, jump_prior):
        precision, rhs = self.raw_statistics(weights, edges)

'''+s[end:]
s=s.replace('        weights = self.visible / noise**2','        weights = self.visible / noise**2\n        edges = None').replace('self.statistics(weights, self.model(', 'self.statistics(weights, edges, self.model(')
s=s.replace('            if iteration >= 6', '''            # Retain some relative shape information inside coherent
            # displaced arcs, using differences that cancel their translation.
            difference = residual - np.roll(residual, -1, axis=-2)
            agreement = np.exp(-np.sum(difference**2, axis=-1) / (8. * noise**2))
            paired = self.visible & np.roll(self.visible, -1, axis=-1)
            edges = (.31 / noise**2 * paired * outlier
                     * np.roll(outlier, -1, axis=-1) * agreement)
            if iteration >= 6''')
p.write_text(s)
PY

sed -i 's/\[3\., 3\., 3\., 1\.8\]/[1.95, 1.95, 1.95, 1.45]/; s/\[\.052, \.037\]/[.045, .034]/' modules.py
python3 - <<'PY'
from pathlib import Path
p=Path('modules.py')
s=p.read_text()
s=s.replace('        self.features = feature','''        self.features = feature
        self.clock_limits = np.tile([.08, .06], R)
        self.clock_precision = .006**-2''')
s=s.replace('        for _ in range(steps):\n            fitted', '''        def clock_excess(values):
            flat = (self.zero_sum @ values[120:].reshape(R-1, 2)).ravel()
            return flat - np.clip(flat, -self.clock_limits, self.clock_limits)

        for _ in range(steps):
            fitted''')
s=s.replace('            grad = self.gauge.T @ grad + self.prior * (x - self.center)', '''            excess = clock_excess(x)
            grad[120:] += self.clock_precision * excess
            clock_diagonal = 120 + np.arange(2*R)
            hess[clock_diagonal, clock_diagonal] += self.clock_precision * (excess != 0.)
            grad = self.gauge.T @ grad + self.prior * (x - self.center)''')
s=s.replace('                    if cost_delta < 0.:','''                    trial_excess = clock_excess(trial)
                    cost_delta += self.clock_precision * (
                        np.dot(trial_excess, trial_excess) - np.dot(excess, excess))
                    if cost_delta < 0.:''')
s=s.replace('        # Begin with a loose pose likelihood, then identify abrupt errors\n        # against the fitted smooth pose and contour motion.','''        # Fit smooth pose and motion jointly, then use the residuals to
        # update the probabilities of frame jumps and displaced arcs.''')
p.write_text(s)
PY

python3 - <<'PY'
from pathlib import Path
p=Path('modules.py')
s=p.read_text()
s=s.replace('''    def valid(chamber, coefficients):
        mesh = decode(case["ed"][chamber:chamber+1], case["fields"],
                      case["bank"], coefficients[None], times)[:, 0]
        a, b, c = mesh[:, faces].transpose(2, 0, 1, 3)
        volume = np.sum(a * np.cross(b, c), axis=(1, 2)) / 6000.
        area = np.cross(b - a, c - a)
        ef = 1. - volume.min() / volume[0]
        return (volume.min() >= 12. and .10 <= ef <= .86
                and np.all(np.sum(area * area[0], axis=-1) > .04 * np.sum(area[0]**2, axis=-1)))
''','''    def geometry(chamber, coefficients):
        mesh = decode(case["ed"][chamber:chamber + 1], case["fields"],
                      case["bank"], coefficients[None], times)[:, 0]
        a, b, c = mesh[:, faces].transpose(2, 0, 1, 3)
        volume = np.sum(a * np.cross(b, c), axis=(1, 2)) / 6000.
        area = np.cross(b - a, c - a)
        return volume, area

    def valid(chamber, coefficients):
        volume, area = geometry(chamber, coefficients)
        ef = 1. - volume.min() / volume[0]
        return (volume.min() >= 12. and .10 <= ef <= .86
                and np.all(np.sum(area * area[0], axis=-1) > .04 * np.sum(area[0]**2, axis=-1)))

    def radial_anchor(chamber):
        # A small pure radial contraction is a backup for reference
        # anatomies close to the minimum-volume limit.
        reference = np.zeros((8, 3))
        base = geometry(chamber, reference)[0][0]
        target = (.90 * base + max(.84 * base, 12.)) / 2.
        for magnitude in (2., 4., 8., 16., 32., 64.):
            reference[0, 0] = magnitude
            if geometry(chamber, reference)[0].min() <= target:
                break
        low, high = 0., reference[0, 0]
        for _ in range(28):
            reference[0, 0] = (low + high) / 2.
            if geometry(chamber, reference)[0].min() < target:
                high = reference[0, 0]
            else:
                low = reference[0, 0]
        return reference
''').replace('''        else:
            continue
        lower, upper = 0., 1.''','''        else:
            anchor = radial_anchor(chamber)
            if not valid(chamber, anchor):
                continue
        lower, upper = 0., 1.''')
p.write_text(s)
PY

