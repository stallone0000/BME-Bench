from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg, splu
from scipy.special import logit, softmax, xlogy


def _differences(size, order, periodic=False):
    """Forward differences, with a stencil that wraps only in phase."""
    count = size if periodic else max(0, size - order)
    starts = np.arange(count)
    coefficients = ([1.0, -1.0], [1.0, -2.0, 1.0],
                    [1.0, -3.0, 3.0, -1.0])[order - 1]
    columns = (starts[:, None] + np.arange(order + 1)) % size
    return sparse.coo_matrix(
        (np.tile(coefficients, count),
         (np.repeat(starts, order + 1), columns.ravel())),
        shape=(count, size),
    ).tocsr()


def _roughness(rows, columns):
    """Penalize curvature and changes in curvature on the cylinder."""
    radial = [sparse.eye(rows, format='csr')]
    phase = [sparse.eye(columns, format='csr')]
    for order in (1, 2, 3):
        radial.append(_differences(rows, order))
        phase.append(_differences(columns, order, periodic=True))

    operators = []
    for order, weight in ((2, 0.3), (3, 1.0)):
        for radial_order in range(order + 1):
            phase_order = order - radial_order
            mixed_weight = (order if 0 < radial_order < order else 1)
            operators.append(np.sqrt(weight * mixed_weight) * sparse.kron(
                radial[radial_order], phase[phase_order], format='csr'))
    differences = sparse.vstack(operators, format='csr')
    return (differences.T @ differences).tocsc()


class _JumpFit:
    """Log site masses and two fields of log edge mobilities."""

    def __init__(self, exposure, counts, trainset):
        n, m = exposure.shape
        self.size = n * m
        grid = np.arange(self.size).reshape(n, m)
        radial_start, radial_end = grid[:-1].ravel(), grid[1:].ravel()
        phase_start = grid.ravel() if m > 1 else np.empty(0, dtype=int)
        phase_end = np.roll(grid, -1, axis=1).ravel() if m > 1 else phase_start
        start = np.concatenate((radial_start, phase_start))
        end = np.concatenate((radial_end, phase_end))
        edge = np.arange(len(start))
        mobility = self.size + edge
        self.groups = [slice(0, self.size), slice(self.size, self.size + len(radial_start))]
        self.penalties = [_roughness(n, m), _roughness(n - 1, m)]
        if m > 1:
            self.groups.append(slice(self.size + len(radial_start), self.size + len(edge)))
            self.penalties.append(_roughness(n, m))
        self.dimension = self.size + len(edge)

        def edge_matrix(first, second, third, row, column):
            values = np.broadcast_to([first, second, third], (len(row), 3))
            return sparse.coo_matrix(
                (values.ravel(), (np.repeat(row, 3), column.ravel())),
                shape=(len(row), self.dimension),
            ).tocsr()

        # A jump from a to b has log rate g_ab + (f_b - f_a)/2.
        forward = edge_matrix(-0.5, 0.5, 1.0, edge,
                              np.column_stack((start, end, mobility)))
        backward = edge_matrix(-0.5, 0.5, 1.0, edge,
                               np.column_stack((end, start, mobility)))
        self.rate_design = sparse.vstack((forward, backward), format='csr')
        self.conductance_design = (forward + backward) * 0.5
        self.times = exposure.ravel()[np.concatenate((start, end))]
        local = counts.reshape(-1, 4)
        self.counts = np.concatenate((
            local[radial_start, 1], local[phase_start, 3],
            local[radial_end, 0], local[phase_end, 2],
        )).astype(float)

        differences = sparse.coo_matrix(
            (np.tile([-1.0, 1.0], len(edge)),
             (np.repeat(edge, 2), np.column_stack((start, end)).ravel())),
            shape=(len(edge), self.size),
        ).tocsr()
        self.interior = slice(m, self.size - m)
        self.gradient = differences[:, self.interior].tocsr()
        self.boundary_difference = np.asarray(differences[:, -m:].sum(axis=1)).ravel()
        sites = trainset.descriptors[:, 0].astype(int) - m
        self.arrivals = np.stack([
            np.bincount(sites, weights=arrivals, minlength=self.size - 2*m)
            for arrivals in trainset.shot_results.T
        ])
        self.total_arrivals = self.arrivals.sum(axis=0)

    def _prior(self, precision):
        return sparse.block_diag(
            [strength * penalty for strength, penalty in zip(precision, self.penalties)],
            format='csc',
        ) + 0.002 * sparse.eye(self.dimension, format='csc')

    def _evaluate(self, parameters, prior, use_launches):
        log_rate = self.rate_design @ parameters
        if np.max(log_rate) > 60:
            return np.inf, None, None, None
        expected = self.times * np.exp(log_rate)
        prior_gradient = prior @ parameters
        value = (expected.sum() - self.counts @ log_rate
                 + 0.5 * (parameters @ prior_gradient))
        gradient = self.rate_design.T @ (expected - self.counts) + prior_gradient
        launch_state = None
        if use_launches:
            log_conductance = self.conductance_design @ parameters
            conductance = np.exp(log_conductance - log_conductance.max())
            laplacian = self.gradient.T @ self.gradient.multiply(conductance[:, None])
            solve = splu(laplacian.tocsc()).solve
            p = solve(-self.gradient.T @ (conductance * self.boundary_difference))
            p = np.clip(p, 1e-10, 1.0 - 1e-10)
            a, b = self.arrivals
            value -= np.sum(xlogy(a, 1.0 - p) + xlogy(b, p))

            # Implicit differentiation of the Dirichlet equation.
            flux = conductance * (self.gradient @ p + self.boundary_difference)
            score = a / (1.0 - p) - b / p
            gradient -= self.conductance_design.T @ (flux * (self.gradient @ solve(score)))
            information = self.total_arrivals / (p * (1.0 - p))
            launch_state = (p, solve, flux, information)
        return value, gradient, expected, launch_state

    def _fit(self, parameters, prior, use_launches, iterations):
        current = self._evaluate(parameters, prior, use_launches)
        for _ in range(iterations):
            value, gradient, expected, launch_state = current
            rate_hessian = self.rate_design.T @ self.rate_design.multiply(expected[:, None])
            local_hessian = (prior + rate_hessian).tocsc()
            local_solve = splu(local_hessian).solve
            if launch_state is None:
                direction = -local_solve(gradient)
            else:
                _, solve, flux, information = launch_state

                def curvature(vector):
                    flux_change = flux * (self.conductance_design @ vector)
                    sensitivity = solve(self.gradient.T @ flux_change)
                    adjoint = solve(information * sensitivity)
                    return (local_hessian @ vector
                            + self.conductance_design.T @ (flux * (self.gradient @ adjoint)))

                shape = local_hessian.shape
                direction, _ = cg(LinearOperator(shape, matvec=curvature), -gradient,
                                  M=LinearOperator(shape, matvec=local_solve),
                                  rtol=0.04, maxiter=24)
            slope = gradient @ direction
            if slope >= -1e-6:
                break
            step = min(1.0, 3.0 / max(np.max(np.abs(direction)), 3.0))
            for _ in range(14):
                candidate = parameters + step * direction
                trial = self._evaluate(candidate, prior, use_launches)
                if trial[0] <= value + 1e-4 * step * slope:
                    parameters, current = candidate, trial
                    break
                step *= 0.5
            else:
                break
        return parameters, current

    def fit(self):
        parameters = np.zeros(self.dimension)
        precision = np.array([3.0, 5.0, 5.0])[:len(self.groups)]
        # Estimate the smoothing strengths from the local observations. Fixed
        # Rademacher probes approximate the effective degrees of freedom of
        # each field under the Poisson curvature at the fitted rates.
        rng = np.random.default_rng(1)
        probes = rng.choice([-1.0, 1.0], size=(self.dimension, 24))
        rate_probes = self.rate_design @ probes
        for iteration in range(5):
            prior = self._prior(precision)
            parameters, (_, _, expected, _) = self._fit(
                parameters, prior, use_launches=False, iterations=16 if iteration == 0 else 7,
            )
            rate_hessian = self.rate_design.T @ self.rate_design.multiply(expected[:, None])
            local_solve = splu((prior + rate_hessian).tocsc()).solve
            response = local_solve(self.rate_design.T @ (expected[:, None] * rate_probes))
            diagonal = np.mean(probes * response, axis=1)
            for index, (group, penalty) in enumerate(zip(self.groups, self.penalties)):
                field = parameters[group]
                roughness = field @ (penalty @ field)
                nullity = min(2, penalty.shape[0])
                effective_size = max(0.0, diagonal[group].sum() - nullity)
                # Weak stabilization when very few rates constrain a field.
                target = (effective_size + 2.0) / (roughness + 0.45)
                target = np.clip(target, 0.16, 220.0)
                precision[index] = np.sqrt(precision[index] * target)

        parameters, (_, _, _, launch_state) = self._fit(
            parameters, self._prior(precision), use_launches=True, iterations=22,
        )
        return parameters[self.interior], launch_state[0]


class Surface(RCModel):
    def train_hook(self, trainset, cv, exposure, counts):
        """Fit one landscape and return its conditional equilibrium mass."""
        n, m = exposure.shape
        log_mass, commitment = _JumpFit(exposure, counts, trainset).fit()
        self.logits = np.zeros(n * m)
        self.logits[m:-m] = logit(commitment)
        return softmax(log_mass).reshape(n - 2, m)

    def _log_prob(self, descriptors, batch_size):
        return self.logits[descriptors[:, 0].astype(int), None]
