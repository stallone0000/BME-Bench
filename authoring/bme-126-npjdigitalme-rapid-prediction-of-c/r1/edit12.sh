cat >> activation_fit.py <<'EOF'


def fit_slowness(wall, model, sources, initial, iterations, shrink=0.0):
    def objective(slowness):
        arrivals, features = wall.arrivals(slowness, sources)
        scores, slopes, _, _ = model.evaluate(arrivals)
        deviation = slowness - slowness.mean()
        return (-scores.sum() + shrink * (deviation @ deviation),
                -np.einsum("mb,mbk->k", slopes, features) + 2 * shrink * deviation)

    result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                      bounds=[(MIN_SLOWNESS, MAX_SLOWNESS)] * 6,
                      options={"maxiter": iterations, "ftol": 2.e-10,
                               "gtol": 0.002, "maxls": 30})
    return result.x, -result.fun


class OffsetField:
    """Gaussian spatial prior with per-contact likelihoods supplied by quadrature."""

    def __init__(self, xyz, means, variances):
        self.distance2 = cdist(xyz, xyz, "sqeuclidean")
        n = len(xyz)
        self.site_precision = np.zeros(n)
        self.site_linear = np.zeros(n)
        self.mean = np.zeros(n)
        self.sigma = np.full(n, 8.)
        good = variances < 5
        if np.count_nonzero(good) < 12:
            self.covariance = self.kernel(4., 9., 3.)
        else:
            squared_distances = self.distance2[np.ix_(good, good)]
            values = means[good]
            measurement = np.maximum(variances[good], 0.12)

            def objective(params):
                spatial, length, nugget = np.exp(params)
                correlation = spatial ** 2 * np.exp(-squared_distances / (2 * length ** 2))
                covariance = correlation + 9.
                covariance.flat[::len(values) + 1] += nugget ** 2 + measurement
                cholesky = cho_factor(covariance, lower=True, check_finite=False)
                inverse = cho_solve(cholesky, np.eye(len(values)), check_finite=False)
                alpha = inverse @ values
                score = 0.5 * (values @ alpha) + np.log(np.diag(cholesky[0])).sum()
                residual = inverse - np.outer(alpha, alpha)
                slopes = np.array([
                    np.sum(residual * correlation),
                    0.5 * np.sum(residual * correlation * squared_distances / length ** 2),
                    nugget ** 2 * np.trace(residual),
                ])
                regularizer = (params - np.log([4., 10., 2.5])) / [1.3, 0.6, 1.2]
                return score + 0.5 * (regularizer @ regularizer), (
                    slopes + regularizer / [1.3, 0.6, 1.2]
                )

            fit = minimize(
                objective, np.log([4., 10., 2.5]), jac=True, method="L-BFGS-B",
                bounds=np.log([[0.3, 13.], [3.5, 26.], [0.7, 10.]]),
                options={"maxiter": 35},
            )
            self.covariance = self.kernel(*np.exp(fit.x))
        self.precision = cho_solve(cho_factor(self.covariance, lower=True),
                                   np.eye(n), check_finite=False)

    def kernel(self, spatial, length, nugget):
        covariance = 9. + spatial ** 2 * np.exp(-self.distance2 / (2 * length ** 2))
        covariance.flat[::len(covariance) + 1] += nugget ** 2
        return covariance

    def update(self, model, arrivals, damping=0.7):
        for _ in range(3):
            _, _, post_mean, post_var = model.evaluate(arrivals, moments=True)
            cavity_precision = 1. / self.sigma ** 2
            new_precision = 1. / post_var - cavity_precision
            new_linear = post_mean / post_var - self.mean * cavity_precision
            # Broad or multimodal posteriors carry little information about
            # nearby contacts. Use only positive Gaussian site precisions.
            informative = new_precision > 0.01
            new_precision = np.where(informative, new_precision, 0.)
            new_linear = np.where(informative, new_linear, 0.)
            self.site_precision += damping * (new_precision - self.site_precision)
            self.site_linear += damping * (new_linear - self.site_linear)
            combined = self.precision.copy()
            combined.flat[::len(combined) + 1] += self.site_precision
            posterior = cho_solve(cho_factor(combined, lower=True), np.eye(len(combined)),
                                  check_finite=False)
            full_mean = posterior @ self.site_linear
            full_precision = 1. / posterior.diagonal()
            marginal_precision = np.maximum(full_precision - self.site_precision, 1.e-6)
            self.mean = (full_mean * full_precision - self.site_linear) / marginal_precision
            self.sigma = np.sqrt(1. / marginal_precision)
            model.offset_prior(self.mean, self.sigma)

    def apply(self, model):
        model.offset_prior(self.mean, self.sigma)


def infer(case, coeff):
    with threadpool_limits(limits=1):
        return fit_subject(case, Wall(case, coeff))


def fit_subject(case, wall):
    probes = case["probes"]
    foci = case["foci"]
    picks = case["picks"]
    reference = wall.distances(np.ones(6), probes)[:, case["contacts"]].T
    useful = reference > 10
    observed = np.median(picks[:, 1:, :], axis=-1) - 6
    scale = np.median(observed[useful] / reference[useful]) if useful.any() else 1.
    slowness = np.full(6, np.clip(scale, MIN_SLOWNESS, MAX_SLOWNESS))
    p, dropout = .5, .13
    for blur, steps in [(7., 45), (2.5, 48), (0.85, 55)]:
        model = Deflections(picks[:, 1:], blur, p, dropout)
        slowness, _ = fit_slowness(wall, model, probes, slowness, steps, shrink=.13)
        p, dropout = model.rates(wall.arrivals(slowness, probes)[0])
        model.set_rates(p, dropout)
        slowness, _ = fit_slowness(wall, model, probes, slowness, steps // 2, shrink=.13)
        p, dropout = model.rates(wall.arrivals(slowness, probes)[0])

    model = Deflections(picks, 1.75, p, dropout)
    probe_times = wall.arrivals(slowness, probes)[0]
    focus_times = 6 + wall.distances(slowness, foci)[:, case["contacts"]]
    arrivals = np.column_stack((focus_times[0], probe_times))
    scores = np.empty(len(foci))
    for index, times in enumerate(focus_times):
        arrivals[:, 0] = times
        scores[index] = model.evaluate(arrivals)[0].sum()
    ranking = np.argsort(-scores, kind="stable")
    candidates = []
    for index in ranking[:10]:
        if len(candidates) >= 4 and scores[ranking[0]] - scores[index] > 37:
            break
        sources = np.r_[foci[index], probes]
        fitted, score = fit_slowness(wall, model, sources, slowness, 35, shrink=.07)
        candidates.append((score, sources, fitted))
    candidates.sort(key=lambda result: -result[0])

    model = Deflections(picks, 0.60, p, dropout)
    refined = []
    for _, sources, fitted in candidates[:5]:
        fitted, score = fit_slowness(wall, model, sources, fitted, 50)
        refined.append((score, sources, fitted))
    refined.sort(key=lambda result: -result[0])
    _, sources, fitted = refined[0]
    arrivals = wall.arrivals(fitted, sources)[0]
    p, dropout = model.rates(arrivals)
    model.set_rates(p, dropout)
    fitted, _ = fit_slowness(wall, model, sources, fitted, 30)
    arrivals = wall.arrivals(fitted, sources)[0]
    _, _, means, variances = model.evaluate(arrivals, moments=True)
    offset = OffsetField(case["xyz"][case["contacts"]], means, variances)
    offset.update(model, arrivals)

    # Resolve close foci under the same offset prior and likelihood.
    model = Deflections(picks, 0.30, p, dropout)
    offset.apply(model)
    close = []
    for score, candidate, start in refined[:3]:
        if refined[0][0] - score > 23:
            break
        if candidate[0] == sources[0]:
            start = fitted
        start, value = fit_slowness(wall, model, candidate, start, 45)
        close.append((value, candidate, start))
    _, sources, fitted = max(close, key=lambda result: result[0])
    arrivals = wall.arrivals(fitted, sources)[0]
    offset.update(model, arrivals)
    p, dropout = model.rates(arrivals)

    model = Deflections(picks, 0.13, p, dropout)
    offset.apply(model)
    for _ in range(3):
        fitted, _ = fit_slowness(wall, model, sources, fitted, 45)
        arrivals = wall.arrivals(fitted, sources)[0]
        offset.update(model, arrivals)
    probabilities = model.probabilities(arrivals)
    ranks = probabilities[..., 4:].argmax(axis=-1)
    confidence = np.take_along_axis(probabilities[..., 4:], ranks[..., None],
                                    axis=-1)[..., 0]
    ranks[confidence < 0.50] = -1
    return int(sources[0]), fitted ** -2, ranks
EOF
python3 - <<'PY'
from pathlib import Path
p=Path('predict.py')
s=p.read_text()
s=s[:s.index('    # EDIT BELOW')]+'''    # EDIT BELOW
    def estimate(self):
        """Return a focus ID, regional conductivities and pick indices."""
        from activation_fit import infer

        focus, conductivity, picks = infer(self.case, self.coeff)
        self.focus = focus
        return focus, conductivity, picks

    def propagate(self, sample):
        """Return baseline and all lead-specific maps in request order."""
        from activation_fit import Wall

        leads = self.case["leads"]
        if hasattr(self, "focus"):
            focus = self.focus
        else:
            active = sample["a"][:, 0].numpy().astype(bool)
            focus = self.case["foci"][active[self.case["foci"]]][0]
        sources = np.r_[focus, leads]
        slowness = 1 / np.sqrt(sample["regions"].numpy())
        arrivals = 6 + Wall(self.case, self.coeff).distances(slowness, sources)
        arrivals[1:] += self.case["delay"][:, None]
        arrivals[1:] = np.minimum(arrivals[0], arrivals[1:])
        return arrivals

    def select(self, maps):
        """Return an accessible node ID."""
        return int(self.case["leads"][np.argmin(maps[1:].max(axis=1))])
'''
p.write_text(s)
PY
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 smoke.py
