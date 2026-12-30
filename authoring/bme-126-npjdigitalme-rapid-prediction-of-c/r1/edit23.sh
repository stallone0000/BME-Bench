python3 - <<'PY'
from pathlib import Path
p=Path('activation_fit.py')
s=p.read_text().replace('import numpy as np','from math import erfc, pi, sqrt\\n\\nimport numpy as np').replace('ndtr, roots_legendre','ndtr')
p.write_text(s)
PY
cat >> activation_fit.py <<'EOF'


@njit(inline="always")
def normal_interval(a, b):
    scale = 1. / sqrt(2.)
    if a > 0.:
        return 0.5 * (erfc(a * scale) - erfc(b * scale))
    return 0.5 * (erfc(-b * scale) - erfc(-a * scale))


@njit
def exact_integrals(center, relative, prior_mean, prior_sigma, weights, jitter):
    """Integrate the piecewise Gaussian likelihood over the contact offset."""
    count, beats = center.shape
    evidence = np.zeros(count)
    jac = np.zeros_like(center)
    first = np.zeros(count)
    second = np.zeros(count)
    jitter_score = np.zeros(count)
    categories = np.zeros((count, beats, 7))
    event_count = beats * 12
    events = np.empty(event_count)
    residuals = np.empty((beats, 3))
    valid = np.empty((beats, 3), np.int32)
    local_residual = np.empty(beats)
    category = np.empty(beats, np.int32)
    endpoints = (-27., -4., 4., 27.)
    inv_jitter2 = 1. / jitter ** 2
    gaussian_scale = 23. / (sqrt(2. * pi) * jitter)

    for i in range(count):
        for beat in range(beats):
            for rank in range(3):
                value = relative[i, beat, rank] - center[i, beat]
                residuals[beat, rank] = value
                for event in range(4):
                    events[12 * beat + 4 * rank + event] = value + endpoints[event]
        order = np.argsort(events)
        valid[:, :] = 0
        for j in range(event_count - 1):
            index = order[j]
            beat = index // 12
            rank = index % 12 // 4
            event = index % 4
            if event == 0:
                valid[beat, rank] = 1
            elif event == 2:
                valid[beat, rank] = -1
            else:
                valid[beat, rank] = 0

            lower = events[index]
            upper = events[order[j + 1]]
            if lower >= upper:
                continue
            product = 1.
            num_local = 0
            sum_local = 0.
            for k in range(beats):
                invalid = 0
                positive = 0
                rank_local = -1
                for r in range(3):
                    state = valid[k, r]
                    if state == 0:
                        invalid += 1
                        rank_local = r
                    elif state == 1:
                        positive += 1
                if invalid > 1:
                    product = 0.
                    break
                if invalid == 1:
                    category[k] = 4 + rank_local
                    local_residual[k] = residuals[k, rank_local]
                    num_local += 1
                    sum_local += local_residual[k]
                    product *= gaussian_scale
                else:
                    category[k] = positive
                product *= weights[category[k]]
            if product <= 0.:
                continue

            prior_precision = 1. / prior_sigma[i] ** 2
            spread = 1. / sqrt(prior_precision + num_local * inv_jitter2)
            mean = spread ** 2 * (prior_mean[i] * prior_precision + sum_local * inv_jitter2)
            a = (lower - mean) / spread
            b = (upper - mean) / spread
            if a > 11. or b < -11.:
                continue
            square = (mean - prior_mean[i]) ** 2 * prior_precision
            for k in range(beats):
                if category[k] >= 4:
                    square += (mean - local_residual[k]) ** 2 * inv_jitter2
            normalization = product * spread / prior_sigma[i] * np.exp(-0.5 * square)
            mass = normalization * normal_interval(a, b)
            if mass <= 0.:
                continue
            density_a = normalization * np.exp(-0.5 * a ** 2) / sqrt(2. * pi)
            density_b = normalization * np.exp(-0.5 * b ** 2) / sqrt(2. * pi)
            centered_first = spread * (density_a - density_b)
            centered_second = spread ** 2 * (mass + a * density_a - b * density_b)
            evidence[i] += mass
            first[i] += mean * mass + centered_first
            second[i] += mean ** 2 * mass + 2 * mean * centered_first + centered_second
            jac[i, index // 12] += density_a / spread
            jac[i, order[j + 1] // 12] -= density_b / spread
            for k in range(beats):
                categories[i, k, category[k]] += mass
                if category[k] >= 4:
                    difference = local_residual[k] - mean
                    jac[i, k] += (difference * mass - centered_first) * inv_jitter2
                    rss = (difference ** 2 * mass - 2 * difference * centered_first
                           + centered_second)
                    jitter_score[i] += rss * inv_jitter2 - mass
    return evidence, jac, first, second, jitter_score, categories


class PreciseDeflections:
    def __init__(self, soft_model, picks, jitter=0.50):
        self.soft_model = soft_model
        self.anchor = soft_model.anchor
        self.relative = picks - self.anchor[..., None]
        self.jitter = jitter
        self.weights = soft_model.weights
        self.mix = 0.015

    def offset_prior(self, mean, sigma):
        self.mean = mean
        self.sigma = sigma
        self.soft_model.offset_prior(mean, sigma)

    def integrals(self, arrivals, jitter):
        return exact_integrals(arrivals - self.anchor, self.relative, self.mean,
                               self.sigma, self.weights, jitter)

    def score(self, arrivals, jitter, moments=False):
        mass, jac, first, second, jitter_score, _ = self.integrals(arrivals, jitter)
        scores, soft_jac, soft_mean, soft_var = self.soft_model.evaluate(
            arrivals, moments=moments, floor=1.e-13
        )
        soft_mass = np.exp(scores) * self.mix
        exact_weight = 1 - self.mix
        total = exact_weight * mass + soft_mass
        jac = (exact_weight * jac + soft_mass[:, None] * soft_jac) / total[:, None]
        if moments:
            mean = (exact_weight * first + soft_mass * soft_mean) / total
            variance = (exact_weight * second + soft_mass * (soft_var + soft_mean ** 2)
                        ) / total - mean ** 2
        else:
            mean, variance = soft_mean, soft_var
        return np.log(total), jac, mean, variance, exact_weight * jitter_score / total

    def evaluate(self, arrivals, moments=False):
        return self.score(arrivals, self.jitter, moments)[:4]

    def probabilities(self, arrivals):
        mass, _, _, _, _, categories = self.integrals(arrivals, self.jitter)
        soft_score = self.soft_model.evaluate(arrivals, floor=1.e-13)[0]
        soft_prob = self.soft_model.probabilities(arrivals)
        soft_mass = np.exp(soft_score) * self.mix
        return ((1 - self.mix) * categories + soft_mass[:, None, None] * soft_prob
                ) / ((1 - self.mix) * mass + soft_mass)[:, None, None]


def fit_precise(wall, model, sources, initial):
    # The softness component keeps a finite likelihood while the optimizer
    # crosses hard support boundaries and fits the subject's jitter scale.
    def objective(params):
        arrivals, features = wall.arrivals(params[:6], sources)
        scores, slopes, _, _, jitter_score = model.score(arrivals, np.exp(params[6]))
        shift = (params[6] - np.log(.50)) / .22
        return (-scores.sum() + 0.5 * shift ** 2,
                np.r_[-np.einsum("mb,mbk->k", slopes, features),
                      -jitter_score.sum() + shift / .22])

    result = minimize(objective, np.r_[initial, np.log(model.jitter)], jac=True,
                      method="L-BFGS-B",
                      bounds=[(MIN_SLOWNESS, MAX_SLOWNESS)] * 6
                      + [(np.log(.35), np.log(.65))],
                      options={"maxiter": 58, "ftol": 1.e-10, "gtol": 0.002, "maxls": 35})
    model.jitter = np.exp(result.x[6])
    return result.x[:6]
EOF
python3 - <<'PY'
from pathlib import Path
p=Path('activation_fit.py')
s=p.read_text().replace('''    probabilities = model.probabilities(arrivals)
    ranks =''','''    model = PreciseDeflections(model, picks)
    offset.apply(model)
    for _ in range(3):
        fitted = fit_precise(wall, model, sources, fitted)
        arrivals = wall.arrivals(fitted, sources)[0]
        offset.update(model, arrivals)
    probabilities = model.probabilities(arrivals)
    ranks =''')
p.write_text(s)
PY
PYTHONPATH=/workspace OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 /tmp/check_activation_fit.py 0 8
