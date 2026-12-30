    def step(self, cgm, prev_u_rate, dt, announced_carbs_g, step_idx):
        if step_idx == 0 or not hasattr(self, '_means'):
            self._means = np.zeros((1, 7))
            self._means[0, :2] = self.x[3:5]
            self._means[0, 4] = 1.0
            self._covs = np.zeros((1, 7, 7))
            self._covs[0, 4, 4] = 0.026
            self._covs[0, 5, 5] = 8.0
            self._weights = np.ones(1)
            self._ages = np.full(1, 99)
            self._dyn = kinetics(self.p)
            self._gap = 0
            self._last_cgm = np.nan
            self._last_change = np.nan
            self._noise_var = 3.70
        meal = announced_carbs_g * self.p.k_carb / self.p.tau_m
        self._means, self._covs, self._weights, self._ages, insulin = _filter(
            self._means, self._covs, self._weights, self._ages, self.x[:3], cgm,
            prev_u_rate, self.p.u_basal, self.p.isf_0, self._dyn, meal, step_idx,
            self._gap, self._noise_var)
        change = cgm - self._last_cgm
        if np.isfinite(change) and np.isfinite(self._last_change):
            # Sensor noise dominates the second difference when neither of
            # the last two intervals contains a discontinuity.
            if abs(change - self._last_change) < 13.:
                variance = 0.37 * (change - self._last_change)**2
                self._noise_var = float(np.clip(0.972 * self._noise_var + 0.028 * variance,
                                                3.0, 11.0))
        self._last_cgm = cgm
        self._last_change = change
        self._gap = 0 if np.isfinite(cgm) else self._gap + 1
        (self.x, self.si_hat, self.si_var, self.posterior_cov, basal, lower) = _estimates(
            self._means, self._covs, self._weights, insulin, self.p.u_basal,
            self.p.isf_0, self._dyn)
        self.P[3:, 3:] = self.posterior_cov[:4, :4]
        return (float(np.clip(self.x[3], 15., 600.)),
                float(np.clip(basal, 15., 600.)), float(np.clip(lower, 15., 600.)))


from math import erf, exp, log, sqrt
from numba import njit


# The filter tracks plasma, interstitial glucose, both gut compartments,
# relative sensitivity, correlated measurement error and a separate offset.
@njit
def _advance(m, insulin, rate, basal, isf, dyn):
    x = np.empty(7)
    x[:3] = insulin
    x[3:] = m[:4]
    rel_si = m[4]
    y = physio_step_rk2(x, rate, basal, 5., isf * rel_si, *dyn)
    new = m.copy()
    new[:4] = y[3:]
    jac = np.eye(7)
    gp = 0.5 * (x[3] + y[3])
    phi = gp / (gp + 120.) * (255. / 135.)
    action = 0.5 * (insulin[2] + y[2]) * isf
    a = np.zeros((5, 5))
    a[0, 0] = -dyn[4] - action * rel_si * (255. / 135.) * 120. / (gp + 120.)**2
    if gp > dyn[7]:
        a[0, 0] -= dyn[6]
    a[0, 3] = 1.
    a[0, 4] = -phi * action
    a[1, 0] = 1. / dyn[2]
    a[1, 1] = -a[1, 0]
    a[2, 2] = -1. / dyn[3]
    a[3, 2] = -a[2, 2]
    a[3, 3] = a[2, 2]
    # Approximate the five RK2 tangent steps with a Jacobian frozen at the
    # interval midpoint. The state itself uses the nonlinear plant.
    substep = np.eye(5) + a + 0.5 * (a @ a)
    two = substep @ substep
    jac[:5, :5] = two @ two @ substep
    new[4] = 1. + 0.994 * (rel_si - 1.)
    jac[4, 4] = 0.994
    new[5] *= 0.68
    jac[5, 5] = 0.68
    return new, jac, y[:3]


@njit
def _filter(means, covs, weights, ages, insulin, cgm, rate, basal, isf, dyn, meal,
            tick, gap, noise_var):
    count = len(weights)
    options = 6 * count
    candidates = np.empty((options, 7))
    uncertainty = np.empty((options, 7, 7))
    scores = np.empty(options)
    new_ages = np.empty(options, np.int64)
    next_insulin = insulin.copy()
    observed = np.isfinite(cgm)
    n = 0
    for i in range(count):
        # A missed meal initially competes with ordinary model error. The
        # candidate can survive several lagged samples before being identifiable.
        for gut_mode in range(2 if tick else 1):
            m = means[i].copy()
            cov = covs[i].copy()
            age = min(99, ages[i] + 1)
            if gut_mode:
                m[2] += 135. / dyn[3]
                cov[2, 2] += (92. / dyn[3])**2
                age = 0
            if tick:
                m, jac, next_insulin = _advance(m, insulin, rate, basal, isf, dyn)
                cov = jac @ cov @ jac.T
                cov[0, 0] += 0.045
                cov[2, 2] += (0.32 / dyn[3])**2
                cov[4, 4] += 0.00022
                cov[5, 5] += noise_var
            gut_prob = (0.017 if ages[i] >= 10 else 0.008 if ages[i] >= 6 else 0.0025)
            log_prior = log(weights[i]) + log(gut_prob if gut_mode else 1. - gut_prob)
            active = cov[6, 6] > 0.
            # An active offset can persist, return to zero, or jump again if
            # another offset starts before the first one ends.
            for bias_mode in range((3 if active else 2) if observed else 1):
                cm = m.copy()
                cp = cov.copy()
                if bias_mode == 1:
                    cp[:, 6] = 0.
                    cp[6, :] = 0.
                    cm[6] = 0.
                    if not active:
                        cp[6, 6] = 32.**2
                elif bias_mode == 2:
                    cp[6, 6] += 28.**2
                elif active:
                    cp[6, 6] += 0.015
                if active:
                    off_prob = min(0.55, 0.068 * (gap + 1))
                    shift_prob = min(0.035, 0.004 * (gap + 1))
                    mode_prob = (1. - off_prob - shift_prob, off_prob, shift_prob)[bias_mode]
                else:
                    on_prob = min(0.06, 0.0035 * (gap + 1))
                    mode_prob = (1. - on_prob, on_prob)[bias_mode]
                score = log_prior + log(mode_prob)
                if observed:
                    gain = cp[:, 1] + cp[:, 5] + cp[:, 6]
                    v = gain[1] + gain[5] + gain[6] + 0.55
                    residual = cgm - (cm[1] + cm[5] + cm[6])
                    clipped = (cgm <= 40. and residual > 0.) or (cgm >= 400. and residual < 0.)
                    if clipped:
                        score -= 0.5 * log(v)
                    else:
                        score -= 0.5 * (log(v) + residual**2 / v)
                        cm += gain * (residual / v)
                        cp -= np.outer(gain, gain) / v
                # Some linear updates would require negative gut content.
                # Condition the other states on the feasible boundary.
                for j in (2, 3):
                    if cm[j] < 0.:
                        variance = max(cp[j, j], 1e-12)
                        delta = -cm[j]
                        if delta > 0.25 * sqrt(variance):
                            cross = cp[:, j].copy()
                            cm += cross * (delta / variance)
                            cp -= 0.65 * np.outer(cross, cross) / variance
                            score -= min(8., 0.35 * delta**2 / variance)
                        cm[j] = 0.
                for j in (0, 1):
                    cm[j] = min(600., max(15., cm[j]))
                cm[4] = min(1.30, max(0.70, cm[4]))
                if cp[6, 6] > 0. and observed:
                    score -= 0.010 * (cm[6] / 24.)**2
                    if bias_mode and abs(cm[6]) < 10.:
                        score -= 0.65 * ((10. - abs(cm[6])) / 10.)
                if meal > 0.:
                    # The reading precedes this report's meal impulse.
                    cm[2] += 1.05 * meal
                    cp[2, 2] += (0.225 * meal)**2
                    age = 0
                candidates[n] = cm
                uncertainty[n] = cp
                scores[n] = score
                new_ages[n] = age
                n += 1
    # Keep recent meal onsets and sensor regimes distinct. Merge overlapping
    # explanations to avoid using the whole budget on one onset time.
    limit = 20
    keep_m = np.empty((limit, 7))
    keep_p = np.empty((limit, 7, 7))
    keep_w = np.zeros(limit)
    keep_a = np.empty(limit, np.int64)
    order = np.argsort(scores[:n])[::-1]
    top = scores[order[0]]
    used = 0
    for j in order:
        if scores[j] < top - 12.:
            break
        cm = candidates[j]
        cp = uncertainty[j]
        age = new_ages[j]
        w = exp(scores[j] - top)
        match = -1
        for i in range(used):
            if (cp[6, 6] > 0.) != (keep_p[i, 6, 6] > 0.):
                continue
            other = keep_m[i]
            if (abs(cm[0] - other[0]) < 2.5 and abs(cm[6] - other[6]) < 2.5
                    and abs(cm[2] - other[2]) * dyn[3] < 14.
                    and abs(cm[3] - other[3]) * dyn[3] < 13.
                    and abs(cm[4] - other[4]) < 0.06):
                match = i
                break
        if match >= 0:
            i = match
            fraction = w / (keep_w[i] + w)
            delta = cm - keep_m[i]
            keep_m[i] += fraction * delta
            keep_p[i] = ((1. - fraction) * keep_p[i] + fraction * cp
                         + fraction * (1. - fraction) * np.outer(delta, delta))
            keep_w[i] += w
        elif used < limit:
            keep_m[used] = cm
            keep_p[used] = cp
            keep_w[used] = w
            keep_a[used] = age
            used += 1
    return (keep_m[:used], keep_p[:used], keep_w[:used] / keep_w[:used].sum(),
            keep_a[:used], next_insulin)


@njit
def _branch(x, rate, basal, isf, dyn, steps):
    for _ in range(steps):
        x = physio_step_rk2(x, rate, basal, 5., isf, *dyn)
    return x[3]


@njit
def _estimates(means, covs, weights, insulin, basal, isf, dyn):
    n = len(weights)
    mean = np.zeros(7)
    for i in range(n):
        mean += weights[i] * means[i]
    cov = np.zeros((7, 7))
    for i in range(n):
        delta = means[i] - mean
        cov += weights[i] * (covs[i] + np.outer(delta, delta))
    x = np.empty(7)
    x[:3] = insulin
    x[3:] = mean[:4]
    # Propagate each substantial hypothesis through both branches. The
    # suspension Jacobian translates within-hypothesis uncertainty into the
    # endpoint distribution used for the lower decile.
    reference_h = _branch(x, basal, basal, isf * mean[4], dyn, 12)
    h = 0.
    center = _branch(x, 0., basal, isf * mean[4], dyn, 24)
    grad = np.zeros(7)
    for j in (0, 2, 3, 4):
        eps = 0.05 if j == 0 else 0.003
        dx = x.copy()
        si = mean[4]
        if j == 4:
            si += eps
        else:
            dx[3 + j] += eps
        grad[j] = (_branch(dx, 0., basal, isf * si, dyn, 24) - center) / eps
    mus = np.empty(n)
    sds = np.empty(n)
    for i in range(n):
        component = x.copy()
        component[3:] = means[i, :4]
        si = isf * means[i, 4]
        if weights[i] >= 0.002:
            h += weights[i] * _branch(component, basal, basal, si, dyn, 12)
            mus[i] = _branch(component, 0., basal, si, dyn, 24)
        else:
            h += weights[i] * reference_h
            mus[i] = center + grad @ (means[i] - mean)
        sds[i] = sqrt(max(1., 0.80 * (grad @ covs[i] @ grad)) + 2.25)
    lo, hi = 15., 600.
    for _ in range(15):
        mid = (lo + hi) * 0.5
        cdf = 0.
        for i in range(n):
            cdf += weights[i] * (0.5 + 0.5 * erf((mid - mus[i]) / (sqrt(2.) * sds[i])))
        if cdf < 0.1:
            lo = mid
        else:
            hi = mid
    return x, mean[4], cov[4, 4], cov, h, 0.5 * (lo + hi)
