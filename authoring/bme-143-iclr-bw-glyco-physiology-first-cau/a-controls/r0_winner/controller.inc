    def infuse(self, inp, estimates):
        p = self.phys
        if inp.step_idx == 0 or not hasattr(self, '_response'):
            self._dyn = kinetics(p)
            self._response, self._blocks, self._ends = _response_matrix(
                p.isf_0, self._dyn)
            self._plan = np.full(len(self._ends), 5. * p.isf_0 * p.u_basal)
            self._gut_input = 0.
            self._last_announcement = -99
        if inp.announced_carbs_g > 0.:
            self._last_announcement = inp.step_idx
        # Compare incoming gut content with the amount left after one
        # interval of absorption. A large increase warrants a faster response.
        gut_input = self.observer.x[5] * p.tau_m
        new_load = gut_input - self._gut_input * np.exp(-5. / p.tau_m)
        self._gut_input = gut_input
        unannounced = inp.step_idx - self._last_announcement > 6
        offset = 10. if unannounced else 24.
        scale = 52. if unannounced else 76.
        intake_signal = min(1., max(0., (new_load - offset) / scale))
        self._plan = _plan_delivery(
            self.observer.x, self.observer.si_hat, self.observer.posterior_cov,
            self._prev_u_rate * (5. * p.isf_0), p.u_basal, p.isf_0,
            self._dyn, self._response, self._blocks, self._ends, self._plan,
            intake_signal, unannounced)
        return min(48., max(0., self._plan[0])) / (5. * p.isf_0)


import numpy as np
from numba import njit


@njit
def _response_matrix(isf, dyn):
    # Use single-sample moves near the decision and hold later moves longer.
    # Each move is expressed in nominal glucose equivalents per sample.
    lengths = np.array([1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2,
                        3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4])
    ends = np.cumsum(lengths)
    intervals = ends[-1]
    blocks = np.empty(intervals, np.int64)
    impulse = np.empty(intervals)
    x = np.zeros(7)
    x[3:5] = dyn[5]
    for i in range(intervals):
        rate = 1. / (5. * isf) if i == 0 else 0.
        x = physio_step_rk2(x, rate, 0., 5., isf, *dyn)
        impulse[i] = dyn[5] - x[3]
    response = np.zeros((len(ends), intervals))
    start = 0
    for j in range(len(ends)):
        for i in range(start, ends[j]):
            blocks[i] = j
            response[j, i:] += impulse[:intervals - i]
        start = ends[j]
    return response, blocks, ends


@njit
def _plan_delivery(state, sensitivity, cov, previous, basal, isf, dyn, response,
                   blocks, ends, old_plan, intake_signal, unannounced):
    n = len(ends)
    horizon = len(blocks)
    plan = np.empty(n)
    start = 0
    for j in range(n):
        left = ends[j] - start
        following = old_plan[min(j + 1, n - 1)]
        plan[j] = ((left - 1.) * old_plan[j] + following) / left
        start = ends[j]

    nominal = state.copy()
    adverse = state.copy()
    gut = adverse[5] + adverse[6]
    gut_sd = np.sqrt(max(0., cov[2, 2] + 2. * cov[2, 3] + cov[3, 3]))
    if unannounced and gut > 0.:
        # Give additional weight to a possible large meal when the observer
        # has just found new evidence of intake.
        nominal[5:7] *= 1. + intake_signal * min(0.40, 0.72 * gut_sd / gut)
    if gut > 0.:
        adverse[5:7] *= max(0., 1. - 0.60 * gut_sd / gut)
    plasma_sd = np.sqrt(max(0., cov[0, 0]))
    adverse[3] = max(25., adverse[3] - 0.9 * plasma_sd)
    adverse_si = min(1.3, sensitivity + 0.11 + 0.55 * np.sqrt(max(0., cov[4, 4])))
    factor = 5. * isf
    predicted = np.empty(horizon)
    lower = np.empty(horizon)
    gain = np.empty(horizon)
    high_gain = np.empty(horizon)
    weight = np.empty(horizon)
    peak_weight = 0.95 if unannounced else 0.50
    for k in range(horizon):
        rate = plan[blocks[k]] / factor
        nominal = physio_step_rk2(nominal, rate, basal, 5., sensitivity * isf, *dyn)
        adverse = physio_step_rk2(adverse, rate, basal, 5., adverse_si * isf, *dyn)
        predicted[k] = nominal[3]
        lower[k] = adverse[3]
        nominal_glucose = max(55., nominal[3])
        adverse_glucose = max(55., adverse[3])
        gain[k] = sensitivity * (nominal_glucose / (nominal_glucose + 120.))
        high_gain[k] = adverse_si * (adverse_glucose / (adverse_glucose + 120.))
        weight[k] = 0.973**k * (1. + peak_weight * max(0., (nominal[3] - 135.) / 70.))
    gain *= (dyn[5] + 120.) / dyn[5]
    high_gain *= (dyn[5] + 120.) / dyn[5]
    response_nom = response * gain
    response_low = response * high_gain

    # Coordinate descent on the local glucose trajectories and the actual
    # dose differences. The forecast is refreshed at the next sensor sample.
    low_limit = 93.
    protection = 3.
    basal_penalty = 2.
    fall = 2.55 if unannounced else 2.15
    activity = min(1., max(0., (gut * dyn[3] - 35.) / 85.))
    fresh = min(1., max(0., (state[5] / max(gut, 1e-8) - 0.25) / 0.55))
    meal_activity = activity * (0.48 + 0.52 * fresh)
    target = 114. - (4. if unannounced else 0.) * meal_activity
    smoothing = 465. * (1. - (0.77 if unannounced else 0.70) * meal_activity)
    base_rise = 2.8 if unannounced else 2.45
    fast_absorption = min(1., max(0., (0.72 - dyn[3] / dyn[0]) / 0.30))
    rise = base_rise + (2.8 + 0.65 * fast_absorption) * meal_activity
    rise += (5.2 if unannounced else 0.9) * intake_signal
    diagonals = np.empty(n)
    for j in range(n):
        r = response_nom[j]
        diagonals[j] = np.dot(weight * r, r)
    for sweep in range(32):
        for turn in range(n):
            j = turn if sweep % 2 == 0 else n - 1 - turn
            left = plan[j - 1] if j else previous
            right = plan[j + 1] if j + 1 < n else plan[j]
            old = plan[j]
            entry_smoothing = smoothing if j else smoothing * (1. - 0.80 * intake_signal)
            exit_smoothing = smoothing if j + 1 < n else 0.
            gradient = entry_smoothing * (old - left) + exit_smoothing * (old - right)
            diag = entry_smoothing + exit_smoothing + basal_penalty + diagonals[j]
            if j == 0:
                hold_penalty = 42. * (1. - intake_signal)
                gradient += hold_penalty * (old - old_plan[1])
                diag += hold_penalty
            gradient += basal_penalty * (old - basal * factor)
            first = 0 if j == 0 else ends[j - 1]
            for k in range(first, horizon):
                r = response_nom[j, k]
                gradient -= weight[k] * r * (predicted[k] - target)
                if lower[k] < low_limit:
                    r_low = response_low[j, k]
                    gradient += protection * weight[k] * r_low * (low_limit - lower[k])
                    diag += protection * weight[k] * r_low**2
            lo = max(0., previous - fall) if j == 0 else 0.
            hi = min(48., previous + rise) if j == 0 else 48.
            move = min(hi, max(lo, old - gradient / diag)) - old
            if move != 0.:
                plan[j] += move
                predicted[first:] -= move * response_nom[j, first:]
                lower[first:] -= move * response_low[j, first:]

    # Reserve room to reduce delivery after an unexpected glucose decline.
    # If the candidate fails this check, cap the first move using the full plant.
    safety = state.copy()
    if gut > 0.:
        safety[5:7] *= max(0., 1. - 1.14 * gut_sd / gut)
    safety[3] = max(25., safety[3] - 1.35 * plasma_sd)
    high_si = 0.68 * 1.30 + 0.32 * adverse_si
    safe_floor = 93.
    ceiling = plan[0]
    if ceiling > 0. and not _recovery_safe(safety, ceiling, basal, isf, high_si, dyn,
                                          safe_floor, horizon):
        lo, hi = 0., ceiling
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            if _recovery_safe(safety, mid, basal, isf, high_si, dyn, safe_floor, horizon):
                lo = mid
            else:
                hi = mid
        plan[0] = lo
    return plan


@njit
def _recovery_safe(state, dose, basal, isf, high_si, dyn, floor, horizon):
    for k in range(horizon):
        rate = max(0., dose - 8. * k) / (5. * isf)
        # Deviations below basal raise glucose, so lower sensitivity is
        # adverse during intervals with negative remote insulin action.
        si = high_si if state[2] >= 0. else 0.70
        state = physio_step_rk2(state, rate, basal, 5., si * isf, *dyn)
        if k >= 4 and state[3] < floor:
            return False
    return True
