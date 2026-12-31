"""Navigator field calibration for one slice."""
import numpy as np
from scipy.linalg.blas import dsyrk
from scipy.linalg.lapack import dposv
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits


class Calibration:
    def __init__(self, scan):
        self.scan = scan
        self.img_cal = scan['reference'].reshape(len(scan['reference']), -1)
        self.grd = scan['xy'].reshape(-1, 2)
        self.src_vecs = scan['offsets']

    def pairs(self, shot, readout, voxel_inds, field):
        """Nominal voxel responses relative to one target, excluding electronic drift."""
        grd_batch = self.grd[voxel_inds]
        src_vecs_batch = self.src_vecs[readout, shot]
        target_batch = self.img_cal[:, voxel_inds].T
        db0_vals = field[shot].ravel()[voxel_inds]
        source_phase = np.exp(1j * 2 * np.pi * db0_vals * self.scan['te'])
        moving = self.scan['moving'][shot].reshape(len(self.img_cal), -1)
        source_batch_temp = moving[:, voxel_inds].T * source_phase[:, None]
        exps = np.exp(-2j*np.pi*np.einsum('bd,jd->bj', grd_batch, src_vecs_batch))
        source_batch = np.einsum('bc,bj->bjc', source_batch_temp, exps)
        return source_batch, target_batch

    def estimate(self):
        """Return field shifts in Hz [shot,y,x]."""
        nav = self.scan['nav']
        nav_xy = self.scan['xy'][::2, ::2].reshape(-1, 2)
        with threadpool_limits(limits=1):
            basis, full_basis = _field_basis(nav_xy, self.grd)
            lobes = _lobe_dictionary(nav_xy)
            fits = [_estimate_shot(shot.reshape(len(shot), -1).T,
                                   self.scan['times'], nav_xy,
                                   basis, full_basis, self.grd, lobes) for shot in nav]
            field = _share_spatial_information(fits, basis, full_basis,
                                               self.scan['scout'])
        return np.asarray(field).reshape(len(nav), *self.scan['xy'].shape[:2])


def _wrap(phase):
    return (phase + np.pi) % (2 * np.pi) - np.pi


def _field_basis(nav_xy, xy):
    """Smooth background and multiscale spatial deviations, in Hz."""
    def polynomial(points):
        x, y = (2 * points).T
        return np.stack((30*x, 30*y, 13*x*x, 13*x*y, 13*y*y,
                         4*x**3, 4*x*x*y, 4*x*y*y, 4*y**3), axis=1)

    def covariance(a, b):
        dist2 = np.sum((a[:, None] - b[None, :])**2, axis=-1)
        return (64*np.exp(-dist2 / (2*.165**2))
                + 6.25*np.exp(-dist2 / (2*.086**2))
                + .20*np.exp(-dist2 / (2*.046**2)))

    kernel = covariance(nav_xy, nav_xy)
    values, vectors = np.linalg.eigh(kernel)
    keep = values > .16
    projection = vectors[:, keep] / np.sqrt(values[keep])
    nav_basis = np.column_stack((polynomial(nav_xy),
                                vectors[:, keep] * np.sqrt(values[keep])))
    full_basis = np.column_stack((polynomial(xy), covariance(xy, nav_xy) @ projection))
    center = nav_basis.mean(axis=0)
    return nav_basis - center, full_basis - center


def _ridge(design, residual, weights, penalty, coefficients):
    root = np.sqrt(weights)
    weighted = (design.T * root).T
    normal = dsyrk(1., weighted, trans=1, lower=1)
    normal.flat[::len(normal)+1] += penalty
    rhs = weighted.T @ (root*residual) - penalty*coefficients
    return dposv(normal, rhs, lower=1, overwrite_a=1, overwrite_b=1)[1]


def _spatial_shape(nav_xy, basis, phase, precision, rates):
    """Fit spatial phase differences before choosing absolute phase branches."""
    affine = 3 * nav_xy
    blocks, differences, weights = [], [], []
    for pair, (a, b, polarity) in enumerate(((0, 3, 1), (1, 4, -1))):
        ids = np.flatnonzero((precision[:, a] > 1.3) & (precision[:, b] > 1.3))
        if len(ids) < 3:
            continue
        distance = np.linalg.norm(nav_xy[ids, None] - nav_xy[ids], axis=-1)
        variance = 1/precision[ids, a] + 1/precision[ids, b]
        ranking = distance * (1 + .6 * variance[None, :])
        neighbors = np.argsort(ranking, axis=1, kind='stable')[:, 1:8]
        src, dst = np.broadcast_arrays(np.arange(len(ids))[:, None], neighbors)
        edges = np.unique(np.sort(np.stack((src.ravel(), dst.ravel()), axis=-1), axis=1),
                          axis=0)
        src, dst = edges.T
        length = distance[src, dst]
        use = length < .26
        src, dst, length = src[use], dst[use], length[use]
        w = np.exp(-(.55*length/.13)**2) / (variance[src] + variance[dst] + .025)
        src, dst = ids[src], ids[dst]
        blocks.append(np.column_stack((rates[pair]*(basis[dst] - basis[src]),
                                       polarity*(affine[dst] - affine[src]))))
        differences.append(_wrap((phase[dst, b]-phase[dst, a])
                                 - (phase[src, b]-phase[src, a])))
        weights.append(w/3)
    shape = np.zeros(basis.shape[1]+2)
    if blocks:
        design = np.concatenate(blocks)
        values = np.concatenate(differences)
        weight = np.concatenate(weights)
        penalty = np.ones_like(shape)*.7
        for scale in (1.8, 1.3, .9, .65, .5, .45, .4):
            residual = _wrap(values - design @ shape)
            robust = 1 / (1 + (residual/scale)**4)
            shape += _ridge(design, residual, weight*robust, penalty, shape)
    return shape


def _profile(phase, precision, prediction):
    """Select a per-site echo set with at most one contaminated echo."""
    corrected = np.exp(1j * (phase - prediction)) * precision
    summed = corrected.sum(axis=-1)
    total = precision.sum(axis=-1)
    clean_cost = total - np.abs(summed)
    omit_cost = total[..., None] - precision - np.abs(summed[..., None]-corrected)
    omit_cost += 3.5 + .5*np.log1p(2*np.pi*precision)
    omit_cost = np.where(precision > 0, omit_cost, np.inf)
    return clean_cost, omit_cost


def _estimate_shot(nav, times, nav_xy, basis, full_basis, xy, lobes):
    echoes = len(times)
    phase = np.angle(nav)
    observed = abs(nav) > 0
    strength = np.ma.median(np.ma.array(abs(nav)*np.exp(9*times),
                                       mask=~observed), axis=1).filled(0)
    amplitude = np.sqrt(np.maximum(strength**2-.005, .00055))
    expected = amplitude[:, None]*np.exp(-9*times)
    precision = observed*np.clip(2*expected*abs(nav)/.092**2, .04, 1600)
    full = observed.sum(axis=1) == echoes
    pair_a, pair_b = np.triu_indices(echoes, 1)
    rate = 2*np.pi*(times-times[0])
    odd = np.arange(echoes) % 2
    affine = np.column_stack((np.ones(len(nav_xy)), 3*nav_xy))
    rates = rate[[3, 4]] - rate[[0, 1]]
    coarse = np.r_[np.arange(9), np.arange(max(9, basis.shape[1]-44), basis.shape[1])]
    seeds = []
    for columns in (coarse, np.arange(9)):
        shape = np.zeros(basis.shape[1]+2)
        estimate = _spatial_shape(nav_xy, basis[:, columns], phase, precision, rates)
        shape[columns], shape[-2:] = estimate[:-2], estimate[-2:]
        seeds.extend(_phase_branches(basis, affine, shape, rate, odd, phase, precision, full))
    field_basis = np.column_stack((np.full(len(basis), 30.), basis))
    delta_rate = rate[pair_b] - rate[pair_a]
    delta_odd = odd[pair_b] - odd[pair_a]
    rows, pairs = np.nonzero(observed[:, pair_a] & observed[:, pair_b])
    a, b = pair_a[pairs], pair_b[pairs]
    design = np.column_stack((delta_rate[pairs, None]*field_basis[rows],
                              delta_odd[pairs, None]*affine[rows]))
    values = phase[rows, b] - phase[rows, a]
    penalty = np.r_[.02, np.ones(basis.shape[1]), .025, .12, .12]
    arguments = (field_basis, affine, rate, odd, phase, precision, full, rows,
                 a, b, design, values, penalty)
    schedule = (.55, .36, .24, .15, .09, .05, .035, .035, .035, .035)
    trials = [_refine_phase(seed, arguments, schedule) for seed in seeds]
    coefficients, weights = min(trials, key=lambda trial: _phase_score(trial[0], arguments))
    if len(rows) >= 35:
        coefficients, weights = _recover_lobe_wrap(coefficients, weights, arguments, lobes)
    smooth = 30*coefficients[0] + full_basis @ coefficients[1:-3]
    linear_phase = design @ coefficients + _wrap(values-design @ coefficients)
    sparse = _fit_lobes(nav_xy, xy, field_basis, full_basis, affine, lobes,
                        rows, delta_rate[pairs], delta_odd[pairs], linear_phase, weights)
    if sparse is not None:
        smooth = .12*smooth + .88*sparse
    return (np.clip(smooth, -65, 65), rows, delta_rate[pairs], delta_odd[pairs],
            linear_phase, weights, design)


def _phase_branches(basis, affine, shape, rate, odd, phase, precision, full):
    varying_field = basis @ shape[:-2]
    varying_polarity = affine[:, 1:] @ shape[-2:]
    rates = rate[[3, 4]] - rate[[0, 1]]
    # Each pair measures a different linear combination of the two intercepts.
    # Score their integer phase branches against all the observed echoes.
    intercepts = []
    for (a, b, sign), slope in zip(((0, 3, 1), (1, 4, -1)), rates):
        w = precision[:, a]*precision[:, b] / (precision[:, a]+precision[:, b]+1e-9)
        residual = phase[:, b]-phase[:, a]-slope*varying_field-sign*varying_polarity
        z = np.exp(1j*residual)
        angle = np.angle(z @ np.sqrt(w))
        for _ in range(3):
            angle = np.angle(z @ (np.sqrt(w)*np.exp(2*(np.cos(residual-angle)-1))))
        intercepts.append(angle)
    branches = np.arange(-4, 5)
    intercept_a = intercepts[0] + 2*np.pi*branches[:, None]
    intercept_b = intercepts[1] + 2*np.pi*branches
    offsets = (intercept_a + intercept_b) / rates.sum()
    phase_offsets = np.broadcast_to(intercept_a, offsets.shape) - rates[0]*offsets
    keep = (abs(offsets) < 78) & (abs(phase_offsets) < 3.65)
    offsets = offsets[keep]
    phase_offsets = phase_offsets[keep]
    candidate_field = varying_field + offsets[:, None]
    candidate_polarity = varying_polarity + phase_offsets[:, None]
    prediction = candidate_field[..., None]*rate + candidate_polarity[..., None]*odd
    clean, omit = _profile(phase, precision, prediction)
    cost_full = np.minimum(clean, omit.min(axis=-1))
    # Temper the cost of spatial-model errors and low-probability phase outliers.
    cost = np.where(full, cost_full, clean)
    score = np.log1p(cost/4).sum(axis=-1)
    score += .03*np.sum(np.maximum(abs(candidate_field)-65, 0)**2, axis=-1)
    order = np.argsort(score, kind='stable')
    selected = order[:1] if len(order) < 2 or score[order[1]]-score[order[0]] > 16 else order[:2]
    return [np.r_[offsets[j]/30, shape[:-2], phase_offsets[j], shape[-2:]] for j in selected]



def _phase_evidence(field, polarity, rate, odd, phase, precision, full):
    prediction = field[..., None]*rate + polarity[:, None]*odd
    clean, omit = _profile(phase, precision, prediction)
    costs = np.where(full, np.minimum(clean, omit.min(axis=-1)), clean)
    return 5*np.log1p(np.maximum(costs, 0)/5)


def _phase_score(coef, arguments):
    field_basis, affine, rate, odd, phase, precision, full, *_, penalty = arguments
    field = field_basis @ coef[:-3]
    energy = _phase_evidence(field, affine @ coef[-3:], rate, odd, phase, precision, full)
    outside = np.maximum(abs(field)-65, 0)
    return energy.sum() + .5*np.sum(coef**2*penalty) + .06*np.sum(outside**2)


def _refine_phase(coefficients, arguments, schedule):
    (field_basis, affine, rate, odd, phase, precision, full,
     rows, a, b, design, values, penalty) = arguments
    coefficients = coefficients.copy()
    for extra in schedule:
        f = field_basis @ coefficients[:-3]
        p = affine @ coefficients[-3:]
        pred = f[:, None]*rate + p[:, None]*odd
        clean, omit = _profile(phase, precision/(1 + extra**2*precision), pred)
        costs = np.column_stack((clean, omit))
        costs[~full, 1:] = np.inf
        posterior = np.exp(costs.min(axis=1, keepdims=True)-costs)
        posterior /= posterior.sum(axis=1, keepdims=True)
        total = precision.sum(axis=1)
        omit_weights = posterior[:, 1:]/(total[:, None]-precision+1e-9)
        common = posterior[:, 0]/(total+1e-9) + omit_weights.sum(axis=1)
        pair_weight = common[rows]-omit_weights[rows, a]-omit_weights[rows, b]
        weights = precision[rows, a]*precision[rows, b]*np.maximum(pair_weight, 0)
        residual = _wrap(values-design @ coefficients)
        variance = 1/precision[rows, a] + 1/precision[rows, b] + extra**2
        standardized = residual**2 / variance
        robust = 1/(1 + .025*np.sqrt(variance)*np.exp(np.minimum(standardized/2, 45)))
        weights *= robust/(1+extra**2*weights)
        coefficients += _ridge(design, residual, weights, penalty, coefficients)
        coefficients[-3:] = np.clip(coefficients[-3:], [-3.4, -1.8, -1.8], [3.4, 1.8, 1.8])
    return coefficients, weights


def _recover_lobe_wrap(coefficients, weights, arguments, lobes):
    """Test alternate local wraps against both echo polarities."""
    field_basis, affine, rate, odd, phase, precision, full, *_ = arguments
    grid = np.arange(-66., 67.)
    atoms = lobes[1][..., ::2]

    def evidence(field, polarity):
        return _phase_evidence(field, polarity, rate, odd, phase, precision, full)

    for _ in range(2):
        current = field_basis @ coefficients[:-3]
        polarity = affine @ coefficients[-3:]
        costs = evidence(grid[:, None], polarity).T.copy()
        if np.median(costs.min(axis=1)) > 9:
            break
        baseline = evidence(current, polarity).sum()
        best_cost = baseline - 9
        update = None
        for amplitude in (-42, -31, -22, -14, 14, 22, 31, 42):
            proposal = current[:, None] + amplitude*atoms
            lookup = np.clip(proposal-grid[0], 0, len(grid)-1.0001)
            j = lookup.astype(np.intp)
            ratio = lookup-j
            at_lower = np.take_along_axis(costs, j, axis=1)
            at_upper = np.take_along_axis(costs, j+1, axis=1)
            estimate = (at_lower+ratio*(at_upper-at_lower)
                        + .06*np.maximum(abs(proposal)-65, 0)**2).sum(axis=0)
            best = np.argmin(estimate)
            if estimate[best] < best_cost:
                best_cost = estimate[best]
                update = amplitude*atoms[:, best]
        if update is None:
            break
        fit = _ridge(field_basis, update, np.ones(len(update)), np.full(field_basis.shape[1], .015),
                     np.zeros(field_basis.shape[1]))
        trial = coefficients + np.r_[fit, 0, 0, 0]
        trial, new_weights = _refine_phase(trial, arguments, (.30, .19, .11, .06, .035, .035))
        if _phase_score(trial, arguments) >= _phase_score(coefficients, arguments) - 4:
            break
        coefficients, weights = trial, new_weights
    return coefficients, weights


def _lobe_dictionary(xy):
    centers = np.arange(-.4375, .45, .0875)
    widths = [.064, .101, .153, .216]
    cx, cy, sx, sy = np.meshgrid(centers, centers, widths, widths, indexing='ij')
    geometry = np.column_stack((cx.ravel(), cy.ravel(), np.log(sx.ravel()),
                                np.log(sy.ravel())))
    geometry = geometry[abs(geometry[:, 2] - geometry[:, 3]) < .87]
    dx = (xy[:, 0, None]-geometry[:, 0])*np.exp(-geometry[:, 2])
    dy = (xy[:, 1, None]-geometry[:, 1])*np.exp(-geometry[:, 3])
    dictionary = np.exp(-.5*(dx**2+dy**2))
    return geometry, dictionary


def _gaussians(xy, params):
    amp, cx, cy, sx, sy = params.T
    dx = (xy[:, 0, None]-cx)*np.exp(-sx)
    dy = (xy[:, 1, None]-cy)*np.exp(-sy)
    unit = np.exp(-.5*(dx**2+dy**2))
    lobes = amp*unit
    derivative = np.stack((unit, lobes*dx*np.exp(-sx), lobes*dy*np.exp(-sy),
                           lobes*dx**2, lobes*dy**2), axis=-1)
    return lobes.sum(axis=1), derivative.reshape(len(xy), -1)


def _fit_lobes(nav_xy, xy, field_basis, full_basis, affine, dictionary,
               rows, rate, odd, phase, weights):
    """Refine well-supported localized field structure with sparse Gaussian lobes."""
    if np.count_nonzero(weights > 1) < 35:
        return None
    geometry, atoms = dictionary
    background_count = 10
    background = field_basis[:, :background_count]
    linear = np.column_stack((rate[:, None]*background[rows],
                              odd[:, None]*affine[rows]))
    penalty = np.r_[.04, np.full(5, .55), np.full(4, 1.4), .03, .13, .13]
    coef = _ridge(linear, phase, weights, penalty, np.zeros(linear.shape[1]))
    information = np.bincount(rows, weights*rate**2, minlength=len(nav_xy))
    norm = np.sqrt(information @ (atoms**2)+.14)
    root = np.sqrt(weights)
    lobes = np.empty((0, 5))
    prediction = linear @ coef
    for _ in range(5):
        residual = phase - prediction
        contribution = np.bincount(rows, weights*rate*residual, minlength=len(nav_xy))
        correlation = contribution @ atoms / norm
        best = np.argmax(abs(correlation))
        if abs(correlation[best]) < 4.65:
            break
        lobes = np.vstack((lobes, np.r_[correlation[best]/norm[best], geometry[best]]))
        count = len(lobes)
        lower = np.tile([-55., -.59, -.59, np.log(.044), np.log(.044)], count)
        upper = np.tile([55., .55, .55, np.log(.30), np.log(.30)], count)
        lobes = np.clip(lobes.ravel(), lower+.00001, upper-.00001)
        initial = np.r_[coef, lobes]
        nlinear = len(coef)
        shrink = np.r_[np.sqrt(penalty), np.tile([.043, 0, 0, 0, 0], count)]

        def residuals(p):
            spatial, _ = _gaussians(nav_xy, p[nlinear:].reshape(-1, 5))
            return np.r_[root*(linear @ p[:nlinear] + rate*spatial[rows]-phase), shrink*p]

        def jacobian(p):
            _, derivative = _gaussians(nav_xy, p[nlinear:].reshape(-1, 5))
            return np.vstack((root[:, None]*np.column_stack((linear, rate[:, None]*derivative[rows])),
                              np.diag(shrink)))

        result = least_squares(residuals, initial, jac=jacobian, max_nfev=15,
                               bounds=(np.r_[np.full(nlinear, -np.inf), lower],
                                       np.r_[np.full(nlinear, np.inf), upper]),
                               ftol=.001)
        coef, lobes = result.x[:nlinear], result.x[nlinear:].reshape(-1, 5)
        spatial, _ = _gaussians(nav_xy, lobes)
        prediction = linear @ coef + rate*spatial[rows]

    # Leave a small smooth residual for features outside the lobe model.
    correction_design = np.column_stack((rate[:, None]*field_basis[rows],
                                         odd[:, None]*affine[rows]))
    correction_penalty = np.r_[.2, np.full(field_basis.shape[1]-1, 12.), .2, .6, .6]
    correction = _ridge(correction_design, phase-prediction, weights, correction_penalty,
                        np.zeros(correction_design.shape[1]))
    full_lobes, _ = _gaussians(xy, lobes)
    return (30*(coef[0]+correction[0]) + full_basis[:, :9] @ coef[1:10]
            + full_basis @ correction[1:-3] + full_lobes)


def _share_spatial_information(fits, basis, full_basis, scout):
    """Use recurring spatial structure when it predicts omitted navigator sites."""
    fields = np.stack([fit[0] for fit in fits])
    n = len(scout)
    if len(fields) < 6:
        return fields
    full_poly = np.column_stack((np.ones(n*n), full_basis[:, :5]))
    nav_poly = full_poly.reshape(n, n, -1)[::2, ::2].reshape(len(basis), -1)
    support = abs(scout.ravel())
    support = np.maximum(support, .05*np.max(support))
    coef = np.linalg.lstsq(full_poly*support[:, None], fields.T*support[:, None],
                           rcond=None)[0]
    residual_maps = fields - (full_poly @ coef).T
    nav_maps = residual_maps.reshape(-1, n, n)[:, ::2, ::2].reshape(len(fields), -1)
    y, x = np.mgrid[:n//2, :n//2]
    folds = (x.ravel()+2*y.ravel()) % 3
    base_penalty = np.r_[.02, np.ones(basis.shape[1]), .025, .12, .12]
    updated = fields.copy()
    for shot, (_, rows, rate, _, phase, weights, base_design) in enumerate(fits):
        if np.count_nonzero(weights > 1) < 35:
            continue
        # Construct the spatial modes without the shot whose field is being fitted.
        other = np.delete(nav_maps, shot, axis=0)
        other_full = np.delete(residual_maps, shot, axis=0)
        mean = other.mean(axis=0)
        centered = other - mean
        u, singular, _ = np.linalg.svd(centered, full_matrices=False)
        retained = np.flatnonzero(singular > .7*np.sqrt(len(basis)*len(other)))[:7]
        modes = centered.T @ u[:, retained] / np.sqrt(len(other)-1)
        design = np.column_stack((base_design, rate[:, None]*mean[rows, None],
                                   rate[:, None]*modes[rows]))
        shared_penalty = np.r_[base_penalty, 2., np.ones(len(retained))]
        flexible = shared_penalty.copy()
        flexible[6:len(base_penalty)-3] *= 7
        restricted = shared_penalty.copy()
        restricted[6:len(base_penalty)-3] *= 42
        models = ((base_design, base_penalty), (design, flexible), (design, restricted))
        errors = np.zeros(len(models))
        for fold in range(3):
            valid = folds[rows] == fold
            training = weights * ~valid
            for model, (a, reg) in enumerate(models):
                coeff = _ridge(a, phase, training, reg, np.zeros(len(reg)))
                residual = _wrap(phase[valid]-a[valid] @ coeff)
                errors[model] += np.sum(np.log1p(weights[valid]*residual**2/4))
        chosen = np.argmin(errors[1:])+1
        penalty = models[chosen][1]
        improvement = errors[0] - errors[chosen]
        blend = np.clip((improvement-1.0)/max(4., .11*errors[0]), 0, .90)
        if blend == 0:
            continue
        p = _ridge(design, phase, weights, penalty, np.zeros(len(penalty)))
        full_modes = (other_full-other_full.mean(axis=0)).T @ u[:, retained]
        full_modes /= np.sqrt(len(other)-1)
        predicted = (30*p[0] + full_basis @ p[1:len(base_penalty)-3]
                     + other_full.mean(axis=0)*p[len(base_penalty)]
                     + full_modes @ p[len(base_penalty)+1:])
        updated[shot] = (1-blend)*fields[shot] + blend*np.clip(predicted, -65, 65)
    return updated
