# item_10
cat >> datasets.py <<'PY'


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
    keep = values > .055
    projection = vectors[:, keep] / np.sqrt(values[keep])
    nav_basis = np.column_stack((polynomial(nav_xy),
                                vectors[:, keep] * np.sqrt(values[keep])))
    full_basis = np.column_stack((polynomial(xy), covariance(xy, nav_xy) @ projection))
    center = nav_basis.mean(axis=0)
    return nav_basis - center, full_basis - center


def _ridge(design, residual, weights, penalty, coefficients):
    from scipy.linalg import solve
    weighted = design.T * weights
    normal = weighted @ design
    normal.flat[::len(normal)+1] += penalty
    return solve(normal, weighted @ residual - penalty*coefficients,
                 assume_a='pos', check_finite=False)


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
    omit_cost += 4.8
    omit_cost = np.where(precision > 0, omit_cost, np.inf)
    return clean_cost, omit_cost


def _estimate_shot(nav, times, nav_xy, full_xy, basis, full_basis):
    echoes = len(times)
    phase = np.angle(nav)
    observed = abs(nav) > 0
    strength = np.ma.median(np.ma.array(abs(nav)*np.exp(9*times),
                                       mask=~observed), axis=1).filled(0)
    precision = observed * np.clip(2*(strength[:, None]*np.exp(-9*times)/.092)**2,
                                   .05, 1200)
    full = observed.sum(axis=1) == echoes
    pair_a, pair_b = np.triu_indices(echoes, 1)
    rate = 2*np.pi*(times-times[0])
    odd = np.arange(echoes) % 2
    affine = np.column_stack((np.ones(len(nav_xy)), 3*nav_xy))
    rates = rate[[3, 4]] - rate[[0, 1]]
    shape = _spatial_shape(nav_xy, basis, phase, precision, rates)
    varying_field = basis @ shape[:-2]
    varying_polarity = affine[:, 1:] @ shape[-2:]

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
    best = np.argmin(score)

    field_basis = np.column_stack((np.full(len(basis), 30.), basis))
    coefficients = np.r_[offsets[best]/30, shape[:-2], phase_offsets[best], shape[-2:]]
    delta_rate = rate[pair_b] - rate[pair_a]
    delta_odd = odd[pair_b] - odd[pair_a]
    rows, pairs = np.nonzero(observed[:, pair_a] & observed[:, pair_b])
    a, b = pair_a[pairs], pair_b[pairs]
    design = np.column_stack((delta_rate[pairs, None]*field_basis[rows],
                              delta_odd[pairs, None]*affine[rows]))
    values = phase[rows, b] - phase[rows, a]
    penalty = np.r_[.02, np.ones(basis.shape[1]), .025, .12, .12]
    for extra in (.5, .34, .23, .14, .09, .06, .04, .035, .035, .035, .035):
        f = field_basis @ coefficients[:-3]
        p = affine @ coefficients[-3:]
        pred = f[:, None]*rate + p[:, None]*odd
        clean, omit = _profile(phase, precision/(1 + extra**2*precision), pred)
        bad = full & (omit.min(axis=1) < clean)
        weights_echo = precision.copy()
        weights_echo[bad, omit[bad].argmin(axis=1)] = 0
        weights = (weights_echo[rows, a]*weights_echo[rows, b]
                   / (weights_echo.sum(axis=1)[rows]+1e-9))
        residual = _wrap(values-design @ coefficients)
        variance = 1/precision[rows, a] + 1/precision[rows, b] + extra**2
        standardized = residual**2 / variance
        robust = 1/(1 + .025*np.sqrt(variance)*np.exp(np.minimum(standardized/2, 45)))
        weights *= robust/(1+extra**2*weights)
        coefficients += _ridge(design, residual, weights, penalty, coefficients)
    return np.clip(30*coefficients[0] + full_basis @ coefficients[1:-3], -65, 65)
PY
python3 - <<'PY'
p='datasets.py'
s=open(p).read().replace('        raise NotImplementedError','''        from threadpoolctl import threadpool_limits

        nav = self.scan['nav']
        nav_xy = self.scan['xy'][::2, ::2].reshape(-1, 2)
        with threadpool_limits(limits=2):
            basis, full_basis = _field_basis(nav_xy, self.grd)
            field = [_estimate_shot(shot.reshape(len(shot), -1).T,
                                    self.scan['times'], nav_xy, self.grd,
                                    basis, full_basis) for shot in nav]
        return np.asarray(field).reshape(len(nav), *self.scan['xy'].shape[:2])''')
open(p,'w').write(s)
PY
cat > grogify.py <<'PY'
"""One-time calibration entry point."""
import numpy as np
from scipy.linalg import solve_triangular
from threadpoolctl import threadpool_limits

from datasets import Calibration


def _channel_gains(scan):
    """Fit a shared magnetization per pilot site with mixture noise weights."""
    pilot = scan['pilot'].reshape(*scan['pilot'].shape[:2], -1)
    moving = scan['moving'][:, :, ::2, ::2].reshape(pilot.shape)
    present = (abs(pilot) > 0)
    gains = np.ones(pilot.shape[:2], dtype=complex)
    weights = present.astype(float)
    base_var, impulse_var = .029**2, .32**2 + .029**2
    for _ in range(24):
        response = gains[..., None]*moving
        magnetization = (np.sum(weights*response.conj()*pilot, axis=1)
                          / (np.sum(weights*abs(response)**2, axis=1)+1e-20))
        model = moving*magnetization[:, None, :]
        information = np.sum(weights*abs(model)**2, axis=2)
        updated = (np.sum(weights*model.conj()*pilot, axis=2)+1e-8) / (information+1e-8)
        log_gain = np.log(np.where(abs(updated) > .05, updated, 1))
        log_gain -= log_gain.mean(axis=1, keepdims=True)
        gains = np.exp(log_gain)
        squared = abs(pilot-gains[..., None]*model)**2
        odds = .065/.935 * base_var/impulse_var
        inlier = 1/(1+odds*np.exp(np.minimum(squared*(1/base_var-1/impulse_var), 60)))
        weights = present*(inlier+(1-inlier)*base_var/impulse_var)
    return gains


def _scout_prior(scout, xy):
    """Texture variance and coherent modes from the independent scout."""
    from scipy.ndimage import gaussian_filter

    magnitude = abs(scout)
    noise = np.quantile(magnitude, .20)
    texture = gaussian_filter(np.maximum(magnitude**2-noise**2, 0), .65)
    texture = .11*texture + .0001*np.max(texture) + 1e-9
    y, x = np.mgrid[-3:4, -3:4]
    frequencies = np.column_stack((x.ravel(), y.ravel()))
    mode_strength = .055*np.exp(-np.sum(frequencies**2, axis=1)/4)
    mode_strength[len(mode_strength)//2] = .8
    modes = (scout.ravel()[:, None]*np.exp(2j*np.pi*(xy @ frequencies.T))
             *np.sqrt(mode_strength))
    return texture.ravel(), modes


def _kernel_systems(data, field, gains):
    scan = data.scan
    n, shots, taps, _ = data.src_vecs.shape
    coils = len(data.img_cal)
    cov_factor = np.linalg.cholesky(scan['cov'])
    white = solve_triangular(cov_factor, np.eye(coils), lower=True)
    texture, modes = _scout_prior(scan['scout'], data.grd)
    texture = np.sqrt(texture) / n
    modes /= n
    moving = scan['moving'].reshape(shots, coils, -1)
    reference = data.img_cal
    cartesian_phase = np.exp(-2j*np.pi * (scan['targets'] @ data.grd.T))
    systems = []
    for shot in range(shots):
        physical = moving[shot]*gains[shot, :, None]
        encoded = (white @ physical)*np.exp(2j*np.pi*scan['te']*field[shot].ravel())
        for i in range(n):
            locations = np.clip(i+np.arange(taps)-taps//2, 0, n-1)
            _, unique = np.unique(locations, return_index=True)
            phase = np.exp(-2j*np.pi * (data.src_vecs[i, shot, unique] @ data.grd.T))
            source = (phase[:, None, :]*encoded).reshape(-1, n*n)
            spatial = source*texture
            target = reference*texture
            local_modes = cartesian_phase[i, shot, :, None]*modes
            a = source @ local_modes
            b = reference @ local_modes
            gram = spatial @ spatial.conj().T + a @ a.conj().T
            cross = target @ spatial.conj().T + b @ a.conj().T
            eigenvalues, vectors = np.linalg.eigh(gram)
            projected = cross @ vectors
            powers = np.sum(abs(projected)**2, axis=0)/coils
            systems.append((i, shot, unique, vectors, projected, powers,
                            np.maximum(eigenvalues, 0)))
    return white, systems


def _fit_bank(data, field, gains):
    scan = data.scan
    n, shots, taps, _ = data.src_vecs.shape
    coils = len(data.img_cal)
    white, systems = _kernel_systems(data, field, gains)
    reg = float(scan['sigma'])**2
    # A shared noise price lets well-conditioned samples carry more detail.
    cov = scan['cov']
    coupling = np.linalg.norm(cov-np.eye(coils))/np.sqrt(coils)
    budget = .735 - .175*np.clip((coupling-.68)/.85, 0, 1)
    def variance(price):
        return np.mean([np.sum(power/(eig+price)**2)
                        for _, _, _, _, _, power, eig in systems])
    if variance(reg) > budget**2:
        low, high = reg, reg*2
        while variance(high) > budget**2:
            low, high = high, high*2
        for _ in range(21):
            middle = (low+high)/2
            if variance(middle) > budget**2:
                low = middle
            else:
                high = middle
        reg = high
    bank = np.zeros((n, shots, coils, taps, coils), dtype=complex)
    for i, shot, unique, vectors, projected, powers, eigenvalues in systems:
        denominator = eigenvalues+reg
        v = np.sum(powers/denominator**2)
        operator = (projected/denominator) @ vectors.conj().T
        operator = (operator.reshape(coils, -1, coils) @ white)
        operator /= max(1, np.sqrt(v)/4, np.max(abs(operator))/5)
        bank[i, shot][:, unique, :] = operator
    return bank


def calibrate(scan):
    data = Calibration(scan)
    with threadpool_limits(limits=2):
        field = data.estimate()
        bank = _fit_bank(data, field, _channel_gains(scan))
    return field, bank
PY
# item_26
python3 - <<'PY'
p='grogify.py';s=open(p).read()
s=s.replace('    magnitude = abs(scout)','''    n = len(scout)
    frequencies_fft = np.fft.fftfreq(n)
    radius2 = frequencies_fft[:, None]**2 + frequencies_fft**2
    spectrum = np.fft.fft2(scout)
    # A bounded inverse of modest scout blur recovers coherent edge contrast.
    inverse_blur = np.exp(2*np.pi**2*.75**2*radius2)
    taper = 1/(1+(radius2/.095)**4)
    coherent = np.fft.ifft2(spectrum*inverse_blur*taper)

    magnitude = abs(scout)''')
s=s.replace('scout.ravel()[:, None]','coherent.ravel()[:, None]')
s=s.replace('    systems = []','''    source_locations = scan['targets'].astype(float) + data.src_vecs[:, :, taps//2]
    acquired_phase = np.exp(-2j*np.pi * (source_locations @ data.grd.T))
    systems = []''')
s=s.replace('        for i in range(n):','''        actual_encoding = acquired_phase[:, shot, None, :]*encoded
        source_modes = (actual_encoding.reshape(-1, n*n) @ modes).reshape(n, coils, -1)
        target_modes = ((cartesian_phase[:, shot, None, :]*reference)
                        .reshape(-1, n*n) @ modes).reshape(n, coils, -1)
        for i in range(n):''')
s=s.replace('            _, unique = np.unique(locations, return_index=True)','''            unique = np.r_[0, np.flatnonzero(np.diff(locations))+1]''')
s=s.replace('            local_modes = cartesian_phase[i, shot, :, None]*modes\n            a = source @ local_modes\n            b = reference @ local_modes','            a = source_modes[locations[unique]].reshape(len(source), -1)\n            b = target_modes[i]')
open(p,'w').write(s)
PY
# item_30
python3 - <<'PY'
p='datasets.py';s=open(p).read()
s=s.replace('threadpool_limits(limits=2)','threadpool_limits(limits=1)')
s=s.replace('def _estimate_shot(nav, times, nav_xy, full_xy, basis, full_basis):','def _estimate_shot(nav, times, nav_xy, basis, full_basis):')
s=s.replace('self.scan[\'times\'], nav_xy, self.grd,','self.scan[\'times\'], nav_xy,')
a=s.index('    from scipy.linalg import solve');b=s.index('\n\ndef _spatial_shape',a)
s=s[:a]+'''    from scipy.linalg.blas import dsyrk
    from scipy.linalg.lapack import dposv

    root = np.sqrt(weights)
    weighted = (design.T * root).T
    normal = dsyrk(1., weighted, trans=1, lower=1)
    normal.flat[::len(normal)+1] += penalty
    rhs = weighted.T @ (root*residual) - penalty*coefficients
    return dposv(normal, rhs, lower=1, overwrite_a=1, overwrite_b=1)[1]
'''+s[b:]
s=s.replace('values > .055','values > .16')
s=s.replace('shape = _spatial_shape(nav_xy, basis, phase, precision, rates)','''coarse = np.r_[np.arange(9), np.arange(max(9, basis.shape[1]-44), basis.shape[1])]
    coarse_shape = _spatial_shape(nav_xy, basis[:, coarse], phase, precision, rates)
    shape = np.zeros(basis.shape[1]+2)
    shape[coarse] = coarse_shape[:-2]
    shape[-2:] = coarse_shape[-2:]''')
open(p,'w').write(s)
PY
sed -i 's/threadpool_limits(limits=2)/threadpool_limits(limits=1)/' grogify.py
# item_32
python3 - <<'PY'
p='datasets.py';s=open(p).read();s=s.replace('            field = [_estimate_shot','            lobes = _lobe_dictionary(nav_xy)\n            field = [_estimate_shot').replace('basis, full_basis) for shot in nav]','basis, full_basis, self.grd, lobes) for shot in nav]').replace('def _estimate_shot(nav, times, nav_xy, basis, full_basis):','def _estimate_shot(nav, times, nav_xy, basis, full_basis, xy, lobes):')
s=s.replace('    return np.clip(30*coefficients[0] + full_basis @ coefficients[1:-3], -65, 65)','''    smooth = 30*coefficients[0] + full_basis @ coefficients[1:-3]
    linear_phase = design @ coefficients + _wrap(values-design @ coefficients)
    sparse = _fit_lobes(nav_xy, xy, field_basis, full_basis, affine, lobes,
                        rows, delta_rate[pairs], delta_odd[pairs], linear_phase, weights)
    if sparse is not None:
        smooth = .25*smooth + .75*sparse
    return np.clip(smooth, -65, 65)''')
open(p,'w').write(s)
PY
cat >>datasets.py <<'PY'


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
    from scipy.optimize import least_squares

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
        if abs(correlation[best]) < 4.1:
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
PY
# item_41
python3 - <<'PY'
p='datasets.py';s=open(p).read()
a=s.index('    for extra in (.5,'); b=s.index('    smooth =',a)
body=s[a:b].replace('    for extra in (.5, .34, .23, .14, .09, .06, .04, .035, .035, .035, .035):','    for extra in schedule:')
s=s[:a]+'''    arguments = (field_basis, affine, rate, odd, phase, precision, full, rows,
                 a, b, design, values, penalty)
    coefficients, weights = _refine_phase(coefficients, arguments,
                                          (.5, .34, .23, .14, .09, .06, .04, .035, .035, .035))
    if len(rows) >= 35:
        coefficients, weights = _recover_lobe_wrap(coefficients, weights, arguments, lobes)
'''+s[b:]
i=s.index('\n\ndef _lobe_dictionary')
s=s[:i]+'''

def _refine_phase(coefficients, arguments, schedule):
    field_basis, affine, rate, odd, phase, precision, full, rows, a, b, design, values, penalty = arguments
    coefficients = coefficients.copy()
'''+body+'''    return coefficients, weights


def _recover_lobe_wrap(coefficients, weights, arguments, lobes):
    """Test alternate local wraps against both echo polarities."""
    field_basis, affine, rate, odd, phase, precision, full, *_ = arguments
    grid = np.arange(-66., 67.)
    atoms = lobes[1][..., ::2]

    def evidence(field, polarity):
        prediction = field[..., None]*rate + polarity[:, None]*odd
        clean, omit = _profile(phase, precision, prediction)
        costs = np.where(full, np.minimum(clean, omit.min(axis=-1)), clean)
        return 5*np.log1p(costs/5)

    def score(coef):
        current_field = field_basis @ coef[:-3]
        return (evidence(current_field, affine @ coef[-3:]).sum()
                + .25*np.sum(coef**2)
                + .06*np.sum(np.maximum(abs(current_field)-65, 0)**2))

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
        if score(trial) >= score(coefficients) - 4:
            break
        coefficients, weights = trial, new_weights
    return coefficients, weights
'''+s[i:]
open(p,'w').write(s)
PY
# item_58
python3 - <<'PY'
p='datasets.py';s=open(p).read()
a=s.index('    coarse_shape =');b=s.index('    # Each pair',a)
init=s[a:b]
c=s.index('    field_basis =',b)
branch=s[b:c]
s=s[:a]+'''    seeds = []
    for columns in (coarse, np.arange(9)):
        shape = np.zeros(basis.shape[1]+2)
        estimate = _spatial_shape(nav_xy, basis[:, columns], phase, precision, rates)
        shape[columns], shape[-2:] = estimate[:-2], estimate[-2:]
        seeds.extend(_phase_branches(basis, affine, shape, rate, odd, phase, precision, full))
'''+s[c:]
s=s.replace('    coefficients = np.r_[offsets[best]/30, shape[:-2], phase_offsets[best], shape[-2:]]\n','')
a=s.index('    coefficients, weights = _refine_phase(coefficients, arguments,');b=s.index('    if len(rows)',a)
s=s[:a]+'''    schedule = (.55, .36, .24, .15, .09, .05, .035, .035, .035, .035)
    trials = [_refine_phase(seed, arguments, schedule) for seed in seeds]
    coefficients, weights = min(trials, key=lambda trial: _phase_score(trial[0], arguments))
'''+s[b:]
c=s.index('\n\ndef _refine_phase')
s=s[:c]+'''

def _phase_branches(basis, affine, shape, rate, odd, phase, precision, full):
    varying_field = basis @ shape[:-2]
    varying_polarity = affine[:, 1:] @ shape[-2:]
    rates = rate[[3, 4]] - rate[[0, 1]]
'''+branch.replace('    best = np.argmin(score)','''    order = np.argsort(score, kind='stable')
    selected = order[:1] if len(order) < 2 or score[order[1]]-score[order[0]] > 16 else order[:2]
    return [np.r_[offsets[j]/30, shape[:-2], phase_offsets[j], shape[-2:]] for j in selected]''')+'''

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
'''+s[c:]
s=s.replace('        coefficients += _ridge(design, residual, weights, penalty, coefficients)','''        coefficients += _ridge(design, residual, weights, penalty, coefficients)
        coefficients[-3:] = np.clip(coefficients[-3:], [-3.4, -1.8, -1.8], [3.4, 1.8, 1.8])''')
a=s.index('    def evidence(');b=s.index('    for _ in range(2):',a)
s=s[:a]+'''    def evidence(field, polarity):
        return _phase_evidence(field, polarity, rate, odd, phase, precision, full)

'''+s[b:]
s=s.replace('if score(trial) >= score(coefficients) - 4:','if _phase_score(trial, arguments) >= _phase_score(coefficients, arguments) - 4:')
open(p,'w').write(s)
PY
# item_60
python3 - <<'PY'
p='grogify.py';s=open(p).read()
s=s.replace('2*np.pi**2*.75**2','2*np.pi**2*.95**2').replace('radius2/.095','radius2/.105')
s=s.replace('    texture = .11*texture + .0001*np.max(texture) + 1e-9','''    edge_power = sum(abs(np.gradient(coherent, axis=axis))**2 for axis in (0, 1))
    texture = (.085*texture + .24*gaussian_filter(edge_power, .75)
               + .0001*np.max(texture) + 1e-9)''')
s=s.replace('    mode_strength[len(mode_strength)//2] = .8','    mode_strength[len(mode_strength)//2] = 1.25')
a=s.index('    return texture.ravel(), modes')
s=s[:a]+'''    # Include uncertainty in the scout resolution and smooth contrast.
    blur_modes = (coherent - scout).ravel()[:, None] * np.exp(
        2j*np.pi*(xy @ frequencies[np.sum(frequencies**2, axis=1) <= 2].T))
    return texture.ravel(), np.column_stack((modes, .31*blur_modes))
'''+s[a+len('    return texture.ravel(), modes\n'):]
a=s.index('    systems = []');b=s.index('            gram =',a)
s=s[:a]+'''    freq = np.fft.fftfreq(n)
    radius2 = freq[:, None]**2 + freq**2
    texture_spectrum = np.sqrt(.32+.68*np.exp(-4*np.pi**2*.87**2*radius2))

    def texture_features(encoding):
        weighted = (encoding*texture).reshape(n, coils, n, n)
        features = np.fft.fft2(weighted, axes=(-2, -1), norm='ortho')
        return (features*texture_spectrum).reshape(n, coils, n*n)

    systems = []
    tap_offsets = np.arange(taps)-taps//2
    for shot in range(shots):
        physical = moving[shot]*gains[shot, :, None]
        encoded = (white @ physical)*np.exp(2j*np.pi*scan['te']*field[shot].ravel())
        actual_encoding = acquired_phase[:, shot, None, :]*encoded
        target_encoding = cartesian_phase[:, shot, None, :]*reference
        source_modes = (actual_encoding.reshape(-1, n*n) @ modes).reshape(n, coils, -1)
        target_modes = (target_encoding.reshape(-1, n*n) @ modes).reshape(n, coils, -1)
        source_features = texture_features(actual_encoding)
        target_features = texture_features(target_encoding)
        for i in range(n):
            locations = np.clip(i+tap_offsets, 0, n-1)
            unique = np.r_[0, np.flatnonzero(np.diff(locations))+1]
            ids = locations[unique]
            spatial = source_features[ids].reshape(-1, n*n)
            target = target_features[i]
            a = source_modes[ids].reshape(len(spatial), -1)
            b = target_modes[i]
'''+s[b:]
open(p,'w').write(s)
PY
# item_63
python3 - <<'PY'
p='datasets.py';s=open(p).read()
a=s.index('            field = [_estimate_shot');b=s.index('        return np.asarray(field)',a)
s=s[:a]+'''            fits = [_estimate_shot(shot.reshape(len(shot), -1).T,
                                   self.scan['times'], nav_xy,
                                   basis, full_basis, self.grd, lobes) for shot in nav]
            field = _share_spatial_information(fits, basis, full_basis,
                                               self.scan['scout'])
'''+s[b:]
s=s.replace('    return np.clip(smooth, -65, 65)\n\n\ndef _phase_branches','''    return (np.clip(smooth, -65, 65), rows, delta_rate[pairs], delta_odd[pairs],
            linear_phase, weights, design)


def _phase_branches''')
open(p,'w').write(s)
PY
cat >>datasets.py <<'PY'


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
        penalty = np.r_[base_penalty, 2., np.ones(len(retained))]
        penalty[6:-3-len(retained)-1] *= 12
        errors = np.zeros(2)
        for fold in range(3):
            valid = folds[rows] == fold
            training = weights * ~valid
            for model, (a, reg) in enumerate(((base_design, base_penalty), (design, penalty))):
                coeff = _ridge(a, phase, training, reg, np.zeros(len(reg)))
                residual = _wrap(phase[valid]-a[valid] @ coeff)
                errors[model] += np.sum(np.log1p(weights[valid]*residual**2/4))
        improvement = errors[0] - errors[1]
        blend = np.clip((improvement-1.0)/max(4., .11*errors[0]), 0, .85)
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
PY
# item_70
python3 - <<'PY'
p='grogify.py';s=open(p).read().replace('    def variance(price):\n        return np.mean([np.sum(power/(eig+price)**2)\n                        for _, _, _, _, _, power, eig in systems])','''    kweight = 1 + 2.2*np.sum(np.sin(np.pi*scan['targets']/n)**2, axis=-1)
    def variance(price):
        return np.mean([np.sum(power/(eig+reg+(price-reg)/kweight[i, shot])**2)
                        for i, shot, _, _, _, power, eig in systems])''').replace('    if variance(reg) > budget**2:','    base_reg = reg\n    if variance(reg) > budget**2:').replace('        denominator = eigenvalues+reg','        denominator = eigenvalues + base_reg + (reg-base_reg)/kweight[i, shot]')
open(p,'w').write(s)
PY
# item_79
python3 - <<'PY'
p='datasets.py';s=open(p).read().replace('    omit_cost += 4.8','    omit_cost += 3.5 + .5*np.log1p(2*np.pi*precision)')
s=s.replace('    precision = observed * np.clip(2*(strength[:, None]*np.exp(-9*times)/.092)**2,\n                                   .05, 1200)','''    amplitude = np.sqrt(np.maximum(strength**2-.005, .00055))
    expected = amplitude[:, None]*np.exp(-9*times)
    precision = observed*np.clip(2*expected*abs(nav)/.092**2, .04, 1600)''')
s=s.replace('''        bad = full & (omit.min(axis=1) < clean)
        weights_echo = precision.copy()
        weights_echo[bad, omit[bad].argmin(axis=1)] = 0
        weights = (weights_echo[rows, a]*weights_echo[rows, b]
                   / (weights_echo.sum(axis=1)[rows]+1e-9))''','''        costs = np.column_stack((clean, omit))
        posterior = np.exp(costs.min(axis=1, keepdims=True)-costs)
        posterior[~full, 1:] = 0
        posterior /= posterior.sum(axis=1, keepdims=True)
        total = precision.sum(axis=1)
        omit_weights = posterior[:, 1:]/(total[:, None]-precision+1e-9)
        common = posterior[:, 0]/(total+1e-9) + omit_weights.sum(axis=1)
        pair_weight = common[rows]-omit_weights[rows, a]-omit_weights[rows, b]
        weights = precision[rows, a]*precision[rows, b]*np.maximum(pair_weight, 0)''')
open(p,'w').write(s)
PY
# item_81
python3 - <<'PY'
p='datasets.py';s=open(p).read().replace('        posterior = np.exp(costs.min(axis=1, keepdims=True)-costs)\n        posterior[~full, 1:] = 0','        costs[~full, 1:] = np.inf\n        posterior = np.exp(costs.min(axis=1, keepdims=True)-costs)')
open(p,'w').write(s)
p='grogify.py';s=open(p).read().replace('    inverse_blur = np.exp(2*np.pi**2*.95**2*radius2)','    inverse_blur = np.minimum(np.exp(2*np.pi**2*.95**2*radius2), 3.5)').replace('    blur_modes = (coherent - scout).ravel()[:, None] * np.exp(','    contrast = gaussian_filter(coherent - scout, .55)\n    blur_modes = contrast.ravel()[:, None] * np.exp(')
s=s.replace('    reg = float(scan[\'sigma\'])**2','    base_reg = max(float(scan[\'sigma\'])**2, 1e-12)\n    reg = base_reg').replace('eig+reg+(price-reg)/kweight','eig+base_reg+(price-base_reg)/kweight').replace('    base_reg = reg\n','')
s=s.replace('np.sqrt(v)/4, np.max(abs(operator))/5','np.sqrt(v)/3.999999, np.max(abs(operator))/4.999999')
open(p,'w').write(s)
PY
# item_85
python3 - <<'PY'
p='datasets.py';s=open(p).read().replace('smooth = .25*smooth + .75*sparse','smooth = .12*smooth + .88*sparse').replace(' < 4.1:', ' < 4.65:')
a=s.index('        penalty = np.r_[base_penalty, 2.');b=s.index('        if blend == 0:',a)
s=s[:a]+'''        shared_penalty = np.r_[base_penalty, 2., np.ones(len(retained))]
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
'''+s[b:]
open(p,'w').write(s)
PY
# item_90
python3 - <<'PY'
p='datasets.py'
s=open(p).read()
s=s.replace('"""Spatial calibration for one slice. All arrays here use NumPy."""\nimport numpy as np', '''"""Navigator field calibration for one slice."""
import numpy as np
from scipy.linalg.blas import dsyrk
from scipy.linalg.lapack import dposv
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits''')
s=s.replace('        from threadpoolctl import threadpool_limits\n\n','').replace('    from scipy.linalg.blas import dsyrk\n    from scipy.linalg.lapack import dposv\n\n','').replace('    from scipy.optimize import least_squares\n\n','')
s=s.replace('        source_batch_temp = self.scan[\'moving\'][shot].reshape(len(self.img_cal),-1)[:,voxel_inds].T * source_phase[:,None]\n        exps = np.exp(-2j * np.pi * np.einsum(\'bd,jd->bj\',grd_batch,src_vecs_batch))\n        source_batch = np.einsum(\'bc,bj->bjc\',source_batch_temp,exps)', '''        moving = self.scan['moving'][shot].reshape(len(self.img_cal), -1)
        source_batch_temp = moving[:, voxel_inds].T * source_phase[:, None]
        exps = np.exp(-2j*np.pi*np.einsum('bd,jd->bj', grd_batch, src_vecs_batch))
        source_batch = np.einsum('bc,bj->bjc', source_batch_temp, exps)''')
s=s.replace('    field_basis, affine, rate, odd, phase, precision, full, rows, a, b, design, values, penalty = arguments','''    (field_basis, affine, rate, odd, phase, precision, full,
     rows, a, b, design, values, penalty) = arguments''')
open(p,'w').write(s)
p='grogify.py';s=open(p).read()
s=s.replace('from scipy.linalg import solve_triangular','from scipy.linalg import solve_triangular\nfrom scipy.ndimage import gaussian_filter')
s=s.replace('    from scipy.ndimage import gaussian_filter\n\n','')
s=s.replace('    present = (abs(pilot) > 0)','    present = abs(pilot) > 0')
s=s.replace('            unique = np.r_[0, np.flatnonzero(np.diff(locations))+1]','''            # Repeated edge taps share one noise realization.
            unique = np.r_[0, np.flatnonzero(np.diff(locations))+1]''')
open(p,'w').write(s)
PY
# item_93
python3 - <<'PY'
p='grogify.py';s=open(p).read()
s=s.replace('''        v = np.sum(powers/denominator**2)
        operator = (projected/denominator) @ vectors.conj().T
        operator = (operator.reshape(coils, -1, coils) @ white)
        operator /= max(1, np.sqrt(v)/3.999999, np.max(abs(operator))/4.999999)
        bank[i, shot][:, unique, :] = operator''','''        whitened = (projected/denominator) @ vectors.conj().T
        operator = whitened.reshape(coils, -1, coils) @ white
        row_scale = np.maximum(1, np.max(abs(operator), axis=(1, 2))/4.999999)
        noise_gain = np.linalg.norm(whitened/row_scale[:, None])/np.sqrt(coils)
        scale = row_scale * max(1, noise_gain/3.999999)
        bank[i, shot][:, unique, :] = operator/scale[:, None, None]''')
s=s.replace('for i, shot, unique, vectors, projected, powers, eigenvalues in systems:', 'for i, shot, unique, vectors, projected, _, eigenvalues in systems:')
open(p,'w').write(s)
PY
