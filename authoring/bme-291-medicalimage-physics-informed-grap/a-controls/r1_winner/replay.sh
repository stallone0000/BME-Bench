#!/bin/bash
set -eu
# Step 10
python3 - <<'PY'
from pathlib import Path
p=Path('main.py')
prefix=p.read_text().split('# --- implementation ---\n')[0]
p.write_text(prefix+'''# --- implementation ---
def _quadratics(points):
    x, y, z = points.T
    return np.column_stack((np.ones(len(x)), x, y, z,
                            x*x, y*y, z*z, x*y, x*z, y*z))


def background(data):
    """Robustly fit the unwrapped stationary-tissue offsets."""
    valid = np.isfinite(data.static).all(axis=1) & np.isfinite(data.static_pos).all(axis=1)
    points = data.static_pos[valid]
    if len(points) == 0:
        return np.zeros_like(data.pos)
    center = points.mean(axis=0)
    scale = np.maximum(points.std(axis=0), 1e-12)
    design = _quadratics((points - center) / scale)
    samples = data.static[valid]
    weights = np.ones(len(points))
    for iteration in range(13):
        root = np.sqrt(weights)[:, None]
        coef = np.linalg.lstsq(root * design, root * samples, rcond=1e-10)[0]
        residual = np.linalg.norm(samples - design @ coef, axis=1)
        noise = max(np.median(residual) / 1.54, 0.003)
        cutoff = (3.2 if iteration < 3 else 4.3) * noise
        ratio = residual / cutoff
        if iteration < 3:
            weights = 1 / np.maximum(1, ratio)
        else:
            weights = np.maximum(1 - ratio**2, 0)**2
    return _quadratics((data.pos - center) / scale) @ coef
''')
PY
cat >> /dev/null <<'EOF'
EOF
python3 - <<'PY'
from pathlib import Path
p=Path('transforms/fem.py')
p.write_text(p.read_text().split('# --- implementation ---\n')[0]+'# --- implementation ---\n')
PY
cat >> transforms/fem.py <<'PY'
from numpy.polynomial import Polynomial
from numpy.polynomial.legendre import Legendre
from scipy.linalg import solve
from scipy.special import i0e, jacobi


def _radial(order, angular, weight):
    """Jacobi polynomial in squared normalized radius."""
    return Polynomial(jacobi(order, weight, angular).c[::-1])(Polynomial([-1, 2]))


def _harmonic(x, y, degree, sine):
    xy = x + 1j*y
    value = xy**degree
    dx = degree * xy**max(0, degree - 1)
    if sine:
        return value.imag, dx.imag, dx.real
    return value.real, dx.real, -dx.imag


def _gradient(x, y, s, harmonic, radial):
    value, dx, dy = harmonic
    deriv = 2 * value * radial.deriv()(s)
    profile = radial(s)
    return np.column_stack((dx * profile + x * deriv, dy * profile + y * deriv))


def _potential(radial, degree):
    """Invert div((1-r²) grad ψ) after extracting one wall factor."""
    rhs = radial.coef.copy()
    result = np.zeros(len(rhs))
    for l in range(len(rhs)-1, -1, -1):
        upper = 4*l*(degree + l)
        diagonal = -upper - 4*(degree + 2*l)
        if diagonal:
            result[l] = rhs[l] / diagonal
        if l:
            rhs[l-1] -= upper * result[l]
    return Polynomial(result)


def _flow_space(data, interior):
    """Build flux-constrained disk modes in the moving cross sections."""
    section = data.section[interior]
    radius = data.radius[section]
    area = data.area[interior]
    slope = data.slope[interior]
    x, y = data.uv[interior].T
    s = x*x + y*y
    wall_factor = np.maximum(1-s, 0)
    k = len(data.z)
    speed = data.flux / (np.pi * radius**2)
    area_fraction = area / (np.pi * radius**2)

    def section_sum(field):
        return np.bincount(section, weights=area_fraction * field, minlength=k)[section]

    base = wall_factor / np.maximum(section_sum(wall_factor), 1e-12)
    base_local = speed[:, None] * np.column_stack((slope * base[:, None], base))
    z_half = max((data.z[-1] - data.z[0])/2, 0.001)
    z = (data.z[section] - (data.z[0]+data.z[-1])/2) / z_half
    temporal = []
    for order in range(6):
        poly = Legendre.basis(order)
        normalization = np.sqrt(2*order+1)
        temporal.append((normalization * poly(z),
                         normalization * poly.deriv()(z) * radius/z_half))

    modes = []
    deviations = []

    def add(axial, transverse, deviation):
        local = np.column_stack((transverse + slope * axial[:, None], axial))
        modes.append((local @ data.axes.T) * speed[:, None])
        deviations.append(deviation)

    zero = np.zeros(len(s))
    for m in range(5):
        for l in range((5-m)//2+1):
            degree = m+2*l
            for sine in range(1 + (m > 0)):
                harmonic = _harmonic(x, y, m, sine)
                if degree:
                    polynomial = _radial(l, m, 1)
                    profile = wall_factor * harmonic[0] * polynomial(s)
                    profile -= section_sum(profile) * base
                    lifting = wall_factor[:, None]**2 * _gradient(
                        x, y, s, harmonic, _potential(polynomial, m))
                    norm = max(np.sqrt(np.mean(profile**2)), 1e-8)
                    axial_scale = [0, .28, .23, .07, .045, .024][degree]
                    for q, (value, derivative) in enumerate(temporal[:6 if degree <= 2 else 4]):
                        add(profile * value/norm, -lifting * (derivative/norm)[:, None],
                            axial_scale * [1, .66, .48, .29, .15, .075][q])

                if degree <= 4:
                    stream = _gradient(x, y, s, harmonic,
                                       Polynomial([1, -2, 1]) * _radial(l, m, 2))
                    stream = stream[:, [1, 0]] * [1, -1]
                    norm = max(np.sqrt(np.mean(np.sum(stream**2, axis=1))), 1e-8)
                    stream /= norm
                    circulation_scale = [.20, .105, .056, .025, .014][degree]
                    for q, (value, _) in enumerate(temporal[:6 if degree <= 1 else 4]):
                        add(zero, stream * value[:, None],
                            circulation_scale * [1, .80, .57, .38, .18, .09][q])
    design = np.stack(modes, axis=-1).reshape(3*len(s), -1).copy(order="C")
    return base_local @ data.axes.T, design, np.asarray(deviations)


def _fit_signal(data, interior, corrected, base, design, deviations):
    """Fit the complex samples and the per-slab acquisition parameters."""
    gain = data.gain[interior, None, None]
    sigma = data.sigma[interior, None, None]
    slab = data.slab[interior]
    slots = 2*(int(slab.max())+1)
    group = 2*slab[:, None] + np.arange(2)
    phase_scale = np.pi / np.array([data.venc, data.high])[None, :, None]
    phase = corrected[interior] * phase_scale
    observed = np.isfinite(phase)
    modulus = np.where(observed, data.magnitude[interior], 0)
    samples = modulus * np.exp(1j * np.where(observed, phase, 0))
    shape = base.shape
    modes = len(deviations)
    precision = 1 / deviations**2
    coef = np.zeros(modes)
    calibration = np.zeros((2, slots))
    nrows = len(design)
    group_rows = np.broadcast_to(group[:, :, None], phase.shape)
    flat_rows = np.arange(nrows).reshape(-1, 1, 3)
    nuisance_rows = np.zeros((nrows, 2*slots))

    def evaluate(coefficients, parameters, temperature, channels, linearize):
        velocity = base + (design @ coefficients).reshape(shape)
        beat = (1 + parameters[0, group])[:, :, None]
        fraction_raw = gain + parameters[1, group, None]
        fraction = np.clip(fraction_raw, .18, .98)
        angle = phase_scale * beat * velocity[:, None, :]
        moving = np.exp(1j * angle)
        prediction = 1 + fraction * (moving-1)
        magnitude = np.maximum(np.abs(prediction), 1e-8)
        noise2 = (temperature*sigma)**2 + (0.004*phase_scale)**2
        weight = observed * channels / noise2
        concentration = magnitude * modulus / noise2
        unit = prediction / magnitude
        inner = (samples * unit.conj()).real
        log_angular = (inner - modulus)*magnitude / noise2 - np.log(i0e(concentration))
        log_in = np.log(.87) + log_angular
        log_all = np.logaddexp(log_in, np.log(.13))
        radial_error = modulus - magnitude
        value = np.sum(weight * (.5*radial_error**2 - noise2 * log_all))
        value += .5*np.sum(precision * coefficients**2)
        value += .5*np.sum((parameters / .16)**2)
        if not linearize:
            return value
        inlier = np.exp(log_in - log_all)
        complex_error = samples - prediction
        # The radial likelihood has almost no information when its SNR is small.
        radial_weight = (1-inlier) * concentration / (1+concentration)
        d_angle = 1j * fraction * moving * phase_scale
        dv = d_angle * beat
        dt = d_angle * velocity[:, None, :]
        df = (moving-1) * ((fraction_raw >= .18) & (fraction_raw <= .98))
        radial_v, radial_t, radial_f = [(d*unit.conj()).real for d in (dv, dt, df)]

        def product(a, b, ra, rb):
            return weight * (inlier * (a.conj()*b).real + radial_weight*ra*rb)

        def gradient(a, radial):
            return weight * (inlier * (a.conj()*complex_error).real +
                             (1-inlier)*radial*radial_error)

        vv = product(dv, dv, radial_v, radial_v).sum(axis=1).ravel()
        gv = gradient(dv, radial_v).sum(axis=1).ravel()
        cross_t = product(dv, dt, radial_v, radial_t)
        cross_f = product(dv, df, radial_v, radial_f)
        nuisance_rows[flat_rows, group_rows] = cross_t
        nuisance_rows[flat_rows, slots+group_rows] = cross_f

        def by_group(values):
            return np.bincount(group_rows.ravel(), weights=values.ravel(), minlength=slots)

        tt = by_group(product(dt, dt, radial_t, radial_t))
        ff = by_group(product(df, df, radial_f, radial_f))
        tf = by_group(product(dt, df, radial_t, radial_f))
        gt = by_group(gradient(dt, radial_t))
        gf = by_group(gradient(df, radial_f))
        return value, vv, gv, tt, ff, tf, gt, gf

    # Start with the wider encoding to locate the principal velocity basin.
    stages = [(1.9, np.array([0., 1.]), 4),
              (1.65, np.array([.65, 1.]), 4),
              (1.25, np.ones(2), 4), (1., np.ones(2), 8)]
    matrix = np.empty((modes+2*slots, modes+2*slots))
    diagonal = np.diag_indices_from(matrix)
    slots_index = np.arange(slots)
    for temperature, channels, iterations in stages:
        channels = channels[None, :, None]
        for _ in range(iterations):
            value, vv, gv, tt, ff, tf, gt, gf = evaluate(
                coef, calibration, temperature, channels, True)
            matrix[:modes, :modes] = design.T @ (vv[:, None] * design)
            cross = design.T @ nuisance_rows
            matrix[:modes, modes:] = cross
            matrix[modes:, :modes] = cross.T
            matrix[modes:, modes:] = 0
            matrix[modes+slots_index, modes+slots+slots_index] = tf
            matrix[modes+slots+slots_index, modes+slots_index] = tf
            matrix[diagonal] += np.r_[precision, tt + .16**-2, ff + .16**-2]
            rhs = np.r_[design.T @ gv - precision*coef,
                        np.r_[gt, gf] - calibration.ravel()/.16**2]
            step = solve(matrix, rhs, assume_a="pos", check_finite=False)
            delta = step[modes:].reshape(2, slots)
            fraction_step = 1.
            for _ in range(8):
                proposal = coef + fraction_step * step[:modes]
                acquired = np.clip(calibration + fraction_step * delta,
                                   [[-.25], [-.18]], [[.25], [.18]])
                candidate = evaluate(proposal, acquired, temperature, channels, False)
                if candidate <= value:
                    coef, calibration = proposal, acquired
                    break
                fraction_step *= .5
            else:
                break
            if value - candidate < .005:
                break
    return base + (design @ coef).reshape(shape)


def _enforce_speed_and_flux(data, interior, velocity):
    """Apply the speed bound while preserving each section's axial flux."""
    local = velocity @ data.axes
    limit = 2.5 - 1e-11
    if np.max(np.linalg.norm(local, axis=1)) <= limit:
        return velocity
    section = data.section[interior]
    weights = data.area[interior]
    local[:, 2] = np.clip(local[:, 2], -limit, limit)
    axial = local[:, 2]
    flux = np.bincount(section, weights=weights*axial, minlength=len(data.z))
    residual = data.flux - flux
    towards = np.where(residual[section] >= 0, limit, -limit)
    capacity = np.bincount(section, weights=weights*(towards-axial), minlength=len(data.z))
    correction = np.divide(residual, capacity, out=np.zeros_like(residual), where=capacity != 0)
    axial += (towards-axial) * np.clip(correction[section], 0, 1)
    available = np.sqrt(np.maximum(limit**2 - axial**2, 0))
    transverse = np.linalg.norm(local[:, :2], axis=1)
    local[:, :2] *= np.minimum(1, available / np.maximum(transverse, 1e-15))[:, None]
    return local @ data.axes.T


def reconstruct(data, corrected):
    """Recover the scanner-frame velocity field at all nodes."""
    interior = ~data.wall
    base, design, deviations = _flow_space(data, interior)
    estimate = _fit_signal(data, interior, corrected, base, design, deviations)
    velocity = np.zeros_like(data.pos)
    velocity[interior] = _enforce_speed_and_flux(data, interior, estimate)
    return velocity
PY
# Step 11
sed -i 's/from scipy.special import i0e, jacobi/from scipy.special import i0e, i1e, jacobi/;s/max(np.sqrt(np.mean(profile\*\*2)), 1e-8)/max(np.sqrt(np.mean(profile**2)), .02)/;s/max(np.sqrt(np.mean(np.sum(stream\*\*2, axis=1))), 1e-8)/max(np.sqrt(np.mean(np.sum(stream**2, axis=1))), .02)/;s/log_angular = (inner - modulus)\*magnitude \/ noise2 - np.log(i0e(concentration))/bessel = i0e(concentration)\n        log_radial = np.log(bessel)\n        log_angular = (inner - modulus)*magnitude \/ noise2 - log_radial/;s/(- noise2 \* log_all)/(- noise2 * (log_all + log_radial))/;s/ - noise2 \* log_all/ - noise2 * (log_all + log_radial)/;s/inlier = np.exp(log_in - log_all)/inlier = np.exp(log_in - log_all)\n        radial_error = modulus * (i1e(concentration) \/ bessel) - magnitude/' transforms/fem.py
# Step 13
sed -i 's/\[0, .28, .23, .07, .045, .024\]/[0, .28, .23, .045, .023, .010]/;s/\[1, .66, .48, .29, .15, .075\]/[1, .66, .42, .17, .065, .029]/;s/\[.20, .105, .056, .025, .014\]/[.20, .080, .032, .013, .006]/;s/\[1, .80, .57, .38, .18, .09\]/[1, .73, .42, .18, .075, .032]/' transforms/fem.py
# Step 14
sed -i 's/\[0, .28, .23, .045, .023, .010\]/[0, .28, .20, .025, .013, .005]/;s/\[1, .66, .42, .17, .065, .029\]/[1, .60, .29, .08, .035, .017]/;s/\[.20, .080, .032, .013, .006\]/[.20, .070, .017, .007, .003]/;s/\[1, .73, .42, .18, .075, .032\]/[1, .65, .32, .10, .042, .022]/' transforms/fem.py
# Step 15
python3 - <<'PY'
from pathlib import Path
p=Path('transforms/fem.py')
s=p.read_text()
a=s.index('        log_in =')
b=s.index('        radial_error = modulus *',a)
s=s[:a]+'''        # A corrupted vector can contain both usable and corrupted components.
        log_corrupted = np.logaddexp(np.log(.22) + log_angular, np.log(.78))
        log_good_vector = np.log(.85) + log_angular.sum(axis=2, keepdims=True)
        log_bad_vector = np.log(.15) + log_corrupted.sum(axis=2, keepdims=True)
        log_vector = np.logaddexp(log_good_vector, log_bad_vector)
        radial_error = modulus - magnitude
        value = np.sum(weight * (.5*radial_error**2 - noise2 * log_radial))
        value -= np.sum(observed[:, :, :1] * channels * log_vector)
        value += .5*np.sum(precision * coefficients**2)
        value += .5*np.sum((parameters / .16)**2)
        if not linearize:
            return value
        bad_vector = np.exp(log_bad_vector - log_vector)
        inlier = 1 - bad_vector * np.exp(np.log(.78) - log_corrupted)
'''+s[b:]
p.write_text(s)
PY
# Step 16
python3 - <<'PY'
from pathlib import Path
p=Path('transforms/fem.py')
s=p.read_text().replace('from scipy.linalg import solve','from scipy.linalg import solve\nfrom scipy.linalg.blas import dsyrk')
s=s.replace('    precision = 1 / deviations**2','    prior_scale = deviations**2\n    degrees_of_freedom = 3.')
s=s.replace('value += .5*np.sum(precision * coefficients**2)','value += .5*(degrees_of_freedom+1)*np.log1p(\n            coefficients**2 / (degrees_of_freedom * prior_scale)).sum()')
s=s.replace('            matrix[:modes, :modes] = design.T @ (vv[:, None] * design)','            weighted = design * np.sqrt(vv[:, None])\n            matrix[:modes, :modes] = dsyrk(1., weighted.T, lower=0)\n            precision = (degrees_of_freedom+1) / (degrees_of_freedom*prior_scale + coef**2)')
p.write_text(s)
PY
# Step 18
python3 - <<'PY'
from pathlib import Path
p=Path('transforms/fem.py')
s=p.read_text()
s=s.replace('        for l in range((5-m)//2+1):','        radial_orders = 5 if m == 0 else (5-m)//2+1\n        for l in range(radial_orders):')
s=s.replace('axial_scale = [0, .28, .20, .025, .013, .005][degree]', 'axial_scale = [0, .28, .20, .025, .017, .008, .010, .004, .005][degree]')
s=s.replace('temporal[:6 if degree <= 2 else 4]', 'temporal[:6 if degree <= 2 else 4 if degree <= 5 else 2]')
s=s.replace('        log_corrupted = np.logaddexp(np.log(.22) + log_angular, np.log(.78))','        log_corrupted = np.logaddexp(np.log(.22) + log_angular, np.log(.78))')
s=s.replace('    slots_index = np.arange(slots)','    slots_index = np.arange(slots)\n    bounds = np.broadcast_to([[.25], [.18]], (2, slots))')
s=s.replace('            delta = step[modes:].reshape(2, slots)','''            delta = step[modes:].reshape(2, slots)
            active = (np.abs(calibration) >= bounds) & (delta * calibration > 0)
            if active.any():
                free = np.r_[np.ones(modes, dtype=bool), ~active.ravel()]
                step[~free] = 0
                step[free] = solve(matrix[np.ix_(free, free)], rhs[free],
                                   assume_a="pos", check_finite=False)
                delta = step[modes:].reshape(2, slots)''')
s=s.replace('np.clip(calibration + fraction_step * delta,\n                                   [[-.25], [-.18]], [[.25], [.18]])','np.clip(calibration + fraction_step * delta, -bounds, bounds)')
p.write_text(s)
PY
# Step 20
python3 - <<'PY'
from pathlib import Path
p=Path('transforms/fem.py')
s=p.read_text()
marker='''                if degree <= 4:
'''
s=s.replace(marker,'''                if 0 < degree <= 2:
                    norm = max(np.sqrt(np.mean(np.sum(lifting**2, axis=1))), .02)
                    for q, (value, _) in enumerate(temporal[:3]):
                        add(zero, lifting * (value/norm)[:, None], [.010, .007, .004][q])

'''+marker)
p.write_text(s)
PY
# Step 22
python3 - <<'PY'
from pathlib import Path
p=Path('transforms/fem.py')
s=p.read_text().replace('from scipy.linalg import solve','from scipy.linalg import cho_factor, cho_solve')
s=s.replace('            step = solve(matrix, rhs, assume_a="pos", check_finite=False)','            factor = cho_factor(matrix, check_finite=False)\n            step = cho_solve(factor, rhs, check_finite=False)')
s=s.replace('                step[free] = solve(matrix[np.ix_(free, free)], rhs[free],\n                                   assume_a="pos", check_finite=False)','                restricted = cho_factor(matrix[np.ix_(free, free)], check_finite=False)\n                step[free] = cho_solve(restricted, rhs[free], check_finite=False)')
s=s.replace('    """Invert div((1-r²) grad ψ) after extracting one wall factor."""','    """Solve div((1-r²)² grad ψ) = (1-r²) times the axial polynomial."""')
s=s.replace('    base = wall_factor / np.maximum(section_sum(wall_factor), 1e-12)','    # Normalize against the supplied quadrature, including at the end planes.\n    base = wall_factor / np.maximum(section_sum(wall_factor), 1e-12)')
s=s.replace('                    lifting = wall_factor[:, None]**2 * _gradient(', '                    # Axial changes drive transverse redistribution in disk coordinates.\n                    lifting = wall_factor[:, None]**2 * _gradient(')
s=s.replace('                if 0 < degree <= 2:\n                    norm', '                if 0 < degree <= 2:\n                    # Allow small departures from exact continuum incompressibility.\n                    norm')
p.write_text(s)
PY
# Step 23
sed -i 's/degrees_of_freedom = 3\./degrees_of_freedom = 1.5/;s/\[1, .60, .29, .08, .035, .017\]/[1, .60, .27, .063, .026, .012]/;s/\[1, .65, .32, .10, .042, .022\]/[1, .65, .30, .075, .032, .015]/' transforms/fem.py
