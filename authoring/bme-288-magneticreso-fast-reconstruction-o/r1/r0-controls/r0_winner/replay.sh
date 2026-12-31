python3 - <<'PY'
from pathlib import Path
p=Path('datasets.py')
s=p.read_text().replace('import numpy as np','''import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import cdist''')
s=s.replace('        raise NotImplementedError','''        nav = self.scan['nav']
        times = self.scan['times']
        angular_time = 2 * np.pi * (times - times.mean())
        xy = self.grd.reshape(*self.scan['xy'].shape)
        observed = xy[::2, ::2].reshape(-1, 2)

        # The polynomial component extrapolates background drift across gaps.
        # Two local components allow susceptibility changes on different scales.
        def covariance(a, b):
            def polynomial(points):
                x, y = points.T * 2
                return np.array([38 + 0*x, 28*x, 28*y, 13*x*x,
                                 13*x*y, 13*y*y]).T

            distance = cdist(a, b, 'sqeuclidean')
            return (polynomial(a) @ polynomial(b).T
                    + 9**2 * np.exp(-distance / (2 * .19**2))
                    + 2.5**2 * np.exp(-distance / (2 * .085**2)))

        kernel = covariance(observed, observed)
        kernel.flat[::len(kernel)+1] += 1e-5
        precision = cho_solve(cho_factor(kernel), np.eye(len(kernel)))
        interpolate = covariance(self.grd, observed) @ precision

        trial_field = np.arange(-65., 65.5, .5)
        demodulate = np.exp(-1j * angular_time[:, None] * trial_field)
        estimates = np.zeros((len(nav), len(self.grd)))
        for shot, echoes in enumerate(nav):
            flat = echoes.reshape(len(times), -1).T
            good = np.any(flat != 0, axis=1)
            if not good.any():
                continue
            observations = flat[good]
            magnitude = np.abs(observations)
            amplitude = np.median(magnitude, axis=1)
            strong = amplitude >= np.quantile(amplitude, .4)
            e1, e2 = np.triu_indices(len(times), 1)
            difference = magnitude[strong][:, e1] - magnitude[strong][:, e2]
            noise = np.median(np.abs(difference)) / .67449
            angle_sd = np.clip(noise / np.maximum(np.sqrt(2) * amplitude, 1e-15),
                               .012, 1.6)

            phasors = np.exp(1j * np.angle(observations))
            rotated = phasors[:, :, None] * demodulate
            total = rotated.sum(axis=1)
            subset_coherence = np.max(np.abs(total[:, None] - rotated), axis=1)
            score = .82 * subset_coherence / (len(times) - 1) + .18 * np.abs(total) / len(times)
            support = 1 / (1 + (angle_sd / .33)**2)
            spatial_score = np.zeros((*echoes.shape[1:], len(trial_field)))
            spatial_score.reshape(len(good), -1)[good] = (
                (score - score.mean(axis=1, keepdims=True)) * support[:, None])
            pooled = gaussian_filter(spatial_score, (1.05, 1.05, 0), mode='nearest')
            local_score = pooled.reshape(len(good), -1)[good]
            scale = np.maximum(np.ptp(local_score, axis=1), .015)
            combined = ((local_score - local_score.max(axis=1, keepdims=True))
                        / scale[:, None] + .65 * (score - score.max(axis=1, keepdims=True)))
            initial = trial_field[np.argmax(combined - 1e-7 * trial_field**2, axis=1)]
            start_weight = .10 * support
            normal = precision.copy()
            normal[np.diag_indices_from(normal)] += np.where(good, 1., 0.)
            # Use the observed-pixel indices throughout, including at dropouts.
            indices = np.flatnonzero(good)
            normal[indices, indices] = precision[indices, indices] + start_weight
            rhs = np.zeros(len(good))
            rhs[good] = start_weight * initial
            field = cho_solve(cho_factor(normal), rhs)

            corrected = phasors * np.exp(-1j * field[good, None] * angular_time)
            subsets = corrected.sum(axis=1, keepdims=True) - corrected
            phase = np.angle(subsets[np.arange(len(subsets)), np.argmax(np.abs(subsets), axis=1)])

            for step in range(22):
                sd = np.maximum(angle_sd, .27 * .76**step)
                residual = np.angle(corrected * np.exp(-1j * phase[:, None]))
                # Inlier phase likelihood mixed with a uniform phase-error model.
                variance = sd[:, None]**2
                inlier = np.exp(-(1 - np.cos(residual)) / variance)
                probability = inlier / (inlier + .075 * sd[:, None])
                weight = probability / variance
                weight_sum = np.maximum(weight.sum(axis=1), 1e-25)
                center = (weight @ angular_time) / weight_sum
                centered_time = angular_time - center[:, None]
                information = np.sum(weight * centered_time**2, axis=1)
                gradient = np.sum(weight * centered_time * residual, axis=1)
                normal[indices, indices] = precision[indices, indices] + information
                rhs[good] = information * field[good] + gradient
                updated = cho_solve(cho_factor(normal), rhs)
                change = np.clip(updated - field, -7., 7.)
                phase += np.clip(np.sum(weight * residual, axis=1) / weight_sum
                                 - center * change[good], -.65, .65)
                field += change
                corrected = phasors * np.exp(-1j * field[good, None] * angular_time)

            estimates[shot] = interpolate @ field

        return estimates.reshape(len(nav), *xy.shape[:2]).clip(-65, 65)''')
s=s.replace("            normal[np.diag_indices_from(normal)] += np.where(good, 1., 0.)\n","")
p.write_text(s)
PY
cat > grogify.py <<'PY'
"""One-time calibration entry point."""
import numpy as np
from scipy.ndimage import gaussian_filter
from threadpoolctl import threadpool_limits

from datasets import Calibration


def _scout_prior(scout):
    """Build a mean anatomy and spatial scales for uncertainty around it."""
    smooth = gaussian_filter(scout, .55)
    anatomy = smooth + .55 * (smooth - gaussian_filter(smooth, .9))
    envelope = gaussian_filter(np.abs(smooth), 1.0)
    typical = np.quantile(envelope, .85)
    envelope = np.hypot(envelope, .10 * typical)
    return anatomy.ravel(), envelope.ravel()


def _regularized_kernels(systems, sigma, n_coils):
    """Allocate a common noise budget across the independent local fits."""
    limit = 1.13**2
    eigenvalues = np.concatenate([item[0] for item in systems]).clip(0)
    cross = np.concatenate([item[2] for item in systems])
    energy = np.sum(np.abs(cross)**2, axis=1)
    inverse_weight = np.concatenate([
        np.full(len(item[0]), item[3]) for item in systems
    ])
    count = len(systems) * n_coils

    def gain_squared(ridge):
        return np.sum(energy / (eigenvalues + ridge * inverse_weight)**2) / count

    lower = max(sigma**2, 1e-16)
    upper = lower
    if gain_squared(lower) > limit:
        while gain_squared(upper) > limit:
            upper *= 4
        for _ in range(34):
            middle = (lower + upper) / 2
            if gain_squared(middle) > limit:
                lower = middle
            else:
                upper = middle

    for value, vectors, rhs, weight in systems:
        coefficients = vectors @ (rhs / (value.clip(0)[:, None] + upper * weight))
        rms = np.linalg.norm(coefficients) / np.sqrt(n_coils)
        peak = np.max(np.abs(coefficients))
        yield coefficients * min(1., 4. / max(rms, 1e-15), 5. / max(peak, 1e-15))


def calibrate(scan):
    with threadpool_limits(limits=2, user_api='blas'):
        return _calibrate(scan)


def _calibrate(scan):
    data = Calibration(scan)
    field = data.estimate()
    n, n_shots, n_taps, _ = data.src_vecs.shape
    n_coils = data.img_cal.shape[0]
    anatomy, envelope = _scout_prior(scan['scout'])

    # A few low-frequency modes describe contrast and phase uncertainty in
    # the scout. The spatially independent term retains support for fine detail.
    modes = np.array([(x, y) for y in range(-2, 3) for x in range(-2, 3)
                      if x or y])
    mode_scale = np.exp(-.22 * np.sum(modes**2, axis=1))
    mode_scale *= .22 / np.linalg.norm(mode_scale)
    scout_features = np.column_stack([
        anatomy,
        anatomy[:, None] * np.exp(2j * np.pi * (data.grd @ modes.T)) * mode_scale,
    ])

    spectral_frequency = np.fft.fftfreq(n)
    rad_sq = spectral_frequency[:, None]**2 + spectral_frequency[None, :]**2
    smooth_spectrum = np.exp(-2 * np.pi**2 * .95**2 * rad_sq)
    smooth_spectrum *= .16 / np.sqrt(np.mean(smooth_spectrum**2))
    smooth_spectrum = smooth_spectrum.reshape(n, n, 1)

    systems = []
    tap_indices = np.clip(np.arange(n)[:, None] + np.arange(n_taps) - n_taps//2,
                          0, n - 1)
    unique_taps = [np.unique(row, return_index=True)[1] for row in tap_indices]
    voxel_indices = np.arange(n*n)
    sigma = float(scan['sigma'])
    for i in range(n):
        taps = unique_taps[i]
        for shot in range(n_shots):
            source, target = data.pairs(shot, i, voxel_indices, field)
            source = source[:, taps, :].reshape(n*n, -1)
            responses = np.column_stack([source, target])
            g = scan['targets'][i, shot]
            carrier = np.exp(-2j * np.pi * (data.grd @ g))
            modulated = responses * carrier[:, None]
            scout = scout_features.T @ modulated
            colored = np.fft.fft2(
                (modulated * envelope[:, None]).reshape(n, n, -1),
                axes=(0, 1), norm='ortho') * smooth_spectrum
            independent = responses * (.14 * envelope[:, None])
            features = np.concatenate([scout, colored.reshape(n*n, -1), independent]) / n

            # Fit complex responses directly: the resulting coefficients
            # multiply the measured data without a conjugation.
            inputs = features[:, :-n_coils]
            outputs = features[:, -n_coils:]
            covariance = inputs.conj().T @ inputs
            cross = inputs.conj().T @ outputs
            value, vectors = np.linalg.eigh(covariance)
            # Give outer k-space modest extra weight when allocating noise.
            wrapped = (g + n//2) % n - n//2
            weight = 1 / (1 + 1.5 * np.sum((wrapped / (n/2))**2))
            systems.append((value, vectors, vectors.conj().T @ cross, weight))

    bank = np.zeros((n, n_shots, n_coils, n_taps, n_coils), dtype=np.complex128)
    for index, coefficients in enumerate(_regularized_kernels(systems, sigma, n_coils)):
        i, shot = divmod(index, n_shots)
        taps = unique_taps[i]
        bank[i, shot][:, taps, :] = coefficients.T.reshape(n_coils, len(taps), n_coils)
    return field, bank
PY
python3 - <<'PY'
from pathlib import Path
p=Path('datasets.py')
s=p.read_text()
s=s.replace('''        kernel.flat[::len(kernel)+1] += 1e-5
        precision = cho_solve(cho_factor(kernel), np.eye(len(kernel)))
        interpolate = covariance(self.grd, observed) @ precision''','''        interpolate = covariance(self.grd, observed)''')
a=s.index('            start_weight =')
b=s.index('                residual =',a)
s=s[:a]+'''            observed_kernel = kernel[np.ix_(good, good)]
            identity = np.eye(len(initial))
            cross = interpolate[:, good]

            def solve(information, rhs):
                root = np.sqrt(information)
                normal = identity + observed_kernel * root[:, None] * root
                return root * cho_solve(cho_factor(normal), rhs / root)

            start_weight = .10 * support
            coefficients = solve(start_weight, start_weight * initial)
            field = observed_kernel @ coefficients
            for _ in range(3):
                robust = start_weight / (1 + ((initial - field) / 5)**2)
                coefficients = solve(robust, robust * initial)
                field = observed_kernel @ coefficients

            corrected = phasors * np.exp(-1j * field[:, None] * angular_time)
            phase = np.angle(corrected.sum(axis=1))

            full_field = cross @ coefficients
            for step in range(24):
                sd = np.maximum(angle_sd, .32 * .79**step)
                candidates = np.column_stack([phase, np.angle(corrected)])
                agreement = (corrected[:, :, None] *
                             np.exp(-1j * candidates[:, None, :])).real
                log_likelihood = np.logaddexp(
                    (agreement - 1) / sd[:, None, None]**2,
                    np.log(.075 * sd[:, None, None]))
                phase = candidates[np.arange(len(phase)), log_likelihood.sum(axis=1).argmax(axis=1)]
'''+s[b:]
a=s.index('                normal[indices')
s=s[:a]+'''                information = np.maximum(information, 1e-24)
                coefficients = solve(information, information * field + gradient)
                updated = observed_kernel @ coefficients
                change = updated - field
                fraction = min(1., 7. / max(np.max(np.abs(change)), 1e-15))
                phase += np.clip(np.sum(weight * residual, axis=1) / weight_sum
                                 - center * fraction * change, -.65, .65)
                field += fraction * change
                full_field += fraction * (cross @ coefficients - full_field)
                corrected = phasors * np.exp(-1j * field[:, None] * angular_time)

            estimates[shot] = full_field

        return estimates.reshape(len(nav), *xy.shape[:2]).clip(-65, 65)
'''
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('datasets.py')
s=p.read_text().replace('from scipy.linalg import cho_factor, cho_solve','from scipy.linalg import cho_factor, cho_solve, solve_triangular')
a=s.index('        def covariance(')
b=s.index('        trial_field',a)
s=s[:a]+'''        def polynomial(points):
            x, y = points.T * 2
            return np.array([np.full_like(x, 38), 28*x, 28*y, 13*x*x,
                             13*x*y, 13*y*y]).T

        def components(a, b):
            distance = cdist(a, b, 'sqeuclidean')
            return (polynomial(a) @ polynomial(b).T,
                    np.exp(-distance / (2 * .19**2)),
                    np.exp(-distance / (2 * .085**2)))

        amplitudes = [(9, 2.5), (2, .65), (4, 1), (9, .8), (4, 3.5), (12, 5)]
        background, broad, local = components(observed, observed)
        kernels = [background + a*a*broad + b*b*local for a, b in amplitudes]
        background, broad, local = components(self.grd, observed)
        interpolators = [background + a*a*broad + b*b*local for a, b in amplitudes]

'''+s[b:]
s=s.replace('''            observed_kernel = kernel[np.ix_(good, good)]
            identity = np.eye(len(initial))
            cross = interpolate[:, good]''','''            observed_kernel = kernels[0][np.ix_(good, good)]
            identity = np.eye(len(initial))
            cross = interpolators[0][:, good]''')
s=s.replace('cho_factor(normal), rhs / root','cho_factor(normal, lower=True), rhs / root').replace('for step in range(24):','for step in range(29):')
s=s.replace('''                coefficients = solve(information, information * field + gradient)
''','''                rhs = information * field + gradient
                if step == 19:
                    # Use the robust linearized observations to select spatial
                    # variance from the evidence in this shot.
                    root = np.sqrt(information)
                    best = np.inf
                    for candidate, kernel in enumerate(kernels):
                        subkernel = kernel[np.ix_(good, good)]
                        factor, _ = cho_factor(
                            identity + subkernel * root[:, None] * root, lower=True)
                        whitened = solve_triangular(factor, rhs / root, lower=True)
                        criterion = (whitened @ whitened
                                     + 2 * np.log(factor.diagonal()).sum())
                        if criterion < best:
                            best = criterion
                            observed_kernel = subkernel
                            cross = interpolators[candidate][:, good]
                coefficients = solve(information, rhs)
''')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('grogify.py')
s=p.read_text()
s=s.replace('''    anatomy = smooth + .55 * (smooth - gaussian_filter(smooth, .9))''','''    fine = smooth - gaussian_filter(smooth, .9)
    anatomy = smooth + .65 * fine''').replace('''    return anatomy.ravel(), envelope.ravel()''','''    dy, dx = np.gradient(smooth)
    edge_power = gaussian_filter(np.abs(dx)**2 + np.abs(dy)**2, .85)
    detail_scale = np.sqrt((.14 * envelope)**2 + .32 * edge_power)
    return anatomy.ravel(), fine.ravel(), envelope.ravel(), detail_scale.ravel()''')
s=s.replace('limit = 1.13**2','limit = (1.13 - 1e-8)**2')
s=s.replace('''        yield coefficients * min(1., 4. / max(rms, 1e-15), 5. / max(peak, 1e-15))''','''        yield coefficients * min(1., (4. - 1e-8) / max(rms, 1e-15),
                                 (5. - 1e-8) / max(peak, 1e-15))''')
s=s.replace('''    anatomy, envelope = _scout_prior(scan['scout'])''','''    anatomy, fine, envelope, detail_scale = _scout_prior(scan['scout'])''')
s=s.replace('''        anatomy,
        anatomy[:, None]''','''        anatomy,
        .65 * fine,
        anatomy[:, None]''')
s=s.replace('''independent = responses * (.14 * envelope[:, None])''','''independent = responses * detail_scale[:, None]''')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('datasets.py')
s=p.read_text().replace('from scipy.linalg import cho_factor, cho_solve, solve_triangular','from scipy.linalg import solve_triangular')
s=s.replace('''                return root * cho_solve(cho_factor(normal, lower=True), rhs / root)''','''                lower = np.linalg.cholesky(normal)
                forward = solve_triangular(lower, rhs / root, lower=True)
                return root * solve_triangular(lower, forward, lower=True, trans='T')''')
s=s.replace('''                        factor, _ = cho_factor(
                            identity + subkernel * root[:, None] * root, lower=True)''','''                        factor = np.linalg.cholesky(
                            identity + subkernel * root[:, None] * root)''')
p.write_text(s)
p=Path('grogify.py')
s=p.read_text().replace("limits=2, user_api='blas'","limits=1, user_api='blas'")
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('grogify.py')
s=p.read_text()
a=s.index('    eigenvalues =')
b=s.index('\n\ndef calibrate',a)
s=s[:a]+'''    sizes = np.array([len(item[0]) for item in systems])
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    eigenvalues = np.concatenate([item[0] for item in systems]).clip(0)
    weights = np.repeat([item[3] for item in systems], sizes)
    energy = np.concatenate([np.sum(np.abs(item[2])**2, axis=1) for item in systems])
    local_limit = (4. - 1e-8)**2 * n_coils

    def gain_squared(ridge):
        modal_gain = energy / (eigenvalues + ridge * weights)**2
        norms = np.add.reduceat(modal_gain, starts)
        return np.minimum(norms, local_limit).mean() / n_coils

    floor = max(sigma**2, 1e-16)
    ridge = _ridge_for_limit(gain_squared, floor, limit)
    for value, vectors, rhs, weight in systems:
        value = value.clip(0)
        modal_energy = np.sum(np.abs(rhs)**2, axis=1)

        def norm_squared(penalty):
            return np.sum(modal_energy / (value + penalty)**2)

        penalty = _ridge_for_limit(norm_squared, ridge * weight, local_limit)
        coefficients = vectors @ (rhs / (value[:, None] + penalty))
        peak = np.max(np.abs(coefficients))
        yield coefficients * min(1., (5. - 1e-8) / max(peak, 1e-15))


def _ridge_for_limit(energy, lower, limit):
    if energy(lower) <= limit:
        return lower

    upper = 4 * lower
    while energy(upper) > limit:
        upper *= 4
    for _ in range(34):
        middle = (lower + upper) / 2
        if energy(middle) > limit:
            lower = middle
        else:
            upper = middle
    return upper
'''+s[b:]
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('datasets.py')
s=p.read_text()
a=s.index('        grd_batch')
b=s.index('\n    def estimate',a)
s=s[:a]+'''        positions = self.grd[voxel_inds]
        offsets = self.src_vecs[readout, shot]
        target = self.img_cal[:, voxel_inds].T
        field_phase = np.exp(2j * np.pi * self.scan['te'] * field[shot].ravel()[voxel_inds])
        moving = self.scan['moving'][shot].reshape(len(self.img_cal), -1)
        trajectory_phase = np.exp(-2j * np.pi * (positions @ offsets.T))
        source = trajectory_phase[:, :, None] * (moving[:, voxel_inds].T * field_phase[:, None])[:, None, :]
        return source, target
'''+s[b:]
s=s.replace('''        source = trajectory_phase[:, :, None] * (moving[:, voxel_inds].T * field_phase[:, None])[:, None, :]''','''        phased_maps = moving[:, voxel_inds].T * field_phase[:, None]
        source = trajectory_phase[:, :, None] * phased_maps[:, None, :]''')
p.write_text(s)
PY
