
# rollout line 39
from pathlib import Path
p = Path("model.py")
s = p.read_text()
s = s.replace('        raise NotImplementedError("Recover regional modulation")', '''        from scipy.linalg import eigh, toeplitz

        epochs, electrodes, bins, times = power.shape
        regions = lead.shape[1]
        rows = epochs * times
        data = np.asarray(power, dtype=np.float64).transpose(0, 3, 1, 2)
        data = data.reshape(rows, electrodes, bins)
        observed = np.isfinite(data)
        data = np.where(observed, data, 0.)
        frequency = np.arange(bins, dtype=np.float64)

        # The quadratic log profile gives the continuous peak and width,
        # including when the nominal peak falls between sampled bins.
        log_profile = np.log(np.maximum(np.asarray(spectra, dtype=np.float64), 1e-38))
        polynomial = np.polynomial.polynomial.polyfit(frequency, log_profile.T, 2)
        precision = np.maximum(-2. * polynomial[2], 1e-3)
        peak = polynomial[1] / precision

        def profiles(shift):
            distance = frequency[:, None] - (peak + shift)
            shape = np.exp(-.5 * precision * distance**2)
            return shape, shape * distance * precision

        def scalp(shape):
            topography = lead[:, None, :] * shape[None, :, :] / sensor_scale[:, None, None]
            topography -= topography.mean(axis=1, keepdims=True)
            return topography.reshape(electrodes * bins, -1)

        def orthogonal(design):
            u, singular, _ = np.linalg.svd(design, full_matrices=False)
            return u[:, singular > singular[0] * 1e-5]

        def project(design, weights):
            # Eliminate one free broadband offset per electrode and time.
            sensor_weights = weights.reshape(rows, electrodes, bins)
            total = np.maximum(sensor_weights.sum(axis=2, keepdims=True), 1e-10)
            design = design.reshape(electrodes, bins, -1)
            y_center = y - (sensor_weights * y).sum(axis=2, keepdims=True) / total
            x_center = design - (
                (sensor_weights[..., None] * design).sum(axis=2, keepdims=True)
                / total[..., None]
            )
            return y_center.reshape(rows, -1), x_center.reshape(rows, electrodes * bins, -1)

        def solve(design, weights, ridge=1e-5):
            target, matrix = project(design, weights)
            weighted = matrix.transpose(0, 2, 1) * weights[:, None, :]
            gram = weighted @ matrix
            rhs = (weighted @ target[..., None])[..., 0]
            normal = gram + np.diag(np.broadcast_to(ridge, design.shape[1]))
            coeff = np.linalg.solve(normal, rhs[..., None])[..., 0]
            residual = target - (matrix @ coeff[..., None])[..., 0]
            return coeff, residual, normal

        def robust_weights(residual, cutoff):
            return available * np.minimum(1., cutoff / np.maximum(abs(residual), 1e-9))

        def noise_scale(residual):
            residual = residual.reshape(data.shape)
            spread = np.ones(electrodes)
            for electrode in range(electrodes):
                values = residual[:, electrode][observed[:, electrode]]
                if values.size:
                    spread[electrode] = np.median(abs(values)) / .67449
            floor = max(.12 * np.median(spread), 1e-6)
            return np.maximum(spread, floor)

        def factors(neural, previous=None):
            orth = orthogonal(neural)
            coef, residual, _ = solve(orth, available)
            weights = robust_weights(residual, 3.5)
            coef, residual, _ = solve(orth, weights)
            estimate = np.zeros_like(residual)
            if previous is not None and previous.shape[1]:
                old = previous - orth @ (orth.T @ previous)
                old = orthogonal(old)
                coef, _, _ = solve(np.column_stack((orth, old)), weights)
                estimate = coef[:, orth.shape[1]:] @ old.T

            rank = 0
            vectors = np.empty((orth.shape[0], 0))
            for iteration in range(5):
                filled = estimate + available * np.clip(residual, -4.5, 4.5)
                filled -= (filled @ orth) @ orth.T
                covariance = filled.T @ filled / max(rows, 1)
                eig, axes = eigh(covariance, check_finite=False)
                dimension = electrodes * (bins - 1) - orth.shape[1]
                bulk = eig[-max(dimension, 1):]
                baseline = max(np.median(bulk), .12)
                edge = baseline * (1. + np.sqrt(dimension / max(rows, 1)))**2
                if iteration == 0:
                    rank = min(12, int(np.count_nonzero(eig > max(1.30 * edge, 1.65))))
                if not rank:
                    break
                vectors = axes[:, -rank:]
                design = np.column_stack((orth, vectors))
                coef, residual, _ = solve(design, weights)
                estimate = coef[:, -rank:] @ vectors.T
                weights = robust_weights(residual, 3.)

            if not rank:
                return vectors
            # The residual eigenspace identifies the part outside the neural
            # span. Estimate its overlap with the neural span from the scores.
            coef, residual, _ = solve(np.column_stack((orth, vectors)), weights)
            score = coef[:, -rank:]
            neural_coef = coef[:, :orth.shape[1]]
            quality = weights.sum(axis=1) / (electrodes * bins)
            strength = np.sum(quality[:, None] * score**2, axis=0)
            ridge = np.diag(.018 * strength + 1.)
            mixing = np.zeros((rank, orth.shape[1]))
            for _ in range(3):
                error = neural_coef - score @ mixing
                energy = np.sqrt(np.mean(error**2, axis=1))
                row_weight = quality * np.minimum(
                    1., 2.5 * max(np.median(energy), 1e-8) / np.maximum(energy, 1e-8)
                )
                weighted_score = score.T * row_weight
                mixing = np.linalg.solve(weighted_score @ score + ridge, weighted_score @ neural_coef)
            return vectors + orth @ mixing.T

        available = observed.reshape(rows, -1).astype(np.float64)
        sensor_scale = np.ones(electrodes)
        y = data
        extended = np.column_stack([scalp(profiles(s)[0]) for s in (-1., 0., 1.)])
        _, residual, _ = solve(orthogonal(extended), available)
        sensor_scale = noise_scale(residual)
        y = data / sensor_scale[None, :, None]
        extended = np.column_stack([scalp(profiles(s)[0]) for s in (-1., 0., 1.)])
        interference = factors(extended)
        _, residual, _ = solve(np.column_stack((orthogonal(extended), interference)), available)
        # Refresh the noise scale after the strongest coherent patterns have
        # been separated. Prevent sparse high-energy epochs from setting it.
        refined_scale = noise_scale(residual)
        refined_scale = np.clip(refined_scale, .18, 1.5)
        sensor_scale *= refined_scale
        y = data / sensor_scale[None, :, None]
        interference = (
            interference.reshape(electrodes, bins, -1) / refined_scale[:, None, None]
        ).reshape(electrodes * bins, -1)

        shift = np.zeros(regions)
        weights = available.copy()
        for _ in range(6):
            shape, slope = profiles(shift)
            design = np.column_stack((scalp(shape), interference))
            coef, residual, normal = solve(design, weights)
            weights = robust_weights(residual, 2.7)
            coef, residual, normal = solve(design, weights)
            _, joint = project(np.column_stack((design, scalp(slope))), weights)
            fitted = joint[..., :design.shape[1]]
            gradient = joint[..., design.shape[1]:] * coef[:, None, :regions]
            cross = (fitted.transpose(0, 2, 1) * weights[:, None]) @ gradient
            gradient -= fitted @ np.linalg.solve(normal, cross)
            flat_gradient = gradient.reshape(-1, regions)
            weighted_gradient = flat_gradient.T * weights.ravel()
            curvature = weighted_gradient @ flat_gradient + np.eye(regions) * 2.
            step = np.linalg.solve(curvature, weighted_gradient @ residual.ravel())
            shift = np.clip(shift + np.clip(step, -.55, .55), -1., 1.)
            if np.max(abs(step)) < .007:
                break

        neural = scalp(profiles(shift)[0])
        interference = factors(neural, interference)
        design = np.column_stack((neural, interference))
        weights = available
        for _ in range(5):
            coef, residual, normal = solve(design, weights, 1e-4)
            weights = robust_weights(residual, 2.6)
        coef, residual, normal = solve(design, weights, 1e-4)

        # Retain the per-frame information after eliminating nuisance
        # amplitudes. Learn the strength of temporal smoothing from the run.
        covariance = np.linalg.inv(normal)[:, :regions, :regions]
        information = np.linalg.inv(covariance)
        coverage = available.sum(axis=1)
        lack_of_fit = np.sum(weights * residual**2, axis=1) / np.maximum(coverage, 1.)
        inflation = np.maximum(1., lack_of_fit / .9)
        information /= inflation[:, None, None]
        raw = coef[:, :regions].reshape(epochs, times, regions)
        measurement_var = (np.diagonal(covariance, axis1=1, axis2=2) * inflation[:, None])
        measurement_var = measurement_var.reshape(epochs, times, regions)
        clipped = np.clip(raw, -2.5, 2.5)
        reliability = 1. / (1. + measurement_var / .3)
        lag_cov = []
        for lag in range(times):
            left = clipped[:, :times-lag]
            right = clipped[:, lag:]
            pair_weight = reliability[:, :times-lag] * reliability[:, lag:]
            product = left * right if lag else left**2 - np.minimum(measurement_var, .8)
            lag_cov.append(
                (pair_weight * product).sum(axis=(0, 1))
                / np.maximum(pair_weight.sum(axis=(0, 1)), 1e-6)
            )
        lag_cov = np.asarray(lag_cov)
        variance = np.maximum(lag_cov[0], .035)
        pooled = np.mean(np.clip(lag_cov / variance, -.95, .95), axis=1)
        lag_cov[1:] = .72 * lag_cov[1:] + .28 * pooled[1:, None] * variance
        prior = np.zeros((times, regions, times, regions))
        for region in range(regions):
            autocov = lag_cov[:, region].copy()
            autocov[0] = variance[region]
            temporal = toeplitz(autocov)
            eig, axes = eigh(temporal, check_finite=False)
            prior[:, region, :, region] = (
                axes / np.maximum(eig, .055 * variance[region] + .003)
            ) @ axes.T
        prior = prior.reshape(times * regions, times * regions)
        joint = np.broadcast_to(prior, (epochs, *prior.shape)).copy()
        frames = joint.reshape(epochs, times, regions, times, regions)
        for time in range(times):
            frames[:, time, :, time, :] += information.reshape(epochs, times, regions, regions)[:, time]
        rhs = (information @ coef[:, :regions, None]).reshape(epochs, times * regions, 1)
        activity = np.linalg.solve(joint, rhs).reshape(epochs, times, regions)
        return np.clip(activity.transpose(0, 2, 1), -2., 2.)''')
p.write_text(s)

# rollout line 48
from pathlib import Path
p = Path("model.py")
s = p.read_text().replace(
'coef, _, _ = solve(np.column_stack((orth, old)), weights)',
'coef, residual, _ = solve(np.column_stack((orth, old)), weights)'
)
s = s.replace('        raise NotImplementedError("Estimate regional BOLD contrast")', '''        from itertools import product

        response = np.asarray(response, dtype=np.float64)
        paired = np.asarray(paired, dtype=np.float64)
        count = len(paired)
        _, regions, times = response.shape
        query = response[count:]
        if count == 0 or not len(query):
            return np.zeros((len(query), regions), dtype=np.float64)
        maps_flat = np.asarray(basis, dtype=np.float64).reshape(regions, -1).T
        tissue = np.any(maps_flat != 0., axis=1)
        spatial = np.column_stack((maps_flat[tissue], np.ones(np.count_nonzero(tissue))))
        images = paired.reshape(count, -1)[:, tissue]
        spatial_penalty = np.eye(regions + 1) * 1e-7
        weight = np.ones_like(images)
        for _ in range(4):
            weighted = spatial.T[None] * weight[:, None, :]
            gram = weighted @ spatial + spatial_penalty
            coeff = np.linalg.solve(gram, weighted @ images[..., None])[..., 0]
            error = images - coeff @ spatial.T
            scale = np.median(abs(error), axis=1) / .67449 + 1e-8
            weight = np.minimum(1., 2.5 * scale[:, None] / np.maximum(abs(error), 1e-8))
        labels = coeff[:, :regions]

        # The family supplies a prior on kernel shape while leaving gain free.
        # Times are the midpoints of the acquired two-second windows.
        lag = 25. - 2. * np.arange(times)
        templates = []
        for center, width, delay, rebound_width, rebound in product(
            (7., 8.5, 10., 11.5, 13., 14.5),
            (1.8, 2.8, 4.2, 5.8),
            (6., 9., 12.),
            (2.8, 4.5, 6.5),
            (.06, .20, .36, .50),
        ):
            positive = np.exp(-.5 * ((lag - center) / width)**2)
            negative = np.exp(-.5 * ((lag - center - delay) / rebound_width)**2)
            templates.append(positive / positive.sum() - rebound * negative / negative.sum())
        templates = np.asarray(templates)
        mean = templates.mean(axis=0)
        shape_cov = np.cov(templates, rowvar=False)
        distance = lag[:, None] - lag
        shape_cov += .0025 * np.exp(-.5 * (distance / 3.)**2) + .00015 * np.eye(times)
        prior_cov = shape_cov + .65 * np.outer(mean, mean)
        prior_precision = np.linalg.inv(prior_cov)

        prototype = response[:count] @ mean
        gain = np.empty(regions)
        for region in range(regions):
            x = prototype[:, region]
            y = labels[:, region]
            weight = np.ones(count)
            for _ in range(5):
                slope = np.dot(weight * x, y) / (np.dot(weight * x, x) + 1e-8)
                error = y - slope * x
                scale = np.median(abs(error)) / .67449 + 1e-6
                weight = np.minimum(1., 1.5 * scale / np.maximum(abs(error), 1e-8))
            gain[region] = max(slope, 0.)
        shared_gain = max(np.median(gain), .05)

        output = np.empty((len(query), regions))
        for region in range(regions):
            x = response[:count, region, :]
            y = labels[:, region]
            center_gain = .8 * gain[region] + .2 * shared_gain
            gain_scale = max(center_gain, .45 * shared_gain, .05)
            center = center_gain * mean
            precision = prior_precision / gain_scale**2
            scale = max(np.median(abs(y - x @ center)) / .67449, .008)
            weight = np.ones(count)
            for _ in range(15):
                regularization = scale**2 * precision
                weighted = x.T * weight
                normal = weighted @ x + regularization
                kernel = np.linalg.solve(normal, weighted @ y + regularization @ center)
                error = y - x @ kernel
                leverage = np.sum(x.T * np.linalg.solve(normal, x.T), axis=0) * weight
                corrected_error = error / np.sqrt(np.maximum(1. - leverage, .35))
                scale = max(np.median(abs(corrected_error)) / .67449, .008)
                weight = np.minimum(1., 1.45 * scale / np.maximum(abs(corrected_error), 1e-8))
            output[:, region] = query[:, region] @ kernel
        return np.clip(output, -4., 4.)''')
p.write_text(s)

# rollout line 97
from pathlib import Path
p=Path('model.py')
s=p.read_text()
start=s.index('            estimate = np.zeros_like(residual)')
end=s.index('            # The residual eigenspace',start)
s=s[:start]+'''            vectors = np.empty((orth.shape[0], 0))
            dimension = electrodes * (bins - 1) - orth.shape[1]
            # Add directions after accounting for the stronger ones. This
            # avoids mistaking the masks of a large factor for extra factors.
            for _ in range(10):
                innovation = available * np.clip(residual, -4.5, 4.5)
                active = np.column_stack((orth, vectors))
                innovation -= (innovation @ active) @ active.T
                covariance = innovation.T @ innovation / max(rows, 1)
                eig, axes = eigh(covariance, check_finite=False)
                bulk = eig[-max(dimension - vectors.shape[1], 1):]
                baseline = max(np.median(bulk), .12)
                edge = baseline * (1. + np.sqrt(dimension / max(rows, 1)))**2
                if eig[-1] <= max(1.38 * edge, 1.6):
                    break
                vectors = np.column_stack((vectors, axes[:, -1]))
                for _ in range(2):
                    design = np.column_stack((orth, vectors))
                    coef, residual, _ = solve(design, weights)
                    estimate = coef[:, orth.shape[1]:] @ vectors.T
                    filled = estimate + available * np.clip(residual, -4.5, 4.5)
                    filled -= (filled @ orth) @ orth.T
                    eig, axes = eigh(filled.T @ filled, check_finite=False)
                    vectors = axes[:, -vectors.shape[1]:]
                    weights = robust_weights(residual, 3.)

            rank = vectors.shape[1]
            if not rank:
                return vectors
'''+s[end:]
s=s.replace('def factors(neural, previous=None):','def factors(neural):').replace('interference = factors(neural, interference)','interference = factors(neural)')
p.write_text(s)

# rollout line 118
from pathlib import Path
p=Path('model.py')
s=p.read_text()
s=s.replace('        def factors(neural):','        def factors(neural, derivative=None):')
needle='''            rank = vectors.shape[1]
            if not rank:
                return vectors
'''
s=s.replace(needle,'''            if derivative is not None and epochs >= 24:
                # An emission close to the neural span can have too little
                # residual variance for PCA. Look for residual directions
                # whose association with the neural coordinates repeats
                # across independent epochs.
                excluded = orthogonal(np.column_stack((orth, vectors, derivative)))
                active = np.column_stack((orth, vectors))
                coef, residual, _ = solve(active, weights)
                innovation = available * np.clip(residual, -4., 4.)
                innovation -= (innovation @ excluded) @ excluded.T
                coordinates = coef[:, :orth.shape[1]]
                coordinates /= np.maximum(np.std(coordinates, axis=0), 1e-6)
                coordinates = np.clip(coordinates, -4., 4.)
                split = np.repeat(np.arange(epochs) % 2 == 0, times)
                cross_a = coordinates[split].T @ innovation[split]
                cross_b = coordinates[~split].T @ innovation[~split]
                u, _, _ = np.linalg.svd(cross_a, full_matrices=False)
                for direction in u.T[:2]:
                    left = direction @ cross_a
                    right = direction @ cross_b
                    validation = (innovation[~split] @ left) * (coordinates[~split] @ direction)
                    uncertainty = np.linalg.norm(validation)
                    if left @ right > 6.5 * uncertainty and uncertainty > 0.:
                        vector = left + right
                        vector -= vectors @ (vectors.T @ vector)
                        vectors = np.column_stack((vectors, vector / np.linalg.norm(vector)))

            rank = vectors.shape[1]
            if not rank:
                return vectors
''')
s=s.replace('coef, residual, _ = solve(np.column_stack((orth, vectors)), weights)\n            score','coef, residual, normal = solve(np.column_stack((orth, vectors)), weights)\n            uncertainty = np.linalg.inv(normal)\n            score')
s=s.replace('''                mixing = np.linalg.solve(weighted_score @ score + ridge, weighted_score @ neural_coef)
''','''                observed_gram = weighted_score @ score + ridge
                correction = np.einsum("n,nij->ij", row_weight, uncertainty)
                noise = correction[-rank:, -rank:]
                eig, axes = eigh(.78 * noise, observed_gram, check_finite=False)
                adjustment = observed_gram @ axes
                corrected_gram = observed_gram - (
                    adjustment * np.minimum(eig, .65)
                ) @ adjustment.T
                cross = weighted_score @ neural_coef - .78 * correction[-rank:, :-rank]
                mixing = np.linalg.solve(corrected_gram, cross)
''')
s=s.replace('interference = factors(neural)','interference = factors(neural, scalp(profiles(shift)[1]))')
p.write_text(s)

# rollout line 137
from pathlib import Path
p=Path('model.py')
s=p.read_text()
s=s.replace('normal = gram + np.diag(np.broadcast_to(ridge, design.shape[1]))','''normal = gram.copy()
            index = np.arange(design.shape[1])
            normal[:, index, index] += ridge''')
s=s.replace('''            flat_gradient = gradient.reshape(-1, regions)
            weighted_gradient = flat_gradient.T * weights.ravel()
''','''            energy = (coef[:, :regions].reshape(epochs, times, regions)**2).mean(axis=1)
            typical_energy = np.maximum(np.median(energy, axis=0), .015)
            leverage = np.minimum(1., 3. * typical_energy / np.maximum(energy, 1e-8))
            gradient *= np.repeat(np.sqrt(leverage), times, axis=0)[:, None, :]
            flat_gradient = gradient.reshape(-1, regions)
            weighted_gradient = flat_gradient.T * weights.ravel()
''')
# Apply the same region weights to the gradient and score without
# distorting the curvature of cross-region updates.
s=s.replace('step = np.linalg.solve(curvature, weighted_gradient @ residual.ravel())','''score = np.einsum("npr,np,nr->r", gradient, weights * residual,
                              np.repeat(np.sqrt(leverage), times, axis=0))
            step = np.linalg.solve(curvature, score)''')
s=s.replace('''        covariance = np.linalg.inv(normal)[:, :regions, :regions]
''','''        inverse = np.linalg.inv(normal)
        if interference.shape[1]:
            nuisance = coef[:, regions:]
            error_var = np.diagonal(inverse, axis1=1, axis2=2)[:, regions:]
            coverage = available.mean(axis=1)
            reliable = coverage[:, None] / np.maximum(1., error_var)
            epoch_weight = reliable.reshape(epochs, times, -1).sum(axis=1)
            energy = reliable * (nuisance**2 - error_var)
            epoch_energy = energy.reshape(epochs, times, -1).sum(axis=1)
            typical = np.maximum(energy.sum(axis=0) / np.maximum(reliable.sum(axis=0), 1.), .2)
            variance = np.maximum((epoch_energy + 3. * typical) / (epoch_weight + 3.),
                                  .22 * typical + .18)
            penalty = np.full((rows, design.shape[1]), 1e-4)
            penalty[:, regions:] += np.repeat(1. / variance, times, axis=0)
            coef, residual, normal = solve(design, weights, penalty)
            inverse = np.linalg.inv(normal)
        covariance = inverse[:, :regions, :regions]
''')
p.write_text(s)

# rollout line 163
from pathlib import Path
p=Path('model.py')
s=p.read_text()
s=s.replace('''        polynomial = np.polynomial.polynomial.polyfit(frequency, log_profile.T, 2)
''','''        polynomial = np.empty((3, regions))
        for region, log_power in enumerate(log_profile):
            reliable = log_power > -80.
            if np.count_nonzero(reliable) < 3:
                reliable = np.ones(bins, dtype=bool)
            polynomial[:, region] = np.polynomial.polynomial.polyfit(
                frequency[reliable], log_power[reliable], 2
            )
''')
s=s.replace('''            reliability =''','''            reliability =''')
s=s.replace('''            gradient *= np.repeat(np.sqrt(leverage), times, axis=0)[:, None, :]
''','''            frame_leverage = np.repeat(np.sqrt(leverage), times, axis=0)
            gradient *= frame_leverage[:, None, :]
''')
s=s.replace('''            score = np.einsum("npr,np,nr->r", gradient, weights * residual,
                              np.repeat(np.sqrt(leverage), times, axis=0))
''','''            score = np.einsum("npr,np,nr->r", gradient, weights * residual, frame_leverage)
''')
s=s.replace('''            weights = robust_weights(residual, 2.6)
        coef, residual, normal''','''            weights = robust_weights(residual, 2.6)
            sensor_energy = (
                (available * np.minimum(residual**2, 16.)).reshape(rows, electrodes, bins).sum(axis=2)
                / np.maximum(observed.sum(axis=2), 1)
            )
            block_weight = np.minimum(1., 2.1 / np.maximum(sensor_energy, 1e-8))
            weights = (weights.reshape(rows, electrodes, bins) * block_weight[:, :, None]).reshape(rows, -1)
        coef, residual, normal''')
p.write_text(s)

# rollout line 181
from pathlib import Path
p=Path('model.py')
s=p.read_text()
s=s.replace('''        spatial = np.column_stack((maps_flat[tissue], np.ones(np.count_nonzero(tissue))))
        images = paired.reshape(count, -1)[:, tissue]
        spatial_penalty = np.eye(regions + 1) * 1e-7
''','''        spatial = maps_flat[tissue]
        offset = np.ones(len(spatial))
        offset_fit = spatial @ np.linalg.lstsq(spatial, offset, rcond=1e-8)[0]
        if np.linalg.norm(offset - offset_fit) > .02 * np.sqrt(len(spatial)):
            spatial = np.column_stack((spatial, offset))
        images = paired.reshape(count, -1)[:, tissue]
        spatial_penalty = np.eye(spatial.shape[1]) * 1e-7
''')
p.write_text(s)
