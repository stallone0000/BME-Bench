"""Spatial calibration for one slice. All arrays here use NumPy."""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import cdist


class Calibration:
    def __init__(self, scan):
        self.scan = scan
        self.img_cal = scan['reference'].reshape(len(scan['reference']), -1)
        self.grd = scan['xy'].reshape(-1, 2)
        self.src_vecs = scan['offsets']

    def pairs(self, shot, readout, voxel_inds, field):
        """Voxel responses relative to one Cartesian target."""
        positions = self.grd[voxel_inds]
        offsets = self.src_vecs[readout, shot]
        target = self.img_cal[:, voxel_inds].T
        field_phase = np.exp(2j * np.pi * self.scan['te'] * field[shot].ravel()[voxel_inds])
        moving = self.scan['moving'][shot].reshape(len(self.img_cal), -1)
        trajectory_phase = np.exp(-2j * np.pi * (positions @ offsets.T))
        phased_maps = moving[:, voxel_inds].T * field_phase[:, None]
        source = trajectory_phase[:, :, None] * phased_maps[:, None, :]
        return source, target

    def estimate(self):
        """Return field shifts in Hz [shot,y,x]."""
        nav = self.scan['nav']
        times = self.scan['times']
        angular_time = 2 * np.pi * (times - times.mean())
        xy = self.grd.reshape(*self.scan['xy'].shape)
        observed = xy[::2, ::2].reshape(-1, 2)

        # The polynomial component extrapolates background drift across gaps.
        # Two local components allow susceptibility changes on different scales.
        def polynomial(points):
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
            observed_kernel = kernels[0][np.ix_(good, good)]
            identity = np.eye(len(initial))
            cross = interpolators[0][:, good]

            def solve(information, rhs):
                root = np.sqrt(information)
                normal = identity + observed_kernel * root[:, None] * root
                lower = np.linalg.cholesky(normal)
                forward = solve_triangular(lower, rhs / root, lower=True)
                return root * solve_triangular(lower, forward, lower=True, trans='T')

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
            for step in range(29):
                sd = np.maximum(angle_sd, .32 * .79**step)
                candidates = np.column_stack([phase, np.angle(corrected)])
                agreement = (corrected[:, :, None] *
                             np.exp(-1j * candidates[:, None, :])).real
                log_likelihood = np.logaddexp(
                    (agreement - 1) / sd[:, None, None]**2,
                    np.log(.075 * sd[:, None, None]))
                phase = candidates[np.arange(len(phase)), log_likelihood.sum(axis=1).argmax(axis=1)]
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
                information = np.maximum(information, 1e-24)
                rhs = information * field + gradient
                if step == 19:
                    # Use the robust linearized observations to select spatial
                    # variance from the evidence in this shot.
                    root = np.sqrt(information)
                    best = np.inf
                    for candidate, kernel in enumerate(kernels):
                        subkernel = kernel[np.ix_(good, good)]
                        factor = np.linalg.cholesky(
                            identity + subkernel * root[:, None] * root)
                        whitened = solve_triangular(factor, rhs / root, lower=True)
                        criterion = (whitened @ whitened
                                     + 2 * np.log(factor.diagonal()).sum())
                        if criterion < best:
                            best = criterion
                            observed_kernel = subkernel
                            cross = interpolators[candidate][:, good]
                coefficients = solve(information, rhs)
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
