import numpy as np
import torch.nn as nn
from instrument import features, maps, volumes


class SpectrogramEncoder(nn.Module):
    def restore(self, power, lead, spectra):
        from scipy.linalg import helmert
        from scipy.optimize import minimize
        from threadpoolctl import threadpool_limits

        result = np.zeros((len(power), 6, 10), dtype=np.float64)
        lead = np.asarray(lead, dtype=np.float64)
        bins = np.arange(12, dtype=np.float64)
        contrast = helmert(12, full=False).T

        # The log of a Gaussian is quadratic, even when its peak lies between bins.
        nominal = np.asarray(spectra, dtype=np.float64)
        quadratic = np.linalg.pinv(np.stack([bins**2, bins, np.ones(12)], axis=1))
        curve = np.log(np.maximum(nominal, 1e-35)) @ quadratic.T
        curvature = np.minimum(curve[:, 0], -0.015)
        center = np.clip(-curve[:, 1] / (2 * curvature), -8, 19)

        def neural(parameters, derivatives=False):
            displacement = parameters[0]
            delta = np.roll(lead, 1 if displacement >= 0 else -1, axis=0) - lead
            scalp = lead + abs(displacement) * delta
            distance = bins[None, :] - center[:, None] - parameters[1:, None]
            profile = np.exp(curvature[:, None] * distance**2)
            spectral = profile @ contrast
            fields = scalp[:, None, :] * spectral.T[None, :, :]
            if not derivatives:
                return fields
            slope = (-2 * curvature[:, None] * distance * profile) @ contrast
            return (fields, (1 if displacement >= 0 else -1)
                    * delta[:, None, :] * spectral.T[None, :, :],
                    scalp[:, None, :] * slope.T[None, :, :])

        with threadpool_limits(limits=1):
            for epochs in np.array_split(np.arange(len(power)), 3):
                if not len(epochs):
                    continue
                raw = power[epochs].transpose(0, 3, 1, 2).reshape(-1, 16, 12)
                observed = np.isfinite(raw)
                observed_count = observed.sum(axis=-1)
                available = observed_count >= 3
                partial = available & (observed_count < 12)
                coverage = np.where(available, (observed_count - 1) / 11, 0)
                raw = np.where(observed, raw, 0).astype(np.float64)
                average = raw.sum(-1) / np.maximum(observed_count, 1)
                patches = np.where(observed, raw - average[..., None], 0) @ contrast
                patches *= available[..., None]
                if not np.any(patches):
                    continue
                frame_energy = np.sqrt(np.sum(patches**2, axis=(1, 2)) /
                                       np.maximum(available.sum(1), 1))
                typical = max(np.median(frame_energy), 1e-6)
                frame_weight = np.minimum(1, 3 * typical / np.maximum(frame_energy, 1e-8))
                flat = patches.reshape(len(raw), -1)
                seen = coverage**0.5 * frame_weight[:, None]**0.5
                counts = np.repeat(np.repeat(seen.T @ seen, 11, axis=0), 11, axis=1)
                covariance = (flat.T * frame_weight) @ flat
                covariance /= np.maximum(counts, max(1, len(raw) * 0.1))
                eigenvalues, eigenvectors = np.linalg.eigh(covariance)
                floor = max(np.median(eigenvalues), eigenvalues[-1] * 0.002, 1e-9)
                rank = int(np.clip(np.count_nonzero(eigenvalues > 5 * floor), 6, 13))
                projector = eigenvectors[:, -rank:]
                reliability = coverage * frame_weight[:, None]
                block = projector.reshape(16, 11, rank)
                for _ in range(9):
                    local_gram = block.transpose(0, 2, 1) @ block
                    normal = (reliability @ local_gram.reshape(16, -1)).reshape(-1, rank, rank)
                    normal += 0.002 * np.eye(rank)
                    rhs = (patches * reliability[..., None]).reshape(len(raw), -1) @ block.reshape(-1, rank)
                    scores = np.linalg.solve(normal, rhs[..., None])[..., 0]
                    innovation = patches - (scores @ block.reshape(-1, rank).T).reshape(patches.shape)
                    level = np.sqrt(np.mean(innovation**2, axis=-1))
                    ceiling = max(2.2 * np.median(level[available]), 1e-8)
                    reliability = coverage * np.minimum(1, ceiling / np.maximum(level, 1e-10))**2
                    normal = np.einsum("pe,pi,pj->eij", reliability, scores, scores, optimize=True)
                    normal += 1e-6 * np.eye(rank)
                    rhs = np.einsum("pe,pi,pef->eif", reliability, scores, patches, optimize=True)
                    block = np.linalg.solve(normal, rhs).transpose(0, 2, 1)
                projector, singular, _ = np.linalg.svd(block.reshape(-1, rank) @
                                                       np.linalg.cholesky(scores.T @ scores + 1e-8 * np.eye(rank)),
                                                       full_matrices=False)
                trust = singular**2 / (singular**2 + 3 * len(raw) * floor)
                subspace_cost = np.eye(176) - (projector * trust) @ projector.T

                def alignment(parameters):
                    fields, cap_slope, bin_slope = neural(parameters, True)
                    fields = fields.reshape(-1, 6)
                    cost_fields = subspace_cost @ fields
                    norm = np.sum(fields**2, axis=0) + 1e-12
                    cost = np.sum(fields * cost_fields, axis=0) / norm
                    gradient = 2 * (cost_fields - fields * cost) / norm
                    jac = np.r_[np.sum(gradient * cap_slope.reshape(-1, 6)),
                                np.sum(gradient * bin_slope.reshape(-1, 6), axis=0)]
                    return cost.sum(), jac

                # A grid over the shared displacement exposes alternate peaks
                # before local refinement of the seven run parameters.
                shifts = np.linspace(-1.25, 1.25, 41)
                distance = bins[None, None, :] - center[None, :, None] - shifts[:, None, None]
                profiles = np.exp(curvature[None, :, None] * distance**2) @ contrast
                initial = []
                for displacement in np.linspace(-1, 1, 9):
                    scalp = ((1 - abs(displacement)) * lead
                             + abs(displacement) * np.roll(lead, 1 if displacement >= 0 else -1, axis=0))
                    fields = (scalp.T[None, :, :, None] * profiles[:, :, None, :]).reshape(len(shifts), 6, -1)
                    norms = np.sum(fields**2, axis=-1) + 1e-12
                    costs = np.sum((fields @ subspace_cost) * fields, axis=-1) / norms
                    initial.append(np.r_[displacement, shifts[costs.argmin(axis=0)]])
                candidates = []
                for side in (-1, 1):
                    starts = [x for x in initial if side * x[0] >= 0]
                    start = min(starts, key=lambda x: alignment(x)[0]).copy()
                    start[0] = side * max(abs(start[0]), 1e-7)
                    candidates.append(minimize(alignment, start, jac=True, method="L-BFGS-B",
                                               bounds=[(-1, -1e-8) if side < 0 else (0, 1)]
                                               + [(-1.25, 1.25)] * 6,
                                               options={"maxiter": 24}))
                parameters = min(candidates, key=lambda fit: fit.fun).x
                scalp_atoms = []
                spectral_atoms = []
                weight = coverage * frame_weight[:, None]
                ridge = 1e-6 * max(1, np.mean(lead**2))

                def dictionary():
                    source = neural(parameters)
                    if not scalp_atoms:
                        return source
                    artifact = np.asarray(scalp_atoms).T[:, None, :] * np.asarray(spectral_atoms).T[None, :, :]
                    return np.concatenate([source, artifact], axis=-1)

                def regress(fields, weights):
                    size = fields.shape[-1]
                    local_gram = fields.transpose(0, 2, 1) @ fields
                    gram = (weights @ local_gram.reshape(16, -1)).reshape(-1, size, size)
                    gram[:, np.arange(size), np.arange(size)] += ridge
                    rhs = ((patches * weights[..., None]).reshape(len(raw), -1)
                           @ fields.reshape(-1, size))
                    amplitude = np.linalg.solve(gram, rhs[..., None])[..., 0]
                    residual = patches - (amplitude @ fields.reshape(-1, size).T).reshape(patches.shape)
                    return amplitude, residual, gram

                def robust_weights(residual, blend):
                    lengths = np.sqrt(np.mean(residual**2, axis=-1))
                    values = lengths[available]
                    common = max(np.median(values), 1e-7)
                    sensor = np.array([np.median(lengths[available[:, e], e])
                                       if available[:, e].any() else common for e in range(16)])
                    sensor = np.clip(0.75 * sensor + 0.25 * common, 0.5 * common, 2.5 * common)
                    cutoff = np.maximum(1.85 * sensor, blend)
                    robust = np.minimum(1, cutoff / np.maximum(lengths, 1e-10))**2
                    return coverage * robust * (common / sensor)**2, sensor

                def update_artifacts(fields, amplitude, residual, weights):
                    for j in range(len(scalp_atoms)):
                        envelope = amplitude[:, 6 + j]
                        old = fields[:, :, 6 + j]
                        part = residual + envelope[:, None, None] * old
                        weighted_envelope = weights * envelope[:, None]
                        energy = np.maximum(np.sum(weighted_envelope * envelope[:, None], axis=0), 1e-10)
                        cross = np.einsum("pe,pef->ef", weighted_envelope, part)
                        spectral = spectral_atoms[j]
                        scalp = (cross @ spectral) / energy
                        spectral = scalp @ cross
                        spectral /= max(np.linalg.norm(spectral), 1e-10)
                        scalp = (cross @ spectral) / energy
                        scalp_atoms[j], spectral_atoms[j] = scalp, spectral
                        residual = part - envelope[:, None, None] * (scalp[:, None] * spectral)

                def update_alignment(fields, amplitude, residual, gram, weights):
                    _, cap_slope, bin_slope = neural(parameters, True)
                    source = amplitude[:, :6]
                    jac = np.concatenate([
                        (source @ cap_slope.reshape(-1, 6).T).reshape(*patches.shape, 1),
                        bin_slope[None] * source[:, None, None, :]
                    ], axis=-1)
                    cross = np.einsum("pefj,efk,pe->pkj", jac, fields, weights, optimize=True)
                    projection = np.linalg.solve(gram, cross)
                    jac -= (projection.transpose(0, 2, 1) @ fields.reshape(-1, fields.shape[-1]).T
                            ).transpose(0, 2, 1).reshape(jac.shape)
                    jac *= np.sqrt(weights[:, :, None, None])
                    jac = jac.reshape(-1, 7)
                    hessian = jac.T @ jac
                    gradient = jac.T @ (residual * np.sqrt(weights[..., None])).ravel()
                    step = np.linalg.solve(hessian + np.diag(0.04 * hessian.diagonal() + 1e-8), gradient)
                    step = np.clip(step, -0.35, 0.35)
                    baseline = np.sum(weights[..., None] * residual**2)
                    original = parameters.copy()
                    for fraction in (1, 0.5, 0.25):
                        parameters[:] = np.clip(original + fraction * step, [-1]+[-1.25]*6, [1]+[1.25]*6)
                        _, new_residual, _ = regress(dictionary(), weights)
                        if np.sum(weights[..., None] * new_residual**2) <= baseline:
                            return
                    parameters[:] = original

                def refine_artifacts(fields, amplitude, residual, gram, weights):
                    if not scalp_atoms:
                        return
                    count = len(scalp_atoms)
                    directions = np.zeros((176, count, 27))
                    for j, (scalp, spectral) in enumerate(zip(scalp_atoms, spectral_atoms)):
                        directions[:, j, :16] = np.kron(np.eye(16), spectral[:, None]) * np.linalg.norm(scalp)
                        directions[:, j, 16:] = np.kron(scalp[:, None], np.eye(11))
                    dimension = count * 27
                    hessian = np.zeros((dimension, dimension))
                    gradient = np.zeros(dimension)
                    for start in range(0, len(raw), 96):
                        batch = slice(start, start + 96)
                        envelope = amplitude[batch, 6:]
                        jac = (directions[None] * envelope[:, None, :, None]).reshape(len(envelope), 176, dimension)
                        pixel_weight = np.sqrt(np.repeat(weights[batch], 11, axis=1))
                        jac *= pixel_weight[..., None]
                        design = pixel_weight[..., None] * fields.reshape(176, -1)
                        cross = design.transpose(0, 2, 1) @ jac
                        jac -= design @ np.linalg.solve(gram[batch], cross)
                        jac = jac.reshape(-1, dimension)
                        hessian += jac.T @ jac
                        weighted_residual = residual[batch].reshape(-1, 176) * pixel_weight
                        gradient += jac.T @ weighted_residual.ravel()
                    step = np.linalg.solve(hessian + np.diag(0.015 * hessian.diagonal() + 1e-8), gradient)
                    step = step.reshape(count, 27)
                    original_scalp = scalp_atoms.copy()
                    original_spectral = spectral_atoms.copy()
                    baseline = np.sum(weights[..., None] * residual**2)
                    for fraction in (1, 0.5, 0.25):
                        for j, (scalp, spectral) in enumerate(zip(original_scalp, original_spectral)):
                            updated = spectral + fraction * step[j, 16:]
                            norm = max(np.linalg.norm(updated), 1e-10)
                            scalp_atoms[j] = (scalp + fraction * step[j, :16] * np.linalg.norm(scalp)) * norm
                            spectral_atoms[j] = updated / norm
                        _, new_residual, _ = regress(dictionary(), weights)
                        if np.sum(weights[..., None] * new_residual**2) <= baseline:
                            return
                    scalp_atoms[:] = original_scalp
                    spectral_atoms[:] = original_spectral

                def search_peaks():
                    for r in range(6):
                        fields = dictionary()
                        rest = np.delete(fields, r, axis=-1)
                        _, residual, gram = regress(rest, weight)
                        displacement = parameters[0]
                        scalp = ((1 - abs(displacement)) * lead[:, r]
                                 + abs(displacement) * np.roll(lead[:, r], 1 if displacement >= 0 else -1))
                        scan = np.unique(np.r_[np.linspace(-1.25, 1.25, 31), parameters[1 + r]])
                        distance = bins - center[r] - scan[:, None]
                        profile = np.exp(curvature[r] * distance**2) @ contrast
                        candidates = (scalp[:, None, None] * profile.T[None]).reshape(176, -1)
                        pixel_weight = np.repeat(weight, 11, axis=1)
                        wdesign = rest.reshape(176, -1).T[None] * pixel_weight[:, None]
                        cross = wdesign @ candidates
                        norm = pixel_weight @ (candidates**2)
                        norm -= (cross * np.linalg.solve(gram, cross)).sum(axis=1)
                        match = (residual.reshape(-1, 176) * pixel_weight) @ candidates
                        energy = np.sum(match**2 / np.maximum(norm, 1e-9), axis=0)
                        parameters[1 + r] = scan[energy.argmax()]

                # Extract coherent residual fields, retaining only separable patterns
                # that explain substantially more than the residual noise floor.
                for index in range(7):
                    fields = dictionary()
                    amplitude, residual, gram = regress(fields, weight)
                    weight, sensor = robust_weights(residual, 0.28 * typical)
                    amplitude, residual, gram = regress(fields, weight)
                    if index:
                        update_alignment(fields, amplitude, residual, gram, weight)
                        fields = dictionary()
                        amplitude, residual, gram = regress(fields, weight)
                    weighted = (residual * np.sqrt(weight[..., None])).reshape(len(raw), -1)
                    matrix = weighted.T @ weighted
                    eigenvalues, vectors = np.linalg.eigh(matrix)
                    edge = max(np.median(eigenvalues) * 4.5,
                               np.sum(weight) / 16 * np.median(sensor)**2 * 2.9, 1e-10)
                    if index == 6 or eigenvalues[-1] < edge:
                        break
                    existing = fields.reshape(-1, fields.shape[-1])
                    q, _ = np.linalg.qr(existing)
                    seeds = []
                    for direction in vectors[:, -3:].T:
                        u, _, vh = np.linalg.svd(direction.reshape(16, 11), full_matrices=False)
                        for r in range(2):
                            # Fill the component hidden by the current fitted fields.
                            atom = np.outer(u[:, r], vh[r]).ravel()
                            for _ in range(12):
                                completed = direction + q @ (q.T @ atom)
                                a, s, b = np.linalg.svd(completed.reshape(16, 11), full_matrices=False)
                                atom = (s[0] * np.outer(a[:, 0], b[0])).ravel()
                            projected = atom - q @ (q.T @ atom)
                            score = projected @ matrix @ projected / max(projected @ projected, 1e-12)
                            if np.linalg.norm(projected) > 0.12:
                                seeds.append((score, a[:, 0], b[0]))
                    if not seeds:
                        break
                    score, scalp, spectral = max(seeds, key=lambda seed: seed[0])
                    if score < 0.82 * edge:
                        break
                    scalp_atoms.append(scalp)
                    spectral_atoms.append(spectral)
                    for _ in range(8):
                        fields = dictionary()
                        amplitude, residual, gram = regress(fields, weight)
                        update_artifacts(fields, amplitude, residual, weight)

                search_peaks()
                for iteration in range(24):
                    fields = dictionary()
                    amplitude, residual, gram = regress(fields, weight)
                    if partial.any():
                        prediction = (patches[partial] - residual[partial]) @ contrast.T
                        present = observed[partial]
                        measured = raw[partial]
                        offset = np.sum(np.where(present, measured - prediction, 0), axis=-1)
                        offset /= observed_count[partial]
                        filled = np.where(present, measured - offset[:, None], prediction)
                        patches[partial] = filled @ contrast
                        amplitude, residual, gram = regress(fields, weight)
                    weight, sensor = robust_weights(residual, 0.0)
                    amplitude, residual, gram = regress(fields, weight)
                    if iteration % 2 == 0:
                        update_alignment(fields, amplitude, residual, gram, weight)
                        fields = dictionary()
                        amplitude, residual, gram = regress(fields, weight)
                    if iteration in (3, 8, 13, 18, 23):
                        refine_artifacts(fields, amplitude, residual, gram, weight)
                    else:
                        update_artifacts(fields, amplitude, residual, weight)

                # If an interference mode has nearly the exact anatomy of
                # a source, compare the two possible assignments explicitly.
                if scalp_atoms:
                    shift_grid = np.linspace(-1.25, 1.25, 51)
                    for r in range(6):
                        fields = dictionary()
                        amplitude, residual, _ = regress(fields, weight)
                        source_level = np.mean(np.minimum(amplitude[:, :6]**2, 5), axis=0)
                        reference = max(np.median(source_level), 0.035)
                        if source_level[r] < 1.65 * reference:
                            continue
                        neural_atom = fields[:, :, r]
                        def normalize(vector):
                            return vector / max(np.linalg.norm(vector), 1e-10)

                        scalp = neural_atom @ normalize(neural_atom.sum(axis=0))
                        profiles = np.exp(curvature[r] * (bins - center[r] - shift_grid[:, None])**2) @ contrast
                        profiles /= np.maximum(np.linalg.norm(profiles, axis=1, keepdims=True), 1e-10)
                        baseline = np.sum(weight[..., None] * residual**2)
                        best = baseline
                        old_shift = parameters[r + 1]
                        old_spectral = normalize(neural_atom.sum(axis=0))
                        choice = None
                        for j, (scalp_art, spec_art) in enumerate(zip(scalp_atoms, spectral_atoms)):
                            spatial_match = abs(normalize(scalp) @ normalize(scalp_art))
                            spectral_match = abs(profiles @ spec_art)
                            k = spectral_match.argmax()
                            if spatial_match * spectral_match[k] < 0.965 or abs(shift_grid[k] - old_shift) < 0.23:
                                continue
                            parameters[r + 1] = shift_grid[k]
                            scalp_atoms[j], spectral_atoms[j] = scalp, old_spectral
                            new_amplitude, new_residual, _ = regress(dictionary(), weight)
                            energy = np.sum(weight[..., None] * new_residual**2)
                            level = np.mean(np.minimum(new_amplitude[:, r]**2, 5))
                            if level < 0.75 * source_level[r] and energy < best + 0.012 * baseline:
                                best = energy
                                choice = j, k
                            parameters[r + 1] = old_shift
                            scalp_atoms[j], spectral_atoms[j] = scalp_art, spec_art
                        if choice is not None:
                            j, k = choice
                            parameters[r + 1] = shift_grid[k]
                            scalp_atoms[j], spectral_atoms[j] = scalp, old_spectral
                            for _ in range(7):
                                fields = dictionary()
                                amplitude, residual, gram = regress(fields, weight)
                                update_alignment(fields, amplitude, residual, gram, weight)
                                fields = dictionary()
                                amplitude, residual, _ = regress(fields, weight)
                                update_artifacts(fields, amplitude, residual, weight)

                fields = dictionary()
                amplitude, residual, gram = regress(fields, weight)
                # Estimate temporal covariance after subtracting inversion noise.
                # Its precision regularizes frames with weak sensor coverage.
                count = fields.shape[-1]
                precision = np.median(sensor)**2
                system = np.zeros((len(epochs), 10, count, 10, count))
                times = np.arange(10)
                system[:, times, :, times, :] = gram.reshape(len(epochs), 10, count, count).transpose(1, 0, 2, 3)
                time_series = amplitude.reshape(len(epochs), 10, count).transpose(2, 0, 1)
                inversion_noise = precision * np.linalg.inv(gram)
                noise = np.diagonal(inversion_noise, axis1=1, axis2=2).reshape(len(epochs), 10, count)
                sample_covariance = time_series.transpose(0, 2, 1) @ time_series / len(epochs)
                sample_covariance -= np.eye(10) * np.median(noise, axis=0).T[:, None, :]
                scale = np.maximum(np.mean(np.diagonal(sample_covariance, axis1=1, axis2=2), axis=1), 1e-6)
                normalized = sample_covariance / scale[:, None, None]
                pooled = np.median(normalized[:6], axis=0)
                separation = (times[:, None] - times[None, :])**2
                pooled = 0.70 * pooled + 0.30 * np.exp(-separation / 7)
                normalized[:6] = 0.25 * normalized[:6] + 0.75 * pooled
                typical_source = np.median(scale[:6])
                scale[:6] = np.clip(0.45 * scale[:6] + 0.55 * typical_source, 0.035, 0.43)
                eig, vec = np.linalg.eigh(normalized)
                lowest = np.r_[np.full(6, 0.065), np.full(count - 6, 0.05)]
                inverse_covariance = (vec * (1 / np.maximum(eig, lowest[:, None]))[:, None, :]) @ vec.transpose(0, 2, 1)
                penalty = precision * inverse_covariance / scale[:, None, None]
                system += np.einsum("itu,ij->tiuj", penalty, np.eye(count))
                rhs = (gram @ amplitude[..., None]).reshape(len(epochs), 10 * count, 1)
                fitted = np.linalg.solve(system.reshape(len(epochs), 10 * count, 10 * count), rhs)
                fitted = fitted.reshape(len(epochs), 10, count)
                recovered = fitted[:, :, :6].copy()
                if count > 6:
                    envelopes = fitted[:, :, 6:].reshape(-1, count - 6)
                    source = recovered.reshape(-1, 6)
                    # Remove residual linear leakage associated with the recovered
                    # interference envelopes, correcting for shared inversion noise.
                    mean_noise = np.median(inversion_noise, axis=0)
                    envelope_covariance = envelopes.T @ envelopes / len(envelopes)
                    cross_covariance = source.T @ envelopes / len(envelopes)
                    cross_covariance -= mean_noise[:6, 6:] * 0.65
                    variance = np.maximum(np.diag(envelope_covariance), 1e-9)
                    cross_scale = np.sqrt(np.maximum(np.mean(source**2, axis=0), 1e-9)[:, None] * variance)
                    cross_covariance *= np.maximum(0, 1 - 0.10 * cross_scale /
                                                    np.maximum(np.abs(cross_covariance), 1e-9))
                    coupling = np.linalg.solve(envelope_covariance + np.diag(0.10 * variance),
                                               cross_covariance.T)
                    recovered -= (envelopes @ coupling).reshape(recovered.shape)
                result[epochs] = recovered.transpose(0, 2, 1)

        return np.clip(result, -2, 2)

    def forward(self, power, lead, spectra):
        a = self.restore(power, lead, spectra)
        return a, features(a, spectra)


class VolumeDecoder(nn.Module):
    def calibrate(self, response, basis, paired):
        from scipy.optimize import least_squares
        from scipy.special import expit
        from threadpoolctl import threadpool_limits

        m = len(paired)
        n = len(response)
        if m == 0 or m == n:
            return np.zeros((n - m, 6), dtype=np.float64)
        response = np.asarray(response, dtype=np.float64)
        maps_flat = np.asarray(basis, dtype=np.float64).reshape(6, -1)
        tissue = np.any(maps_flat != 0, axis=0)
        if not tissue.any():
            return np.zeros((n - m, 6), dtype=np.float64)
        maps_flat = maps_flat[:, tissue]
        images = np.asarray(paired, dtype=np.float64).reshape(m, -1)[:, tissue]

        with threadpool_limits(limits=1):
            # The shared tissue offset is a free parameter for each image.
            centered = maps_flat - maps_flat.mean(axis=1, keepdims=True)
            images = images - images.mean(axis=1, keepdims=True)
            inverse = np.linalg.pinv(centered, rcond=1e-5)
            observed = images @ inverse
            spatial_error = images - observed @ centered
            voxel_noise = np.median(np.abs(spatial_error)) / 0.67449
            coefficient_noise = voxel_noise * np.sqrt(np.sum(inverse**2, axis=0))
            scale = np.clip(0.022 + coefficient_noise, 0.024, 0.10)

            left, singular, _ = np.linalg.svd(centered, full_matrices=False)
            correlated = singular.size == 6 and singular[-1] > 0 and singular[0] > 24 * singular[-1]
            if correlated:
                uncertainty = np.hypot(0.028, voxel_noise / singular)
                whiten = left / uncertainty
                corruption = whiten / np.maximum(np.linalg.norm(whiten, axis=1, keepdims=True), 1e-10)

            def spatial_residual(predicted, jac=None):
                error = (predicted - observed) @ whiten
                overlap = error @ corruption.T
                region = np.abs(overlap).argmax(axis=1)
                removed = overlap[np.arange(m), region]
                contaminated = np.abs(removed) > 3.4
                direction = corruption[region] * contaminated[:, None]
                error -= removed[:, None] * direction
                error = np.column_stack([error, 3.4 * contaminated])
                if jac is None:
                    return error
                gradient = np.einsum("nrj,rt->ntj", jac, whiten)
                gradient -= direction[:, :, None] * np.einsum("nt,ntj->nj", direction, gradient)[:, None]
                return error, np.pad(gradient, ((0, 0), (0, 1), (0, 0)))

            lag = 25 - 2 * np.arange(10)
            regions = np.arange(6)
            directions = ((np.arange(64)[:, None] >> regions) & 1) * 2 - 1
            destinations = (regions + directions) % 6
            center = np.array([10.0, 2.5, 19.5, 3.5, 0.15, 1.0, 0.31])
            lower = np.array([6.5, 1.5, 14.5, 2.5, 0.06, 0.78, 0.21])
            upper = np.array([13.5, 3.5, 24.5, 4.5, 0.24, 1.22, 0.41])
            half_range = (upper - lower) / 2
            prior = np.array([0.14, 0.35, 0.37, 0.40, 0.36, 0.25, 0.19])
            all_lower = np.r_[-1., np.tile((lower - center) / half_range, 6)]
            all_upper = np.r_[1., np.tile((upper - center) / half_range, 6)]
            loads = np.stack([np.sqrt(np.mean(response[:, :, :h]**2, axis=(1, 2)))
                              for h in range(3, 9)])

            def kinetics(parameters):
                location, width, late, spread, height, magnitude, spill = parameters.T
                distance = lag - location[:, None]
                shape = np.exp(-0.5 * (distance / width[:, None])**2)
                positive = shape / shape.sum(axis=1, keepdims=True)
                peak_index = positive.argmax(axis=1)
                peak = positive[regions, peak_index, None]
                late_distance = lag - late[:, None]
                rebound = np.exp(-0.5 * (late_distance / spread[:, None])**2)
                negative = height[:, None] * peak * rebound
                kernel = (positive - negative) * magnitude[:, None]

                dloc = distance / width[:, None]**2
                dwidth = distance**2 / width[:, None]**3
                dloc -= np.sum(dloc * positive, axis=1, keepdims=True)
                dwidth -= np.sum(dwidth * positive, axis=1, keepdims=True)
                derivatives = np.stack([
                    (positive * dloc - negative * dloc[regions, peak_index, None]) * magnitude[:, None],
                    (positive * dwidth - negative * dwidth[regions, peak_index, None]) * magnitude[:, None],
                    -negative * late_distance / spread[:, None]**2 * magnitude[:, None],
                    -negative * late_distance**2 / spread[:, None]**3 * magnitude[:, None],
                    -peak * rebound * magnitude[:, None],
                    positive - negative,
                ], axis=-1)
                return kernel, derivatives, spill

            def gain(load, midpoint):
                activation = expit((midpoint - load) / 0.038)
                return 0.28 + 0.72 * activation, 0.72 / 0.038 * activation * (1 - activation)

            def model(x, load, route, data, jacobian=False):
                parameters = center + x[1:].reshape(6, 7) * half_range
                kernel, derivatives, spill = kinetics(parameters)
                vascular, slope = gain(load, 0.385 + 0.155 * x[0])
                drive = np.einsum("nrt,rt->nr", data, kernel)
                transfer = np.diag(1 - spill)
                transfer[regions, route] = spill
                redistributed = drive @ transfer
                prediction = vascular[:, None] * redistributed
                if not jacobian:
                    peak = np.max(np.abs(prediction))
                    return prediction * min(1, 3.8 / max(peak, 1e-10))
                temporal_gradient = np.einsum("nrt,rtj->nrj", data, derivatives)
                temporal_gradient *= vascular[:, None, None] * half_range[None, None, :6]
                jac = np.zeros((len(data), 6, 43))
                jac[:, :, 0] = slope[:, None] * redistributed * 0.155
                regional_jac = jac[:, :, 1:].reshape(len(data), 6, 6, 7)
                for r in regions:
                    destination = route[r]
                    regional_jac[:, r, r, :6] = temporal_gradient[:, r] * (1 - spill[r])
                    regional_jac[:, destination, r, :6] = temporal_gradient[:, r] * spill[r]
                    regional_jac[:, r, r, 6] = -vascular * drive[:, r] * half_range[6]
                    regional_jac[:, destination, r, 6] = -regional_jac[:, r, r, 6]
                return prediction, jac

            def fit(history, direction, start, robust=False):
                route = destinations[direction]
                load = loads[history, :m]
                inv_scale = 1 / scale
                cache_x = None

                def evaluate(x):
                    nonlocal cache_x, residual, derivative
                    if cache_x is None or not np.array_equal(cache_x, x):
                        pred, jac = model(x, load, route, response[:m], True)
                        if correlated and robust:
                            error, jac = spatial_residual(pred, jac)
                        else:
                            error = (pred - observed) * inv_scale
                            jac = jac * inv_scale[None, :, None]
                        residual = np.r_[error.ravel(), x[1:] * np.tile(prior, 6)]
                        derivative = np.vstack([jac.reshape(-1, 43), prior_jac])
                        cache_x = x.copy()

                residual = derivative = None
                solution = least_squares(
                    lambda x: (evaluate(x), residual)[1],
                    np.clip(start, all_lower, all_upper),
                    jac=lambda x: (evaluate(x), derivative)[1],
                    bounds=(all_lower, all_upper), x_scale="jac",
                    loss="linear" if correlated and robust else ("cauchy" if robust else "soft_l1"),
                    f_scale=2.1 if robust else 1.45,
                    max_nfev=24 if robust else 27, ftol=0.0006,
                )
                return solution.x

            prior_jac = np.pad(np.diag(np.tile(prior, 6)), ((0, 0), (1, 0)))

            # Screen the discrete routes with a regularized linear model at
            # several gain midpoints before fitting the continuous kernel.
            typical_kernel = kinetics(np.tile(center, (6, 1)))[0]
            typical_drive = np.einsum("nrt,rt->nr", response[:m], typical_kernel)
            route_mask = np.eye(6)[destinations].transpose(0, 2, 1)
            clipped_target = np.clip(observed, -2.8, 2.8)
            target = (clipped_target / scale).ravel()
            split_prior = np.r_[np.full(6, 0.69), np.full(6, 0.31)]
            eye = np.eye(12)
            fits = []
            for history in range(6):
                best = np.full(64, np.inf)
                starts = np.zeros((64, 43))
                for midpoint in (0.27, 0.33, 0.39, 0.45, 0.51):
                    drives = gain(loads[history, :m], midpoint)[0][:, None] * typical_drive
                    stay = drives[:, None, :] * np.eye(6)[None] / scale[None, :, None]
                    drain = drives[None, :, None, :] * route_mask[:, None] / scale[None, None, :, None]
                    design = np.concatenate([np.broadcast_to(stay, drain.shape), drain], axis=-1)
                    design = design.reshape(64, -1, 12)
                    strength = 5.0
                    shifted = target[None] - (design @ split_prior)
                    screened = 1 / np.sqrt(1 + (shifted / 3.5)**2)
                    for _ in range(2):
                        weighted = design.transpose(0, 2, 1) * screened[:, None]
                        gram = weighted @ design + strength * eye
                        rhs = (weighted @ shifted[..., None])
                        offsets = np.linalg.solve(gram, rhs)[..., 0]
                        error = shifted - (design @ offsets[..., None])[..., 0]
                        screened = 1 / np.sqrt(1 + (error / 2.0)**2)
                    objective = np.sum(np.sqrt(1 + (error / 1.6)**2) - 1, axis=1)
                    objective += strength / (2 * 1.6**2) * np.sum(offsets**2, axis=1)
                    improve = objective < best
                    best[improve] = objective[improve]
                    starts[improve, 0] = (midpoint - 0.385) / 0.155
                    estimate = split_prior + offsets
                    magnitude = np.maximum(0.4, estimate[:, :6] + estimate[:, 6:])
                    starts[improve, 6::7] = ((magnitude - 1) / half_range[5])[improve]
                    starts[improve, 7::7] = ((estimate[:, 6:] / magnitude - 0.31) / half_range[6])[improve]
                for direction in np.argsort(best)[:2 if m >= 24 else 1]:
                    x = fit(history, direction, starts[direction])
                    fits.append((history, direction, x))

            def fit_score(entry):
                history, direction, x = entry
                predicted = model(x, loads[history, :m], destinations[direction], response[:m])
                error = (predicted - observed) / scale
                return (np.log1p((error / 2.1)**2).sum() * 2.1**2
                        + np.sum((x[1:] * np.tile(prior, 6))**2))

            fits.sort(key=fit_score)
            if correlated:
                best_histories = {}
                for entry in fits:
                    best_histories.setdefault(entry[0], entry)
                retained = list(best_histories.values())
            else:
                retained = fits[:6]

            def final_score(entry):
                if not correlated:
                    return fit_score(entry)
                h, d, x = entry
                predicted = model(x, loads[h, :m], destinations[d], response[:m])
                return np.sum(spatial_residual(predicted)**2) + np.sum((x[1:] * np.tile(prior, 6))**2)

            finalists = []
            for history, direction, x in retained:
                x = fit(history, direction, x, robust=True)
                entry = (history, direction, x)
                finalists.append(entry)
            finalists.sort(key=final_score)
            history, direction, x = finalists[0]
            for r in regions:
                alternative = direction ^ (1 << int(r))
                if any(h == history and d == alternative for h, d, _ in finalists):
                    continue
                refitted = fit(history, alternative, x, robust=True)
                finalists.append((history, alternative, refitted))

            scores = np.array([final_score(entry) for entry in finalists])
            weights = np.exp(-(scores - scores.min()) / 3.0)
            weights /= weights.sum()
            estimates = np.stack([model(x, loads[h], destinations[d], response)[m:]
                                  for h, d, x in finalists])
            prediction = np.einsum("i,inr->nr", weights, estimates)
            return np.clip(prediction, -4, 4)

    def forward(self, response, atlas, mask, paired):
        basis = maps(atlas, mask)
        coeff = self.calibrate(response, basis, paired)
        return coeff, volumes(coeff, basis)


class Reconstruction(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = SpectrogramEncoder()
        self.decoder = VolumeDecoder()

    def forward(self, power, lead, spectra, atlas, mask, paired):
        activity, response = self.encoder(power, lead, spectra)
        coeff, volume = self.decoder(response, atlas, mask, paired)
        return activity, coeff, volume
