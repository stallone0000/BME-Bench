# Edit 3
from pathlib import Path
p=Path('model.py')
s=p.read_text().replace('        raise NotImplementedError("Recover regional modulation")','        from scipy.linalg import helmert\n        from scipy.optimize import minimize\n        from threadpoolctl import threadpool_limits\n\n        result = np.zeros((len(power), 6, 10), dtype=np.float64)\n        lead = np.asarray(lead, dtype=np.float64)\n        bins = np.arange(12, dtype=np.float64)\n        contrast = helmert(12, full=False).T\n\n        # The log of a Gaussian is quadratic, even when its peak lies between bins.\n        nominal = np.asarray(spectra, dtype=np.float64)\n        quadratic = np.linalg.pinv(np.stack([bins**2, bins, np.ones(12)], axis=1))\n        curve = np.log(np.maximum(nominal, 1e-35)) @ quadratic.T\n        curvature = np.minimum(curve[:, 0], -0.015)\n        center = np.clip(-curve[:, 1] / (2 * curvature), -8, 19)\n\n        def neural(parameters, derivatives=False):\n            displacement = parameters[0]\n            delta = np.roll(lead, 1 if displacement >= 0 else -1, axis=0) - lead\n            scalp = lead + abs(displacement) * delta\n            distance = bins[None, :] - center[:, None] - parameters[1:, None]\n            profile = np.exp(curvature[:, None] * distance**2)\n            spectral = profile @ contrast\n            fields = scalp[:, None, :] * spectral.T[None, :, :]\n            if not derivatives:\n                return fields\n            slope = (-2 * curvature[:, None] * distance * profile) @ contrast\n            return (fields, (1 if displacement >= 0 else -1)\n                    * delta[:, None, :] * spectral.T[None, :, :],\n                    scalp[:, None, :] * slope.T[None, :, :])\n\n        with threadpool_limits(limits=1):\n            for epochs in np.array_split(np.arange(len(power)), 3):\n                if not len(epochs):\n                    continue\n                raw = power[epochs].transpose(0, 3, 1, 2).reshape(-1, 16, 12)\n                observed = np.isfinite(raw)\n                available = observed.sum(axis=-1) >= 7\n                raw = np.where(observed, raw, 0).astype(np.float64)\n                average = raw.sum(-1) / np.maximum(observed.sum(-1), 1)\n                patches = np.where(observed, raw - average[..., None], 0) @ contrast\n                patches *= available[..., None]\n                if not np.any(patches):\n                    continue\n                frame_energy = np.sqrt(np.sum(patches**2, axis=(1, 2)) /\n                                       np.maximum(available.sum(1), 1))\n                typical = max(np.median(frame_energy), 1e-6)\n                frame_weight = np.minimum(1, 3 * typical / np.maximum(frame_energy, 1e-8))\n                flat = patches.reshape(len(raw), -1)\n                seen = available * frame_weight[:, None]**0.5\n                counts = np.repeat(np.repeat(seen.T @ seen, 11, axis=0), 11, axis=1)\n                covariance = (flat.T * frame_weight) @ flat\n                covariance /= np.maximum(counts, max(1, len(raw) * 0.1))\n                eigenvalues, eigenvectors = np.linalg.eigh(covariance)\n                floor = max(np.median(eigenvalues), eigenvalues[-1] * 0.002, 1e-9)\n                subspace_cost = (eigenvectors *\n                                 (floor / np.maximum(eigenvalues, floor))**0.9) @ eigenvectors.T\n\n                def alignment(parameters):\n                    fields, cap_slope, bin_slope = neural(parameters, True)\n                    fields = fields.reshape(-1, 6)\n                    cost_fields = subspace_cost @ fields\n                    norm = np.sum(fields**2, axis=0) + 1e-12\n                    cost = np.sum(fields * cost_fields, axis=0) / norm\n                    gradient = 2 * (cost_fields - fields * cost) / norm\n                    jac = np.r_[np.sum(gradient * cap_slope.reshape(-1, 6)),\n                                np.sum(gradient * bin_slope.reshape(-1, 6), axis=0)]\n                    return cost.sum(), jac\n\n                candidates = [minimize(alignment, np.r_[sign * 0.25, np.zeros(6)],\n                                       jac=True, method="L-BFGS-B",\n                                       bounds=[cap_bounds] + [(-1.25, 1.25)] * 6,\n                                       options={"maxiter": 24})\n                              for sign, cap_bounds in [(-1, (-1, -1e-8)), (1, (0, 1))]]\n                parameters = min(candidates, key=lambda fit: fit.fun).x\n                scalp_atoms = []\n                spectral_atoms = []\n                weight = available * frame_weight[:, None]\n                ridge = 1e-6 * max(1, np.mean(lead**2))\n\n                def dictionary():\n                    source = neural(parameters)\n                    if not scalp_atoms:\n                        return source\n                    artifact = np.asarray(scalp_atoms).T[:, None, :] * np.asarray(spectral_atoms).T[None, :, :]\n                    return np.concatenate([source, artifact], axis=-1)\n\n                def regress(fields, weights):\n                    size = fields.shape[-1]\n                    local_gram = fields.transpose(0, 2, 1) @ fields\n                    gram = (weights @ local_gram.reshape(16, -1)).reshape(-1, size, size)\n                    gram[:, np.arange(size), np.arange(size)] += ridge\n                    rhs = ((patches * weights[..., None]).reshape(len(raw), -1)\n                           @ fields.reshape(-1, size))\n                    amplitude = np.linalg.solve(gram, rhs[..., None])[..., 0]\n                    residual = patches - (amplitude @ fields.reshape(-1, size).T).reshape(patches.shape)\n                    return amplitude, residual, gram\n\n                def robust_weights(residual, blend):\n                    lengths = np.sqrt(np.mean(residual**2, axis=-1))\n                    values = lengths[available]\n                    common = max(np.median(values), 1e-7)\n                    sensor = np.array([np.median(lengths[available[:, e], e])\n                                       if available[:, e].any() else common for e in range(16)])\n                    sensor = np.clip(0.75 * sensor + 0.25 * common, 0.5 * common, 2.5 * common)\n                    cutoff = np.maximum(1.85 * sensor, blend)\n                    robust = np.minimum(1, cutoff / np.maximum(lengths, 1e-10))**2\n                    return available * robust * (common / sensor)**2, sensor\n\n                def update_artifacts(fields, amplitude, residual, weights):\n                    for j in range(len(scalp_atoms)):\n                        envelope = amplitude[:, 6 + j]\n                        old = fields[:, :, 6 + j]\n                        part = residual + envelope[:, None, None] * old\n                        weighted_envelope = weights * envelope[:, None]\n                        energy = np.maximum(np.sum(weighted_envelope * envelope[:, None], axis=0), 1e-10)\n                        cross = np.einsum("pe,pef->ef", weighted_envelope, part)\n                        spectral = spectral_atoms[j]\n                        scalp = (cross @ spectral) / energy\n                        spectral = scalp @ cross\n                        spectral /= max(np.linalg.norm(spectral), 1e-10)\n                        scalp = (cross @ spectral) / energy\n                        scalp_atoms[j], spectral_atoms[j] = scalp, spectral\n                        residual = part - envelope[:, None, None] * (scalp[:, None] * spectral)\n\n                def update_alignment(fields, amplitude, residual, gram, weights, iteration):\n                    _, cap_slope, bin_slope = neural(parameters, True)\n                    source = amplitude[:, :6]\n                    jac = np.concatenate([\n                        (source @ cap_slope.reshape(-1, 6).T).reshape(*patches.shape, 1),\n                        bin_slope[None] * source[:, None, None, :]\n                    ], axis=-1)\n                    cross = np.einsum("pefj,efk,pe->pkj", jac, fields, weights, optimize=True)\n                    projection = np.linalg.solve(gram, cross)\n                    jac -= (projection.transpose(0, 2, 1) @ fields.reshape(-1, fields.shape[-1]).T\n                            ).transpose(0, 2, 1).reshape(jac.shape)\n                    jac *= np.sqrt(weights[:, :, None, None])\n                    jac = jac.reshape(-1, 7)\n                    hessian = jac.T @ jac\n                    gradient = jac.T @ (residual * np.sqrt(weights[..., None])).ravel()\n                    step = np.linalg.solve(hessian + np.diag(0.04 * hessian.diagonal() + 1e-8), gradient)\n                    step = np.clip(step, -0.35, 0.35)\n                    baseline = np.sum(weights[..., None] * residual**2)\n                    original = parameters.copy()\n                    for fraction in (1, 0.5, 0.25):\n                        parameters[:] = np.clip(original + fraction * step, [-1]+[-1.25]*6, [1]+[1.25]*6)\n                        _, new_residual, _ = regress(dictionary(), weights)\n                        if np.sum(weights[..., None] * new_residual**2) <= baseline:\n                            return\n                    parameters[:] = original\n\n                # Extract coherent residual fields, retaining only separable patterns\n                # that explain substantially more than the residual noise floor.\n                for index in range(7):\n                    fields = dictionary()\n                    amplitude, residual, gram = regress(fields, weight)\n                    weight, sensor = robust_weights(residual, 0.28 * typical)\n                    amplitude, residual, gram = regress(fields, weight)\n                    if index:\n                        update_alignment(fields, amplitude, residual, gram, weight, index)\n                        fields = dictionary()\n                        amplitude, residual, gram = regress(fields, weight)\n                    weighted = (residual * np.sqrt(weight[..., None])).reshape(len(raw), -1)\n                    matrix = weighted.T @ weighted\n                    eigenvalues, vectors = np.linalg.eigh(matrix)\n                    edge = max(np.median(eigenvalues) * 4.5,\n                               np.sum(weight) / 16 * np.median(sensor)**2 * 2.9, 1e-10)\n                    if index == 6 or eigenvalues[-1] < edge:\n                        break\n                    component = vectors[:, -1]\n                    existing = fields.reshape(-1, fields.shape[-1])\n                    q, _ = np.linalg.qr(existing)\n                    seeds = []\n                    for direction in vectors[:, -3:].T:\n                        u, _, vh = np.linalg.svd(direction.reshape(16, 11), full_matrices=False)\n                        for r in range(2):\n                            # Fill the component hidden by the current fitted fields.\n                            atom = np.outer(u[:, r], vh[r]).ravel()\n                            for _ in range(12):\n                                completed = direction + q @ (q.T @ atom)\n                                a, s, b = np.linalg.svd(completed.reshape(16, 11), full_matrices=False)\n                                atom = (s[0] * np.outer(a[:, 0], b[0])).ravel()\n                            projected = atom - q @ (q.T @ atom)\n                            score = projected @ matrix @ projected / max(projected @ projected, 1e-12)\n                            if np.linalg.norm(projected) > 0.12:\n                                seeds.append((score, a[:, 0], b[0]))\n                    if not seeds:\n                        break\n                    score, scalp, spectral = max(seeds, key=lambda seed: seed[0])\n                    if score < 0.82 * edge:\n                        break\n                    scalp_atoms.append(scalp)\n                    spectral_atoms.append(spectral)\n                    for _ in range(8):\n                        fields = dictionary()\n                        amplitude, residual, gram = regress(fields, weight)\n                        update_artifacts(fields, amplitude, residual, weight)\n\n                for iteration in range(16):\n                    fields = dictionary()\n                    amplitude, residual, gram = regress(fields, weight)\n                    weight, sensor = robust_weights(residual, 0.0)\n                    amplitude, residual, gram = regress(fields, weight)\n                    if iteration % 2 == 0:\n                        update_alignment(fields, amplitude, residual, gram, weight, iteration)\n                        fields = dictionary()\n                        amplitude, residual, gram = regress(fields, weight)\n                    update_artifacts(fields, amplitude, residual, weight)\n\n                fields = dictionary()\n                amplitude, residual, gram = regress(fields, weight)\n                # Mild temporal regularization acts most strongly on frames with\n                # missing or downweighted sensors and on weakly resolved sources.\n                count = fields.shape[-1]\n                precision = np.median(sensor)**2\n                curvature_operator = np.diff(np.eye(10), n=2, axis=0)\n                temporal = curvature_operator.T @ curvature_operator\n                system = np.zeros((len(epochs), 10, count, 10, count))\n                times = np.arange(10)\n                system[:, times, :, times, :] = gram.reshape(len(epochs), 10, count, count).transpose(1, 0, 2, 3)\n                penalty = np.zeros(count)\n                source_values = amplitude[:, :6].reshape(len(epochs), 10, 6)\n                scatter = np.median(np.abs(source_values), axis=(0, 1))\n                penalty[:6] = precision / np.maximum(0.13, 1.5 * scatter)**2\n                system += np.einsum("tu,ij->tiuj", 0.23 * temporal + 0.10 * np.eye(10), np.diag(penalty))\n                rhs = (gram @ amplitude[..., None]).reshape(len(epochs), 10 * count, 1)\n                fitted = np.linalg.solve(system.reshape(len(epochs), 10 * count, 10 * count), rhs)\n                result[epochs] = fitted.reshape(len(epochs), 10, count)[:, :, :6].transpose(0, 2, 1)\n        return np.clip(result, -2, 2)'.rstrip())
p.write_text(s)

# Edit 4
from pathlib import Path
p=Path('model.py')
s=p.read_text().replace('        raise NotImplementedError("Estimate regional BOLD contrast")','        from scipy.optimize import least_squares\n        from scipy.special import expit\n        from threadpoolctl import threadpool_limits\n\n        m = len(paired)\n        n = len(response)\n        if m == 0 or m == n:\n            return np.zeros((n - m, 6), dtype=np.float64)\n        response = np.asarray(response, dtype=np.float64)\n        maps_flat = np.asarray(basis, dtype=np.float64).reshape(6, -1)\n        tissue = np.any(maps_flat != 0, axis=0)\n        if not tissue.any():\n            return np.zeros((n - m, 6), dtype=np.float64)\n        maps_flat = maps_flat[:, tissue]\n        images = np.asarray(paired, dtype=np.float64).reshape(m, -1)[:, tissue]\n\n        with threadpool_limits(limits=1):\n            # The shared tissue offset is a free parameter for each image.\n            centered = maps_flat - maps_flat.mean(axis=1, keepdims=True)\n            images = images - images.mean(axis=1, keepdims=True)\n            inverse = np.linalg.pinv(centered, rcond=1e-5)\n            observed = images @ inverse\n            spatial_error = images - observed @ centered\n            voxel_noise = np.median(np.abs(spatial_error)) / 0.67449\n            coefficient_noise = voxel_noise * np.sqrt(np.sum(inverse**2, axis=0))\n            scale = np.clip(0.022 + coefficient_noise, 0.024, 0.10)\n\n            lag = 25 - 2 * np.arange(10)\n            regions = np.arange(6)\n            directions = ((np.arange(64)[:, None] >> regions) & 1) * 2 - 1\n            destinations = (regions + directions) % 6\n            center = np.array([10.0, 2.5, 19.5, 3.5, 0.15, 1.0, 0.31])\n            lower = np.array([6.5, 1.5, 14.5, 2.5, 0.06, 0.78, 0.21])\n            upper = np.array([13.5, 3.5, 24.5, 4.5, 0.24, 1.22, 0.41])\n            half_range = (upper - lower) / 2\n            prior = np.array([0.14, 0.35, 0.37, 0.40, 0.36, 0.25, 0.19])\n            initial = np.zeros(43)\n            all_lower = np.r_[-1., np.tile((lower - center) / half_range, 6)]\n            all_upper = np.r_[1., np.tile((upper - center) / half_range, 6)]\n            loads = np.stack([np.sqrt(np.mean(response[:, :, :h]**2, axis=(1, 2)))\n                              for h in range(3, 9)])\n\n            def kinetics(parameters):\n                location, width, late, spread, height, magnitude, spill = parameters.T\n                distance = lag - location[:, None]\n                shape = np.exp(-0.5 * (distance / width[:, None])**2)\n                positive = shape / shape.sum(axis=1, keepdims=True)\n                peak_index = positive.argmax(axis=1)\n                peak = positive[regions, peak_index, None]\n                late_distance = lag - late[:, None]\n                rebound = np.exp(-0.5 * (late_distance / spread[:, None])**2)\n                negative = height[:, None] * peak * rebound\n                kernel = (positive - negative) * magnitude[:, None]\n\n                dloc = distance / width[:, None]**2\n                dwidth = distance**2 / width[:, None]**3\n                dloc -= np.sum(dloc * positive, axis=1, keepdims=True)\n                dwidth -= np.sum(dwidth * positive, axis=1, keepdims=True)\n                derivatives = np.stack([\n                    (positive * dloc - negative * dloc[regions, peak_index, None]) * magnitude[:, None],\n                    (positive * dwidth - negative * dwidth[regions, peak_index, None]) * magnitude[:, None],\n                    -negative * late_distance / spread[:, None]**2 * magnitude[:, None],\n                    -negative * late_distance**2 / spread[:, None]**3 * magnitude[:, None],\n                    -peak * rebound * magnitude[:, None],\n                    positive - negative,\n                ], axis=-1)\n                return kernel, derivatives, spill\n\n            def gain(load, midpoint):\n                activation = expit((midpoint - load) / 0.038)\n                return 0.28 + 0.72 * activation, 0.72 / 0.038 * activation * (1 - activation)\n\n            def model(x, load, route, data, jacobian=False):\n                parameters = center + x[1:].reshape(6, 7) * half_range\n                kernel, derivatives, spill = kinetics(parameters)\n                vascular, slope = gain(load, 0.385 + 0.155 * x[0])\n                drive = np.einsum("nrt,rt->nr", data, kernel)\n                transfer = np.diag(1 - spill)\n                transfer[regions, route] = spill\n                redistributed = drive @ transfer\n                prediction = vascular[:, None] * redistributed\n                if not jacobian:\n                    peak = np.max(np.abs(prediction))\n                    return prediction * min(1, 3.8 / max(peak, 1e-10))\n                temporal_gradient = np.einsum("nrt,rtj->nrj", data, derivatives)\n                temporal_gradient *= vascular[:, None, None] * half_range[None, None, :6]\n                jac = np.zeros((len(data), 6, 43))\n                jac[:, :, 0] = slope[:, None] * redistributed * 0.155\n                regional_jac = jac[:, :, 1:].reshape(len(data), 6, 6, 7)\n                for r in regions:\n                    destination = route[r]\n                    regional_jac[:, r, r, :6] = temporal_gradient[:, r] * (1 - spill[r])\n                    regional_jac[:, destination, r, :6] = temporal_gradient[:, r] * spill[r]\n                    regional_jac[:, r, r, 6] = -vascular * drive[:, r] * half_range[6]\n                    regional_jac[:, destination, r, 6] = -regional_jac[:, r, r, 6]\n                return prediction, jac\n\n            def fit(history, direction, start, robust=False):\n                route = destinations[direction]\n                load = loads[history, :m]\n                inv_scale = 1 / scale\n                cache_x = None\n\n                def evaluate(x):\n                    nonlocal cache_x, residual, derivative\n                    if cache_x is None or not np.array_equal(cache_x, x):\n                        pred, jac = model(x, load, route, response[:m], True)\n                        residual = np.r_[((pred - observed) * inv_scale).ravel(),\n                                         x[1:] * np.tile(prior, 6)]\n                        derivative = np.vstack([\n                            (jac * inv_scale[None, :, None]).reshape(-1, 43),\n                            prior_jac,\n                        ])\n                        cache_x = x.copy()\n\n                residual = derivative = None\n                solution = least_squares(\n                    lambda x: (evaluate(x), residual)[1],\n                    np.clip(start, all_lower, all_upper),\n                    jac=lambda x: (evaluate(x), derivative)[1],\n                    bounds=(all_lower, all_upper), x_scale="jac",\n                    loss="cauchy" if robust else "soft_l1",\n                    f_scale=2.1 if robust else 1.45,\n                    max_nfev=24 if robust else 27, ftol=0.0006,\n                )\n                return solution.x\n\n            prior_jac = np.pad(np.diag(np.tile(prior, 6)), ((0, 0), (1, 0)))\n\n            # Screen the discrete routes with a regularized linear model at\n            # several gain midpoints before fitting the continuous kernel.\n            typical_kernel = kinetics(np.tile(center, (6, 1)))[0]\n            typical_drive = np.einsum("nrt,rt->nr", response[:m], typical_kernel)\n            route_mask = np.eye(6)[destinations].transpose(0, 2, 1)\n            clipped_target = np.clip(observed, -2.8, 2.8)\n            target = (clipped_target / scale).ravel()\n            split_prior = np.r_[np.full(6, 0.69), np.full(6, 0.31)]\n            eye = np.eye(12)\n            fits = []\n            for history in range(6):\n                best = np.full(64, np.inf)\n                starts = np.zeros((64, 43))\n                for midpoint in (0.27, 0.33, 0.39, 0.45, 0.51):\n                    drives = gain(loads[history, :m], midpoint)[0][:, None] * typical_drive\n                    stay = drives[:, None, :] * np.eye(6)[None] / scale[None, :, None]\n                    drain = drives[None, :, None, :] * route_mask[:, None] / scale[None, None, :, None]\n                    design = np.concatenate([np.broadcast_to(stay, drain.shape), drain], axis=-1)\n                    design = design.reshape(64, -1, 12)\n                    strength = 5.0\n                    gram = design.transpose(0, 2, 1) @ design + strength * eye\n                    shifted = target[None] - (design @ split_prior)\n                    screened = 1 / np.sqrt(1 + (shifted / 3.5)**2)\n                    for _ in range(2):\n                        weighted = design.transpose(0, 2, 1) * screened[:, None]\n                        gram = weighted @ design + strength * eye\n                        rhs = (weighted @ shifted[..., None])\n                        offsets = np.linalg.solve(gram, rhs)[..., 0]\n                        error = shifted - (design @ offsets[..., None])[..., 0]\n                        screened = 1 / np.sqrt(1 + (error / 2.0)**2)\n                    objective = np.sum(np.sqrt(1 + (error / 1.6)**2) - 1, axis=1)\n                    objective += strength / (2 * 1.6**2) * np.sum(offsets**2, axis=1)\n                    improve = objective < best\n                    best[improve] = objective[improve]\n                    starts[improve, 0] = (midpoint - 0.385) / 0.155\n                    estimate = split_prior + offsets\n                    magnitude = np.maximum(0.4, estimate[:, :6] + estimate[:, 6:])\n                    starts[improve, 6::7] = ((magnitude - 1) / half_range[5])[improve]\n                    starts[improve, 7::7] = ((estimate[:, 6:] / magnitude - 0.31) / half_range[6])[improve]\n                for direction in np.argsort(best)[:2 if m >= 24 else 1]:\n                    x = fit(history, direction, starts[direction])\n                    fits.append((history, direction, x))\n\n            def fit_score(entry):\n                history, direction, x = entry\n                predicted = model(x, loads[history, :m], destinations[direction], response[:m])\n                error = (predicted - observed) / scale\n                return (np.log1p((error / 2.1)**2).sum() * 2.1**2\n                        + np.sum((x[1:] * np.tile(prior, 6))**2))\n\n            fits.sort(key=fit_score)\n            finalists = []\n            for history, direction, x in fits[:6]:\n                x = fit(history, direction, x, robust=True)\n                entry = (history, direction, x)\n                finalists.append(entry)\n            finalists.sort(key=fit_score)\n            history, direction, x = finalists[0]\n            for r in regions:\n                alternative = direction ^ (1 << int(r))\n                if any(h == history and d == alternative for h, d, _ in finalists):\n                    continue\n                refitted = fit(history, alternative, x, robust=True)\n                finalists.append((history, alternative, refitted))\n\n            scores = np.array([fit_score(entry) for entry in finalists])\n            weights = np.exp(-(scores - scores.min()) / 3.0)\n            weights /= weights.sum()\n            estimates = np.stack([model(x, loads[h], destinations[d], response)[m:]\n                                  for h, d, x in finalists])\n            prediction = np.einsum("i,inr->nr", weights, estimates)\n            return np.clip(prediction, -4, 4)'.rstrip())
p.write_text(s)

# Edit 10
from pathlib import Path
p=Path('model.py')
s=p.read_text()
a=s.index('                floor = max(np.median(eigenvalues)')
b=s.index('\n                def alignment',a)
s=s[:a]+'''                floor = max(np.median(eigenvalues), eigenvalues[-1] * 0.002, 1e-9)
                rank = int(np.clip(np.count_nonzero(eigenvalues > 5 * floor), 6, 13))
                projector = eigenvectors[:, -rank:]
                reliability = available * frame_weight[:, None]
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
                    reliability = available * np.minimum(1, ceiling / np.maximum(level, 1e-10))**2
                    normal = np.einsum("pe,pi,pj->eij", reliability, scores, scores, optimize=True)
                    normal += 1e-6 * np.eye(rank)
                    rhs = np.einsum("pe,pi,pef->eif", reliability, scores, patches, optimize=True)
                    block = np.linalg.solve(normal, rhs).transpose(0, 2, 1)
                projector, singular, _ = np.linalg.svd(block.reshape(-1, rank) @
                                                       np.linalg.cholesky(scores.T @ scores + 1e-8 * np.eye(rank)),
                                                       full_matrices=False)
                trust = singular**2 / (singular**2 + 3 * len(raw) * floor)
                subspace_cost = np.eye(176) - (projector * trust) @ projector.T
''' +s[b:]
a=s.index('                candidates = [minimize')
b=s.index('                scalp_atoms',a)
s=s[:a]+'''                # A grid over the shared displacement exposes alternate peaks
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
''' +s[b:]
s=s.replace('                    component = vectors[:, -1]\n','').replace('gram, weights, iteration):','gram, weights):').replace('gram, weight, index)','gram, weight)').replace('gram, weight, iteration)','gram, weight)')
p.write_text(s)

# Edit 12
from pathlib import Path
p=Path('model.py')
s=p.read_text()
at=s.index('                # Extract coherent residual')
s=s[:at]+'''                def refine_artifacts(fields, amplitude, residual, gram, weights):
                    if not scalp_atoms:
                        return
                    count = len(scalp_atoms)
                    directions = np.zeros((176, count, 27))
                    for j, (scalp, spectral) in enumerate(zip(scalp_atoms, spectral_atoms)):
                        directions[:, j, :16] = np.kron(np.eye(16), spectral[:, None]) * np.linalg.norm(scalp)
                        directions[:, j, 16:] = np.kron(scalp[:, None], np.eye(11))
                    jac = (directions[None] * amplitude[:, None, 6:, None]).reshape(len(raw), 176, -1)
                    pixel_weight = np.repeat(weights, 11, axis=1)
                    jac *= np.sqrt(pixel_weight[..., None])
                    design = np.sqrt(pixel_weight)[..., None] * fields.reshape(176, -1)
                    cross = design.transpose(0, 2, 1) @ jac
                    jac -= design @ np.linalg.solve(gram, cross)
                    jac = jac.reshape(len(raw) * 176, -1)
                    hessian = jac.T @ jac
                    gradient = jac.T @ (residual.reshape(len(raw), 176) * np.sqrt(pixel_weight)).ravel()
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

''' +s[at:]
s=s.replace('                for iteration in range(16):','                search_peaks()\n                for iteration in range(24):')
s=s.replace('                    update_artifacts(fields, amplitude, residual, weight)\n\n                fields = dictionary()', '''                    if iteration in (3, 8, 13, 18, 23):
                        refine_artifacts(fields, amplitude, residual, gram, weight)
                    else:
                        update_artifacts(fields, amplitude, residual, weight)

                fields = dictionary()''')
p.write_text(s)

# Edit 15
from pathlib import Path
p=Path('model.py');s=p.read_text()
a=s.index('                result[epochs] = fitted')
b=s.index('\n        return np.clip(result',a)
s=s[:a]+'''                fitted = fitted.reshape(len(epochs), 10, count)
                recovered = fitted[:, :, :6].copy()
                if count > 6:
                    envelopes = fitted[:, :, 6:].reshape(-1, count - 6)
                    source = recovered.reshape(-1, 6)
                    # Remove residual linear leakage associated with the recovered
                    # interference envelopes, correcting for shared inversion noise.
                    mean_noise = precision * np.median(np.linalg.inv(gram), axis=0)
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
''' + s[b:]
p.write_text(s)

# Edit 19
from pathlib import Path
p=Path('model.py');s=p.read_text()
a=s.index('                curvature_operator =')
b=s.index('                rhs = (gram @ amplitude',a)
s=s[:a]+'''                system = np.zeros((len(epochs), 10, count, 10, count))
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
''' +s[b:]
s=s.replace('precision * np.median(np.linalg.inv(gram), axis=0)','np.median(inversion_noise, axis=0)')
p.write_text(s)

# Edit 23
from pathlib import Path
p=Path('model.py');s=p.read_text()
a=s.index('                fields = dictionary()\n                amplitude, residual, gram = regress(fields, weight)\n                # Mild')
s=s[:a]+'''                # If an interference mode has nearly the exact anatomy of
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
                        normalize = lambda v: v / max(np.linalg.norm(v), 1e-10)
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

''' +s[a:]
p.write_text(s)

# Edit 24
from pathlib import Path
p=Path('model.py');s=p.read_text()
at=s.index('            lag = 25 - 2')
s=s[:at]+'''            left, singular, _ = np.linalg.svd(centered, full_matrices=False)
            correlated = singular.size == 6 and singular[-1] > 0 and singular[0] > 12 * singular[-1]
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

''' +s[at:]
s=s.replace('            initial = np.zeros(43)\n','')
s=s.replace('''                        residual = np.r_[((pred - observed) * inv_scale).ravel(),
                                         x[1:] * np.tile(prior, 6)]
                        derivative = np.vstack([
                            (jac * inv_scale[None, :, None]).reshape(-1, 43),
                            prior_jac,
                        ])''','''                        if correlated and robust:
                            error, jac = spatial_residual(pred, jac)
                        else:
                            error = (pred - observed) * inv_scale
                            jac = jac * inv_scale[None, :, None]
                        residual = np.r_[error.ravel(), x[1:] * np.tile(prior, 6)]
                        derivative = np.vstack([jac.reshape(-1, 43), prior_jac])''')
s=s.replace('loss="cauchy" if robust else "soft_l1",','loss="linear" if correlated and robust else ("cauchy" if robust else "soft_l1"),')
s=s.replace('''            fits.sort(key=fit_score)
            finalists = []
            for history, direction, x in fits[:6]:''','''            fits.sort(key=fit_score)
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
            for history, direction, x in retained:''')
s=s.replace('finalists.sort(key=fit_score)','finalists.sort(key=final_score)')
s=s.replace('scores = np.array([fit_score(entry) for entry in finalists])','scores = np.array([final_score(entry) for entry in finalists])')
s=s.replace('                    gram = design.transpose(0, 2, 1) @ design + strength * eye\n','')
p.write_text(s)

# Edit 30
from pathlib import Path
p=Path('model.py');s=p.read_text()
s=s.replace('                available = observed.sum(axis=-1) >= 7','''                observed_count = observed.sum(axis=-1)
                available = observed_count >= 3
                partial = available & (observed_count < 12)
                coverage = np.where(available, (observed_count - 1) / 11, 0)''')
s=s.replace('np.maximum(observed.sum(-1), 1)','np.maximum(observed_count, 1)')
s=s.replace('                seen = available * frame_weight[:, None]**0.5','                seen = coverage**0.5 * frame_weight[:, None]**0.5')
s=s.replace('                reliability = available * frame_weight[:, None]','                reliability = coverage * frame_weight[:, None]')
s=s.replace('                    reliability = available * np.minimum','                    reliability = coverage * np.minimum')
s=s.replace('                weight = available * frame_weight[:, None]','                weight = coverage * frame_weight[:, None]')
s=s.replace('                    return available * robust * (common / sensor)**2, sensor','                    return coverage * robust * (common / sensor)**2, sensor')
s=s.replace('''                    weight, sensor = robust_weights(residual, 0.0)
                    amplitude, residual, gram = regress(fields, weight)''','''                    if partial.any():
                        prediction = (patches[partial] - residual[partial]) @ contrast.T
                        present = observed[partial]
                        measured = raw[partial]
                        offset = np.sum(np.where(present, measured - prediction, 0), axis=-1)
                        offset /= observed_count[partial]
                        filled = np.where(present, measured - offset[:, None], prediction)
                        patches[partial] = filled @ contrast
                        amplitude, residual, gram = regress(fields, weight)
                    weight, sensor = robust_weights(residual, 0.0)
                    amplitude, residual, gram = regress(fields, weight)''')
s=s.replace('singular[0] > 12 * singular[-1]','singular[0] > 24 * singular[-1]')
s=s.replace('''                # Mild temporal regularization acts most strongly on frames with
                # missing or downweighted sensors and on weakly resolved sources.''','''                # Estimate temporal covariance after subtracting inversion noise.
                # Its precision regularizes frames with weak sensor coverage.''')
s=s.replace('''                        normalize = lambda v: v / max(np.linalg.norm(v), 1e-10)
                        scalp''','''                        def normalize(vector):
                            return vector / max(np.linalg.norm(vector), 1e-10)

                        scalp''')
p.write_text(s)

# Edit 36
from pathlib import Path
p=Path('model.py');s=p.read_text()
a=s.index('                    jac = (directions[None] * amplitude')
b=s.index('                    step = np.linalg.solve(hessian',a)
s=s[:a]+'''                    dimension = count * 27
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
''' + s[b:]
p.write_text(s)
