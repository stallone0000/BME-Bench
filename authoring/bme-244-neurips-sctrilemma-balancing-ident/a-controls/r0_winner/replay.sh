cat > intervene_body <<'PY'
        """Infer clean compositions and refine the decoder's token memory."""
        import numpy as np
        from scipy.optimize import minimize_scalar
        from scipy.special import gammaln, logsumexp

        from . import encode_panel, readout

        n, genes = counts.shape
        blocks = len(standard)
        rows = np.arange(n)
        reference = np.asarray(reference, dtype=np.float64)
        basis = np.asarray(programs, dtype=np.float64).transpose(0, 2, 1)
        log_reference = np.log(reference)
        depth = counts.sum(axis=1)
        zero = counts == 0
        axis = np.asarray(axis, dtype=np.float64)
        standard_pool = (standard.sum(axis=0) + 1.0)
        standard_pool /= standard_pool.sum()
        empty_pool = (empty.sum(axis=0) + 1.0)
        empty_pool /= empty_pool.sum()
        standard_mass = standard + 18.0 * standard_pool + 0.15
        empty_mass = empty + 24.0 * empty_pool + 0.2

        log_capture = np.log(standard_mass / reference.mean(axis=0))
        log_capture -= log_capture.mean(axis=1, keepdims=True)
        ambient = empty_mass / empty_mass.sum(axis=1, keepdims=True)
        capture_offset = np.zeros((blocks, genes))
        ambient_offset = np.zeros((blocks, genes))
        block_matrix = (np.arange(blocks)[:, None] == block).astype(np.float64)

        track_mean = (block_matrix @ track) / block_matrix.sum(axis=1).clip(1)
        track_residual = track - track_mean[block]
        exposure_precision = 1.0 / max(np.mean(track_residual**2) - 0.32**2, 0.45**2)
        exposure_precision = min(exposure_precision, 3.0)
        base_center = np.zeros((n, 6))
        base_center[:, 3] = (
            track + 0.32**2 * exposure_precision * track_mean[block]
        ) / (1.0 + 0.32**2 * exposure_precision)
        base_center[:, 4] = tracer
        base_precision = np.array([1.0, 1.0, 1.0,
                                   0.32**-2 + exposure_precision, 0.045**-2, 0.0])

        # A negative binomial count channel with attenuated and failed probes.
        rates = np.array([1.0, 0.48, 0.19])
        weights = np.array([0.84, 0.065, 0.045, 0.05])
        dispersion = 15.0

        def predict(params, lineage):
            active_basis = basis[lineage]
            logits = log_reference[lineage] + np.einsum(
                'ngk,nk->ng', active_basis, params[:, :3]
            )
            clean = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
            fraction = params[:, 4, None]
            cell_share = (1.0 - fraction) * clean
            ambient_share = fraction * ambient[block]
            mixed = cell_share + ambient_share
            log_mean = (np.log(mixed) + log_capture[block]
                        + params[:, 3, None] * axis + params[:, 5, None])
            return clean, mixed, cell_share, ambient_share, log_mean

        def likelihood(log_mean):
            means = np.exp(log_mean)[None, :, :] * rates[:, None, None]
            log_ratio = np.log1p(means / dispersion)
            log_prob = (
                counts * (log_mean[None] + np.log(rates)[:, None, None]
                          - np.log(dispersion))
                - (counts + dispersion) * log_ratio
            )
            log_prob[:, zero] += 0.0
            log_prob += np.log(weights[:3])[:, None, None]
            failed = np.where(zero, np.log(weights[3]), -np.inf)
            peak = np.maximum(log_prob.max(axis=0), failed)
            working = np.exp(log_prob - peak)
            lost = np.exp(failed - peak)
            total = working.sum(axis=0) + lost
            responsibility = working / total
            score = np.sum(
                responsibility * (counts - means) / (1.0 + means / dispersion), axis=0
            )
            info = np.sum(responsibility * means / (1.0 + means / dispersion), axis=0)
            return peak + np.log(total), score, info, responsibility, lost / total

        def fit(params, lineage, center, precision, steps):
            params = params.copy()
            active_basis = np.broadcast_to(basis[lineage], (n, genes, 3))
            jac = np.ones((n, genes, 6))
            jac[:, :, 3] = axis
            for _ in range(steps):
                clean, mixed, cell_share, ambient_share, log_mean = predict(params, lineage)
                log_prob, score, info, _, _ = likelihood(log_mean)
                average_basis = np.einsum('ng,ngk->nk', clean, active_basis)
                jac[:, :, :3] = (
                    (cell_share / mixed)[:, :, None]
                    * (active_basis - average_basis[:, None, :])
                )
                jac[:, :, 4] = (ambient[block] - clean) / mixed
                gradient = np.einsum('ngk,ng->nk', jac, score)
                gradient -= precision * (params - center)
                curvature = jac.transpose(0, 2, 1) @ (info[:, :, None] * jac)
                diag = np.arange(6)
                curvature[:, diag, diag] += precision + 0.15
                delta = np.linalg.solve(curvature, gradient[:, :, None])[:, :, 0]
                step_limit = np.maximum(1.0, np.max(
                    np.abs(delta) / np.array([0.65, 0.65, 0.65, 0.5, 0.085, 0.60]),
                    axis=1, keepdims=True,
                ))
                params += 0.85 * delta / step_limit
                params[:, :3] = np.clip(params[:, :3], -2.3, 2.3)
                params[:, 3] = np.clip(params[:, 3], track - 1.8, track + 1.8)
                params[:, 4] = np.clip(params[:, 4], 0.001, 0.74)
            log_prob = likelihood(predict(params, lineage)[-1])[0]
            objective = log_prob.sum(axis=1) - 0.5 * (
                precision * (params - center)**2
            ).sum(axis=1)
            return params, objective, curvature

        candidates = np.empty((n, len(reference), 6))
        objectives = np.empty((n, len(reference)))
        for lineage in range(len(reference)):
            start = base_center.copy()
            log_mean = predict(start, lineage)[-1]
            start[:, 5] = np.log(depth / 0.87) - logsumexp(log_mean, axis=1)
            candidates[:, lineage], objectives[:, lineage], _ = fit(
                start, lineage, base_center, base_precision, 10
            )
        top = np.argsort(objectives, axis=1)[:, -2:][:, ::-1].copy()
        best = top[:, 0].copy()
        params = candidates[rows, best].copy()

        def calibrate(params, lineage, adjust_controls):
            nonlocal dispersion, weights, log_capture, ambient
            clean, mixed, cell_share, ambient_share, log_mean = predict(params, lineage)
            _, score, info, membership, failed = likelihood(log_mean)
            mixture_count = np.r_[membership.sum(axis=(1, 2)), failed.sum()]
            weights = (mixture_count + np.array([30., 3., 2., 2.]))
            weights /= weights.sum()

            # Estimate count dispersion from posterior probe assignments.
            obs = counts[::3]
            assigned = membership[:, ::3]
            mean = rates[:, None, None] * np.exp(log_mean[::3])

            def dispersion_loss(log_size):
                size = np.exp(log_size)
                terms = gammaln(obs + size) - gammaln(size)
                terms = terms - (obs + size) * np.log1p(mean / size)
                terms -= obs * log_size
                return -(assigned * terms).sum()

            dispersion = np.exp(minimize_scalar(
                dispersion_loss, bounds=(np.log(2.0), np.log(1000.0)),
                method='bounded', options={'xatol': 0.075}
            ).x)
            if adjust_controls:
                # The independent controls act as precision-weighted priors.
                block_score = block_matrix @ score
                block_info = block_matrix @ info
                capture_step = (block_score - standard_mass * capture_offset) / (
                    block_info + standard_mass + 10.0
                )
                capture_step -= capture_step.mean(axis=1, keepdims=True)
                capture_step = np.clip(capture_step, -0.12, 0.12)
                capture_offset[:] += 0.55 * capture_step
                log_capture += 0.55 * capture_step
                ambient_responsibility = ambient_share / mixed
                weighted_score = score * ambient_responsibility
                ambient_gradient = block_matrix @ weighted_score
                ambient_gradient -= ambient * ambient_gradient.sum(axis=1, keepdims=True)
                ambient_step = (ambient_gradient - empty_mass * ambient_offset) / (
                    block_matrix @ (info * ambient_responsibility**2) + empty_mass + 12.0
                )
                ambient_step -= (ambient * ambient_step).sum(axis=1, keepdims=True)
                ambient_step = np.clip(ambient_step, -0.12, 0.12)
                ambient_offset[:] += 0.5 * ambient_step
                ambient *= np.exp(0.5 * ambient_step)
                ambient /= ambient.sum(axis=1, keepdims=True)

        calibrate(params, best, False)
        for rank in range(2):
            lineage = top[:, rank]
            candidates[rows, lineage], objectives[rows, lineage], _ = fit(
                candidates[rows, lineage], lineage, base_center, base_precision, 8
            )
        order = np.argsort(objectives[rows[:, None], top], axis=1)[:, ::-1]
        top = np.take_along_axis(top, order, axis=1)
        best = top[:, 0]
        params, _, curvature = fit(
            candidates[rows, best], best, base_center, base_precision, 4
        )
        for _ in range(3):
            calibrate(params, best, True)
            params, _, curvature = fit(params, best, base_center, base_precision, 5)

        # Estimate activity means with partial pooling across paired samples.
        # Separate condition terms allow lineage-specific biological responses.
        donor = block // 4
        condition = (block % 4) // 2
        donor_count = (blocks + 3) // 4
        line_count = len(reference)
        groups = (
            (best, line_count, 2.0),
            (donor, donor_count, 5.0),
            (condition + 2 * best, 2 * line_count, 5.0),
            (best + line_count * donor, line_count * donor_count, 8.0),
            (condition + 2 * donor, 2 * donor_count, 12.0),
            (condition + 2 * (best + line_count * donor),
             2 * line_count * donor_count, 8.0),
        )
        effects = [np.zeros((size, 3)) for _, size, _ in groups]
        fitted_mean = np.zeros((n, 3))
        activities = params[:, :3]
        uncertainty = np.diagonal(np.linalg.inv(curvature), axis1=1, axis2=2)[:, :3]
        reliability = 1.0 / (1.0 + 2.0 * uncertainty)
        for _ in range(5):
            for effect, (group, size, shrinkage) in zip(effects, groups):
                fitted_mean -= effect[group]
                for k in range(3):
                    w = reliability[:, k]
                    mass = np.bincount(group, weights=w, minlength=size)
                    totals = np.bincount(
                        group, weights=w * (activities[:, k] - fitted_mean[:, k]),
                        minlength=size
                    )
                    effect[:, k] = totals / (mass + shrinkage)
                fitted_mean += effect[group]
        observed_variance = np.mean((activities - fitted_mean)**2, axis=0)
        within_variance = np.clip(observed_variance - 0.45 * uncertainty.mean(axis=0),
                                  0.19, 1.2)
        precision = base_precision.copy()
        precision[:3] = 0.8 / within_variance
        center = base_center.copy()
        center[:, :3] = fitted_mean

        params, best_score, _ = fit(params, best, center, precision, 10)
        other = top[:, 1]
        alt_center = base_center.copy()
        alt_center[:, :3] = effects[0][other] + effects[1][donor] + (
            effects[2][condition + 2 * other]
        ) + effects[3][other + line_count * donor] + effects[4][condition + 2 * donor]
        alternatives, alt_score, _ = fit(
            candidates[rows, other], other, alt_center, precision, 10
        )
        # Use softly estimated local lineage frequencies in ambiguous cells.
        local_group = donor * 2 + condition
        local_counts = np.zeros((donor_count * 2, line_count))
        np.add.at(local_counts, (local_group, best), 1)
        global_counts = np.bincount(best, minlength=line_count) + 2
        local_counts += 10.0 * global_counts / global_counts.sum() + 0.5
        log_odds = best_score - alt_score + np.log(
            local_counts[local_group, best] / local_counts[local_group, other]
        )
        probability = 1.0 / (1.0 + np.exp(-np.clip(log_odds / 1.45, -40, 40)))
        clean = predict(params, best)[0]
        alternate_clean = predict(alternatives, other)[0]
        fractions = (probability[:, None] * clean
                     + (1.0 - probability[:, None]) * alternate_clean).astype(np.float32)

        # Fit decoder detail while preserving the encoder's mean over tokens.
        increments = []
        with torch.inference_mode(False), torch.enable_grad():
            for target in torch.from_numpy(fractions.copy()).split(192):
                with torch.no_grad():
                    memory = encode_panel(self, target)
                    gene_ids = torch.arange(genes).expand(len(target), -1)
                    embeddings = self._build_gene_embeddings({}, gene_ids)
                    target_sqrt = target.sqrt()
                    target_log = torch.log1p(10000.0 * target)
                delta = torch.zeros_like(memory, requires_grad=True)
                first_moment = torch.zeros_like(delta)
                second_moment = torch.zeros_like(delta)
                for step in range(1, 15):
                    decoded = self.decode(memory + delta, embeddings, None,
                                          gene_indices=gene_ids)[0]
                    squared_root_error = (decoded.sqrt() - target_sqrt).square().sum(1)
                    log_error = (torch.log1p(10000.0 * decoded) - target_log).square().mean(1)
                    loss = (squared_root_error + 0.22 * log_error).sum()
                    gradient, = torch.autograd.grad(loss, delta)
                    with torch.no_grad():
                        gradient -= gradient.mean(dim=1, keepdim=True)
                        first_moment.lerp_(gradient, 0.15)
                        second_moment.lerp_(gradient.square(), 0.04)
                        direction = first_moment / (second_moment.sqrt() + 1e-8)
                        rate = 0.038 * (1.0 - 0.60 * (step - 1) / 13.0)
                        rate *= np.sqrt(1.0 - 0.96**step) / (1.0 - 0.85**step)
                        delta.sub_(rate * direction)
                        delta.sub_(delta.mean(dim=1, keepdim=True))
                        rms = delta.square().mean(dim=(1, 2), keepdim=True).sqrt()
                        delta.mul_(0.249 / rms.clamp_min(0.249))
                increments.append(delta.detach().numpy())
        return fractions, np.concatenate(increments, axis=0)
PY
sed -i '/        """Return (denoised fractions, posterior token increments)."""/,$d' panel/vae.py
cat intervene_body >> panel/vae.py

sed -i 's/active_basis = basis\[lineage\]/active_basis = np.broadcast_to(basis[lineage], (n, genes, 3))/; /log_prob\[:, zero\] += 0.0/d' panel/vae.py
python3 - <<'PY'
from pathlib import Path
p=Path('panel/vae.py')
s=p.read_text().replace('        import numpy as np\n        from scipy.optimize', '        from copy import copy\n\n        import numpy as np\n        from scipy.optimize')
s=s.replace('        increments = []\n', '        encoder = copy(self)\n        increments = []\n').replace('memory = encode_panel(self, target)','memory = encode_panel(encoder, target)')
s=s.replace('clean, mixed, cell_share, ambient_share, log_mean = predict(params, lineage)\n                log_prob, score, info, _, _', 'clean, mixed, cell_share, _, log_mean = predict(params, lineage)\n                _, score, info, _, _')
s=s.replace('clean, mixed, cell_share, ambient_share, log_mean = predict(params, lineage)\n            _, score', '_, mixed, _, ambient_share, log_mean = predict(params, lineage)\n            _, score')
start=s.index('        # Use softly estimated local lineage frequencies')
end=s.index('        clean = predict(params, best)[0]', start)
s=s[:start]+'''        # Update local lineage frequencies with soft assignments and pool sparse
        # sublibraries toward the paired sample and the wider cohort.
        local_group = donor * 2 + condition
        log_evidence = (best_score - alt_score) / 1.35
        probability = 1.0 / (1.0 + np.exp(-np.clip(log_evidence, -40, 40)))
        for _ in range(4):
            block_counts = np.zeros((blocks, line_count))
            sample_counts = np.zeros((donor_count * 2, line_count))
            np.add.at(block_counts, (block, best), probability)
            np.add.at(block_counts, (block, other), 1.0 - probability)
            np.add.at(sample_counts, (local_group, best), probability)
            np.add.at(sample_counts, (local_group, other), 1.0 - probability)
            global_counts = block_counts.sum(axis=0) + 2.0
            sample_counts += 12.0 * global_counts / global_counts.sum() + 0.5
            sample_counts /= sample_counts.sum(axis=1, keepdims=True)
            block_counts += 12.0 * sample_counts[np.arange(blocks) // 2] + 0.5
            # Leave each cell's assignments out of its own frequency estimate.
            log_prior = np.log(
                (block_counts[block, best] - probability)
                / (block_counts[block, other] - (1.0 - probability))
            )
            probability = 1.0 / (1.0 + np.exp(-np.clip(log_evidence + log_prior, -40, 40)))
'''+s[end:]
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('panel/vae.py')
s=p.read_text()
start=s.index('        center = base_center.copy()\n        center[:, :3] = fitted_mean')
end=s.index('        # Fit decoder detail',start)
s=s[:start]+'''        candidates[rows, best] = params
        clean_candidates = np.empty((n, line_count, genes), dtype=np.float32)
        for lineage in range(line_count):
            donor_lineage = lineage + line_count * donor
            center = base_center.copy()
            center[:, :3] = (
                effects[0][lineage] + effects[1][donor]
                + effects[2][condition + 2 * lineage] + effects[3][donor_lineage]
                + effects[4][condition + 2 * donor]
                + effects[5][condition + 2 * donor_lineage]
            )
            estimated, objectives[:, lineage], _ = fit(
                candidates[:, lineage], lineage, center, precision, 10
            )
            clean_candidates[:, lineage] = predict(estimated, lineage)[0]

        # Update local lineage frequencies with soft assignments and pool sparse
        # sublibraries toward the paired sample and the wider cohort.
        sample_matrix = (
            np.arange(donor_count * 2)[:, None] == (donor * 2 + condition)
        ).astype(np.float64)
        log_evidence = objectives / 1.35
        probability = np.exp(log_evidence - logsumexp(log_evidence, axis=1, keepdims=True))
        block_samples = np.arange(blocks) // 2
        for _ in range(4):
            block_counts = block_matrix @ probability
            sample_counts = sample_matrix @ probability
            global_counts = block_counts.sum(axis=0) + 2.0
            sample_counts += 12.0 * global_counts / global_counts.sum() + 0.5
            sample_counts /= sample_counts.sum(axis=1, keepdims=True)
            block_counts += 12.0 * sample_counts[block_samples] + 0.5
            # Leave each cell's assignments out of its own frequency estimate.
            log_prior = np.log(block_counts[block] - probability)
            posterior = log_evidence + log_prior
            probability = np.exp(posterior - logsumexp(posterior, axis=1, keepdims=True))
        fractions = np.einsum('nl,nlg->ng', probability, clean_candidates).astype(np.float32)

'''+s[end:]
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('panel/vae.py')
s=p.read_text().replace('        from . import encode_panel, readout','        from . import encode_panel')
start=s.index('        # Fit decoder detail')
s=s[:start]+'''        # The encoder records transient state on its module instance.
        encoder = copy(self)
        # Match posterior expected square roots and log abundances in the two
        # scales used to evaluate expression and paired contrasts.
        target_sqrt = np.einsum(
            'nl,nlg->ng', probability, np.sqrt(clean_candidates)
        ).astype(np.float32)
        target_log = np.einsum(
            'nl,nlg->ng', probability, np.log1p(10000.0 * clean_candidates)
        ).astype(np.float32)
        increments = []
        with torch.inference_mode(False), torch.enable_grad():
            for start in range(0, n, 192):
                batch = slice(start, start + 192)
                root_target = torch.from_numpy(target_sqrt[batch])
                log_target = torch.from_numpy(target_log[batch])
                with torch.no_grad():
                    memory = encode_panel(encoder, fractions[batch])
                    gene_ids = torch.arange(genes).expand(len(memory), -1)
                    embeddings = self._build_gene_embeddings({}, gene_ids)
                delta = torch.zeros_like(memory, requires_grad=True)
                first_moment = torch.zeros_like(delta)
                second_moment = torch.zeros_like(delta)
                best_delta = torch.zeros_like(delta)
                best_loss = torch.full((len(memory),), torch.inf)
                for step in range(1, 15):
                    decoded = self.decode(memory + delta, embeddings, None,
                                          gene_indices=gene_ids)[0]
                    root_error = (decoded.sqrt() - root_target).square().sum(1)
                    log_error = (torch.log1p(10000.0 * decoded) - log_target).square().mean(1)
                    loss = root_error + 0.22 * log_error
                    gradient, = torch.autograd.grad(loss.sum(), delta)
                    with torch.no_grad():
                        improved = loss < best_loss
                        best_delta[improved] = delta[improved]
                        best_loss[improved] = loss[improved]
                        gradient -= gradient.mean(dim=1, keepdim=True)
                        first_moment.lerp_(gradient, 0.15)
                        second_moment.lerp_(gradient.square(), 0.04)
                        direction = first_moment / (second_moment.sqrt() + 1e-8)
                        rate = 0.038 * (1.0 - 0.60 * (step - 1) / 13.0)
                        rate *= np.sqrt(1.0 - 0.96**step) / (1.0 - 0.85**step)
                        delta.sub_(rate * direction)
                        delta.sub_(delta.mean(dim=1, keepdim=True))
                        rms = delta.square().mean(dim=(1, 2), keepdim=True).sqrt()
                        delta.mul_(0.249 / rms.clamp_min(0.249))
                increments.append(best_delta.numpy())
        return fractions, np.concatenate(increments, axis=0)
'''
p.write_text(s)
PY
