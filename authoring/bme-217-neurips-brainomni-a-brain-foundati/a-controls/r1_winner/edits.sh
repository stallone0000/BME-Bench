cp spatial.py /tmp/spatial.orig; cp codec.py /tmp/codec.orig
cat > /tmp/recover_method <<'PY'
    def recover(self, p):
        """Fit the switched acquisition model to the delivered samples."""
        import numpy as np
        from scipy.fft import dct, idct
        from scipy.sparse.linalg import LinearOperator, cg

        samples = p["x"].shape[1]
        connected = p["valid"].any(axis=1)
        field = p["L"][connected]
        if samples % 16 or not np.any(field):
            return np.zeros((16, samples), dtype=np.float64)

        x = p["x"][connected]
        kinds = p["kind"][connected]
        groups = [np.flatnonzero(kinds == kind) for kind in np.unique(kinds)]
        mask = p["valid"][connected]
        sigma2 = p["sigma"][connected, None] ** 2
        tap = p["tap"][connected, None]
        lag = p["lag"][connected]
        blocks = samples // 16
        root = np.sqrt(p["psd"])
        coefficients = np.zeros_like(root)
        width = coefficients.size
        channels = len(x)
        times = np.arange(samples)
        delayed = np.maximum(times - lag[:, None], 0)
        rows = np.arange(channels)[:, None]
        precision = np.array([1 / .16**2, 1 / .085**2])

        def memory(current):
            instant = field @ current
            return (1 - tap) * instant + tap * instant[rows, delayed]

        def memory_adjoint(value):
            adjoint = (1 - tap) * value
            for delay in np.unique(lag):
                take = np.flatnonzero(lag == delay)
                shifted = tap[take] * value[take]
                adjoint[take, :samples - delay] += shifted[:, delay:]
                adjoint[take, 0] += shifted[:, :delay].sum(axis=1)
            return field.T @ adjoint

        def references(value, coupling, weight):
            result = np.empty_like(value)
            for group in groups:
                wc = weight[group] * coupling[group]
                power = (wc * coupling[group]).sum(axis=0)
                result[group] = (wc * value[group]).sum(axis=0) / np.maximum(power, 1e-20)
            return result

        def regressors(prediction, reference, weight):
            design = np.stack((prediction, reference), axis=-1)
            design_blocks = design.reshape(channels, blocks, 16, 2)
            weighted = (design * weight[..., None]).reshape(channels, blocks, 16, 2)
            normal = np.einsum("cbti,cbtj->bcij", weighted, design_blocks)
            rhs = np.einsum("cbti,cbt->bci", weighted,
                            (x - prediction - reference).reshape(channels, blocks, 16))
            return design, normal, rhs

        def calibration_inverse(normal):
            inverse = np.linalg.inv(normal + np.diag(precision))
            constraints = [(group, np.linalg.inv(inverse[..., group, :, :].sum(axis=-3)))
                           for group in groups]
            return inverse, constraints

        def constrain(vector, inverse, constraints):
            value = (inverse @ vector[..., None])[..., 0]
            for group, correction in constraints:
                multiplier = correction @ value[..., group, :].sum(axis=-2)[..., None]
                value[..., group, :] -= (inverse[..., group, :, :] @ multiplier[..., None, :, :])[..., 0]
            return value

        def segment(normal, rhs, choose_count):
            normal_prefix = np.concatenate((np.zeros_like(normal[:1]), normal.cumsum(axis=0)))
            rhs_prefix = np.concatenate((np.zeros_like(rhs[:1]), rhs.cumsum(axis=0)))
            begins, ends = np.where(np.arange(blocks + 1)[None, :] -
                                    np.arange(blocks + 1)[:, None] >= 6)
            interval_normal = normal_prefix[ends] - normal_prefix[begins]
            interval_rhs = rhs_prefix[ends] - rhs_prefix[begins]
            fits = constrain(interval_rhs, *calibration_inverse(interval_normal))
            scores = np.full((blocks + 1, blocks + 1), -np.inf)
            scores[begins, ends] = np.einsum("eci,eci->e", fits, interval_rhs)
            best = np.full((5, blocks + 1), -np.inf)
            previous = np.zeros((5, blocks + 1), dtype=np.int64)
            best[0, 0] = 0
            for count in range(1, 5):
                choices = best[count - 1, :, None] + scores
                previous[count] = choices.argmax(axis=0)
                best[count] = choices.max(axis=0)
            count = 3
            if choose_count and best[4, blocks] - best[3, blocks] > 2.7 * channels:
                count = 4
            intervals = [blocks]
            while count:
                intervals.append(previous[count, intervals[-1]])
                count -= 1
            boundaries = np.array(intervals[::-1])
            selected = (boundaries[:-1, None] == begins) & (boundaries[1:, None] == ends)
            return boundaries, fits[selected.any(axis=0)]

        def expand(calibration, boundaries):
            return np.repeat(calibration, np.diff(boundaries) * 16, axis=0).transpose(1, 0, 2)

        # The mean time-domain information gives a frequency-domain preconditioner.
        # The phase of each delayed tap is retained when forming the field Gram matrix.
        omega = np.pi * np.arange(samples) / samples
        transfer = (1 - tap) + tap * np.exp(-1j * lag[:, None] * omega)
        transfer = transfer.T[:, :, None] * field
        identity = np.eye(16)

        def source_inverse(g, a, weight):
            gw = g * weight
            information = np.diag((gw * g).mean(axis=1))
            for group in groups:
                mixed = gw[group] * a[group]
                total = np.maximum((weight[group] * a[group] ** 2).sum(axis=0), 1e-20)
                mixed = mixed / np.sqrt(total * samples)
                information[np.ix_(group, group)] -= mixed @ mixed.T
            weighted = information @ transfer
            gram = (transfer.conj().transpose(0, 2, 1) @ weighted).real
            scale = root.T
            return np.linalg.inv(identity + gram * scale[:, None, :] * scale[:, :, None])

        def solve(g, a, weight, reference, design=None, normal=None):
            nonlocal coefficients
            inverse = source_inverse(g, a, weight)
            joint = design is not None

            def remove_ref(value):
                return weight * (value - a * references(value, a, weight))

            if joint:
                cal_inverse = calibration_inverse(normal)
                starts = boundaries[:-1] * 16

                def cal_adjoint(value):
                    return np.add.reduceat(design * value[..., None], starts, axis=1).transpose(1, 0, 2)

            def operator(vector):
                variable = vector[:width].reshape(root.shape)
                predicted = g * memory(idct(root * variable, norm="ortho"))
                if joint:
                    change = vector[width:].reshape(calibration.shape)
                    predicted += np.sum(expand(change, boundaries) * design, axis=-1)
                residual = remove_ref(predicted)
                output = variable + root * dct(memory_adjoint(g * residual), norm="ortho")
                if joint:
                    return np.concatenate((output.ravel(), (cal_adjoint(residual) + precision * change).ravel()))
                return output.ravel()

            def precondition(vector):
                value = vector[:width].reshape(root.shape).T
                result = (inverse @ value[..., None])[..., 0].T.ravel()
                if joint:
                    step = constrain(vector[width:].reshape(calibration.shape), *cal_inverse)
                    return np.concatenate((result, step.ravel()))
                return result

            residual = remove_ref(x - g * prediction)
            target = (root * dct(memory_adjoint(g * residual), norm="ortho") - coefficients).ravel()
            if joint:
                target = np.concatenate((target, (cal_adjoint(residual) - precision * calibration).ravel()))
            shape = (target.size, target.size)
            solution, _ = cg(LinearOperator(shape, matvec=operator, dtype=np.float64), target,
                             M=LinearOperator(shape, matvec=precondition, dtype=np.float64),
                             rtol=4e-5 if joint else 1e-5, maxiter=90 if joint else 65)
            coefficients += solution[:width].reshape(root.shape)
            if joint:
                return solution[width:].reshape(calibration.shape)

        def weights(residual, floor):
            power = np.mean(residual.reshape(channels, blocks, 16) ** 2, axis=-1)
            background = sigma2 + floor**2
            # Retain the nominal precision for blocks consistent with background noise.
            excess = np.maximum(power - 2.0 * background, 0)
            variance = background + excess
            return mask / np.repeat(variance, 16, axis=1)

        prediction = memory(idct(root * coefficients, norm="ortho"))
        g = a = np.ones_like(x)
        weight = mask / (.8**2 + sigma2)
        if blocks < 18:
            solve(g, a, weight, x)
            return np.clip(idct(root * coefficients, norm="ortho"), -10, 10)

        for floor in (.7, .43, .30):
            solve(g, a, weight, x)
            prediction = memory(idct(root * coefficients, norm="ortho"))
            reference = references(x - g * prediction, a, weight)
            weight = weights(x - g * prediction - a * reference, floor)

        for iteration, floor in enumerate((.35, .25, .18, .13, .095, .07, .05, .035, .02, .01, 0., 0., 0.)):
            reference = references(x - g * prediction, a, weight)
            design, normal, rhs = regressors(prediction, reference, weight)
            if iteration in (0, 1, 3, 5):
                candidates, fitted = segment(normal, rhs, True)
                if iteration == 0 or not np.array_equal(boundaries, candidates):
                    boundaries, calibration = candidates, fitted
                    gains = 1 + expand(calibration, boundaries)
                    g, a = gains[..., 0], gains[..., 1]
                    reference = references(x - g * prediction, a, weight)
                    design, normal, _ = regressors(prediction, reference, weight)

            normal = np.add.reduceat(normal, boundaries[:-1], axis=0)
            change = solve(g, a, weight, reference, design, normal)
            calibration += change
            gains = 1 + expand(calibration, boundaries)
            g, a = gains[..., 0], gains[..., 1]
            prediction = memory(idct(root * coefficients, norm="ortho"))
            reference = references(x - g * prediction, a, weight)
            weight = weights(x - g * prediction - a * reference, floor)

        solve(g, a, weight, reference)
        return np.clip(idct(root * coefficients, norm="ortho"), -10, 10)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('spatial.py')
s=p.read_text()
a=s.index('    def recover')
b=s.index('    # END EDIT',a)
p.write_text(s[:a]+Path('/tmp/recover_method').read_text()+s[b:])
PY
cat > /tmp/pack_method <<'PY'
    def pack(self, p, z):
        """Allocate optional stages and optimize the receiver's decoded fields."""
        import numpy as np
        from scipy.fft import irfft, rfft

        sources, samples = z.shape
        packets = samples // 8
        budget = min(int(p["budget"]), 2 * sources * packets)
        field = p["L"]
        pair = p["pairs"]
        difference = field[pair[:, 0]] - field[pair[:, 1]]
        length = np.linalg.norm(difference, axis=1, keepdims=True)
        difference = difference / np.where(length > 0, length, 1)
        start = int(p["start"])
        section = slice(start, min(start + 128, samples))

        # Enumerate the decoder's actual float32 sums, in bit-word order.
        alphabets = []
        for depth in range(3):
            alphabet = np.zeros(2 ** (depth + 2), dtype=np.float32)
            for stage, gain in enumerate((1.6, .8, .4, .2)[:depth + 2]):
                signs = 2 * ((np.arange(alphabet.size) >> stage) & 1) - 1
                alphabet += signs * np.float32(gain)
            alphabets.append(alphabet.astype(np.float64))
        levels = np.concatenate(alphabets)
        offsets = np.array([0, 4, 12, 28])
        bits = np.concatenate([np.arange(len(a)) for a in alphabets])

        def allocate(cost, capacity):
            first = cost[..., 0] - cost[..., 1]
            second = cost[..., 1] - cost[..., 2]
            coupled = second > first
            average = (first + second) * .5
            benefits = np.stack((np.where(coupled, average, first),
                                 np.where(coupled, average, second)), axis=-1)
            flat = benefits.ravel()
            order = np.argsort(-flat, kind="stable")[:capacity]
            chosen = np.zeros(flat.size, dtype=bool)
            chosen[order[flat[order] > 0]] = True
            chosen = chosen.reshape(benefits.shape)
            return chosen.sum(axis=-1)

        nearest = np.stack([offset + np.abs(z[..., None] - alphabet).argmin(axis=-1)
                            for offset, alphabet in zip(offsets, alphabets)], axis=-1)
        energy = (field**2).sum(axis=0)
        importance = np.maximum(energy[:, None], 1e-12) * np.ones_like(z)
        importance[:, section] += 9 * (difference**2).sum(axis=0)[:, None]
        costs = ((levels[nearest] - z[..., None]) ** 2 * importance[..., None])
        depth = allocate(costs.reshape(sources, packets, 8, 3).sum(axis=2), budget)
        codes = np.take_along_axis(nearest, depth.repeat(8, axis=1)[..., None], axis=-1)[..., 0]

        if np.any(field):
            q = levels[codes]
            field_error = field @ (q - z)
            diff_error = difference @ (q - z)[:, section]
            window = torch.hamming_window(samples, periodic=True, dtype=torch.float32).numpy()
            target_field = field @ z
            target_magnitude = np.abs(rfft(target_field * window, norm="ortho"))
            generator = np.random.default_rng(2201)
            diff_weight = 24.
            spectral_weight = 1.2
            fft_scale = samples / target_magnitude.shape[-1]
            spectral_gradient = np.zeros_like(z)
            spectral_curvature = np.zeros_like(z)
            spectral_anchor = q.copy()

            def update_spectrum(strength):
                nonlocal spectral_gradient, spectral_curvature, spectral_anchor
                transform = rfft((target_field + field_error) * window, norm="ortho")
                magnitude = np.abs(transform)
                delta = magnitude - target_magnitude
                derivative = delta / np.sqrt(delta**2 + .045**2)
                derivative = derivative * transform / np.maximum(magnitude, 1e-12)
                derivative[:, 1:-1] *= .5
                gradient = irfft(derivative, n=samples, norm="ortho") * window
                spectral_gradient = strength * fft_scale * (field.T @ gradient)
                spectral_curvature = strength * 3.2 * energy[:, None] * window**2
                spectral_anchor = q.copy()

            def choices(source):
                delta = levels[:, None] - q[source]
                sensor = field[:, source]
                error = field_error[None, :, :] + delta[:, None, :] * sensor[None, :, None]
                loss = np.abs(error).sum(axis=1)
                diff_delta = delta[:, section]
                error = diff_error[None, :, :] + diff_delta[:, None, :] * difference[None, :, source, None]
                loss[:, section] += diff_weight * np.abs(error).sum(axis=1)
                base = q[source] - spectral_anchor[source]
                loss += delta * (spectral_gradient[source] +
                                 spectral_curvature[source] * (base + .5 * delta))
                index = np.stack([a + loss[a:b].argmin(axis=0)
                                  for a, b in zip(offsets[:-1], offsets[1:])], axis=-1)
                cost = loss[index, np.arange(samples)[:, None]]
                return index, cost.reshape(packets, 8, 3).sum(axis=1)

            def apply(source, index, new_depth):
                new_codes = index[np.arange(samples), new_depth.repeat(8)]
                new = levels[new_codes]
                delta = new - q[source]
                field_error[:] += field[:, source, None] * delta
                diff_error[:] += difference[:, source, None] * delta[section]
                q[source] = new
                codes[source] = new_codes
                depth[source] = new_depth

            for sweep in range(22):
                order = generator.permutation(sources)
                spare = budget - depth.sum()
                for step in range(0, sources, 2):
                    if step % 4 == 0 and sweep >= 3:
                        update_spectrum(spectral_weight)
                    first, second = order[step:step + 2]
                    index, cost = choices(first)
                    _, other_cost = choices(second)
                    capacity = depth[first].sum() + depth[second].sum() + spare
                    proposed = allocate(np.stack((cost, other_cost)), capacity)
                    apply(first, index, proposed[0])
                    other_index, other_cost = choices(second)
                    new_depth = allocate(other_cost, capacity - depth[first].sum())
                    apply(second, other_index, new_depth)
                    spare = capacity - depth[first].sum() - depth[second].sum()

        words = np.empty((sources, packets, 4), dtype=np.int64)
        signs = bits[codes].reshape(sources, packets, 8)
        positions = 1 << np.arange(8)
        for stage in range(4):
            byte = (((signs >> stage) & 1) * positions).sum(axis=-1)
            words[..., stage] = np.where(depth >= stage - 1, byte, -1)
        return words
PY
python3 - <<'PY'
from pathlib import Path
p=Path('codec.py')
s=p.read_text()
a=s.index('    def pack')
b=s.index('    # END EDIT',a)
p.write_text(s[:a]+Path('/tmp/pack_method').read_text()+s[b:])
PY
python3 - <<'PY'
from pathlib import Path
p=Path('codec.py')
s=p.read_text().replace('diff_weight = 24.','diff_weight = 32.').replace('spectral_weight = 1.2','spectral_weight = 1.35')
s=s.replace('            def choices(source):','''            def choices(source):''')
mark='            for sweep in range(22):'
s=s.replace(mark,'''            # Joint moves can reduce the differential residual when either
            # individual source move would increase it.
            sorted_codes = np.full((3, 16), -1, dtype=np.int64)
            for d, alphabet in enumerate(alphabets):
                sorted_codes[d, :len(alphabet)] = offsets[d] + np.argsort(alphabet)
            ranks = np.empty(levels.size, dtype=np.int64)
            for d in range(3):
                count = 1 << (d + 2)
                ranks[sorted_codes[d, :count]] = np.arange(count)
            displacements = np.array([0, -1, 1])
            interval_samples = np.arange(samples)[section]
            interval_index = np.arange(len(interval_samples))

            def local_codes(source):
                d = depth[source, interval_samples // 8]
                rank = ranks[codes[source, section]]
                candidate = np.clip(rank + displacements[:, None], 0, (4 << d) - 1)
                return sorted_codes[d, candidate]

            best_codes = codes.copy()
            best_depth = depth.copy()
            best_score = np.inf

            def record_candidate():
                nonlocal best_score, best_codes, best_depth, spectral_weight
                spectral_error = np.mean(np.abs(np.abs(rfft(
                    (target_field + field_error) * window, norm="ortho")) - target_magnitude))
                spatial_error = np.mean(np.abs(field_error))
                differential_error = np.mean(np.abs(diff_error))
                scores = np.array([spatial_error / .178, spectral_error / .102,
                                   differential_error / .049])
                score = scores.sum() + 4 * np.maximum(scores - .91, 0).dot(np.maximum(scores - .91, 0))
                if score < best_score:
                    best_score, best_codes, best_depth = score, codes.copy(), depth.copy()
                spectral_weight = np.clip(1.35 + 14 * (spectral_error - .085)
                                          - 5 * max(spatial_error - .158, 0), 1.0, 3.8)

            for sweep in range(20):''')
mark='        words = np.empty'
new='''                if sweep >= 3:
                    record_candidate()

            for sweep in range(12):
                if sweep % 2 == 0:
                    update_spectrum(spectral_weight)
                order = generator.permutation(sources)
                for first, second in order.reshape(-1, 2):
                    left = local_codes(first)
                    right = local_codes(second)
                    left_delta = levels[left] - q[first, section]
                    right_delta = levels[right] - q[second, section]
                    error = (field_error[None, None, :, section]
                             + field[None, None, :, first, None] * left_delta[:, None, None, :]
                             + field[None, None, :, second, None] * right_delta[None, :, None, :])
                    loss = np.abs(error).sum(axis=2)
                    error = (diff_error[None, None, :, :]
                             + difference[None, None, :, first, None] * left_delta[:, None, None, :]
                             + difference[None, None, :, second, None] * right_delta[None, :, None, :])
                    loss += diff_weight * np.abs(error).sum(axis=2)
                    slopes = spectral_gradient[:, section] + spectral_curvature[:, section] * (
                        q[:, section] - spectral_anchor[:, section])
                    loss += (left_delta * (slopes[first] +
                                           .5 * spectral_curvature[first, section] * left_delta))[:, None, :]
                    loss += (right_delta * (slopes[second] +
                                            .5 * spectral_curvature[second, section] * right_delta))[None, :, :]
                    choice = loss.reshape(9, -1).argmin(axis=0)
                    for source, candidates, index in ((first, left, choice // 3), (second, right, choice % 3)):
                        new_codes = candidates[index, interval_index]
                        new = levels[new_codes]
                        delta = new - q[source, section]
                        field_error[:, section] += field[:, source, None] * delta
                        diff_error[:] += difference[:, source, None] * delta
                        q[source, section] = new
                        codes[source, section] = new_codes
                record_candidate()
            codes, depth = best_codes, best_depth

'''
s=s.replace(mark,new+mark)
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('spatial.py')
s=p.read_text()
s=s.replace('        rows = np.arange(channels)[:, None]\n','        rows = np.arange(channels)[:, None]\n        delay_groups = [(delay, np.flatnonzero(lag == delay)) for delay in np.unique(lag)]\n')
s=s.replace('            for delay in np.unique(lag):\n                take = np.flatnonzero(lag == delay)','            for delay, take in delay_groups:')
s=s.replace('def solve(g, a, weight, reference, design=None, normal=None):','def solve(g, a, weight, design=None, normal=None):')
s=s.replace('solve(g, a, weight, x)','solve(g, a, weight)').replace('solve(g, a, weight, reference, design, normal)','solve(g, a, weight, design, normal)').replace('solve(g, a, weight, reference)','solve(g, a, weight)')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('codec.py')
s=p.read_text().replace('                loss = np.abs(error).sum(axis=1)','                np.abs(error, out=error)\n                loss = error.sum(axis=1)')
s=s.replace('            interval_samples = np.arange(samples)[section]\n            interval_index = np.arange(len(interval_samples))\n\n            def local_codes(source):\n                d = depth[source, interval_samples // 8]\n                rank = ranks[codes[source, section]]','            def local_codes(source, region, packet_index):\n                d = depth[source, packet_index]\n                rank = ranks[codes[source, region]]')
a=s.index('            for sweep in range(12):')
b=s.index('            codes, depth = best_codes',a)
s=s[:a]+'''            hard_field = np.mean(np.abs(field_error)) > .145
            for sweep in range(12):
                full = hard_field and sweep % 3 == 0
                region = slice(None) if full else section
                differential_region = section if full else slice(None)
                time_index = np.arange(samples)[region]
                packet_index = time_index // 8
                sample_index = np.arange(time_index.size)
                if sweep % 2 == 0 or full:
                    update_spectrum(spectral_weight)
                order = generator.permutation(sources)
                for first, second in order.reshape(-1, 2):
                    left = local_codes(first, region, packet_index)
                    right = local_codes(second, region, packet_index)
                    left_delta = levels[left] - q[first, region]
                    right_delta = levels[right] - q[second, region]
                    error = (field_error[None, None, :, region]
                             + field[None, None, :, first, None] * left_delta[:, None, None, :]
                             + field[None, None, :, second, None] * right_delta[None, :, None, :])
                    np.abs(error, out=error)
                    loss = error.sum(axis=2)
                    error = (diff_error[None, None, :, :]
                             + difference[None, None, :, first, None] * left_delta[:, None, None, differential_region]
                             + difference[None, None, :, second, None] * right_delta[None, :, None, differential_region])
                    loss[:, :, differential_region] += diff_weight * np.abs(error).sum(axis=2)
                    slopes = spectral_gradient[:, region] + spectral_curvature[:, region] * (
                        q[:, region] - spectral_anchor[:, region])
                    loss += (left_delta * (slopes[first] +
                                           .5 * spectral_curvature[first, region] * left_delta))[:, None, :]
                    loss += (right_delta * (slopes[second] +
                                            .5 * spectral_curvature[second, region] * right_delta))[None, :, :]
                    choice = loss.reshape(9, -1).argmin(axis=0)
                    for source, candidates, index in ((first, left, choice // 3), (second, right, choice % 3)):
                        new_codes = candidates[index, sample_index]
                        new = levels[new_codes]
                        delta = new - q[source, region]
                        field_error[:, region] += field[:, source, None] * delta
                        diff_error[:] += difference[:, source, None] * delta[differential_region]
                        q[source, region] = new
                        codes[source, region] = new_codes
                record_candidate()
'''+s[b:]
p.write_text(s)
PY
