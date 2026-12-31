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
            diff_weight = 32.
            spectral_weight = 1.35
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
                np.abs(error, out=error)
                loss = error.sum(axis=1)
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

            # Joint moves can reduce the differential residual when either
            # individual source move would increase it.
            sorted_codes = np.full((3, 16), -1, dtype=np.int64)
            for d, alphabet in enumerate(alphabets):
                sorted_codes[d, :len(alphabet)] = offsets[d] + np.argsort(alphabet)
            ranks = np.empty(levels.size, dtype=np.int64)
            for d in range(3):
                count = 1 << (d + 2)
                ranks[sorted_codes[d, :count]] = np.arange(count)
            displacements = np.array([0, -1, 1])
            def local_codes(source, region, packet_index):
                d = depth[source, packet_index]
                rank = ranks[codes[source, region]]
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

            for sweep in range(20):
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

                if sweep >= 3:
                    record_candidate()

            hard_field = np.mean(np.abs(field_error)) > .145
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
            codes, depth = best_codes, best_depth

        words = np.empty((sources, packets, 4), dtype=np.int64)
        signs = bits[codes].reshape(sources, packets, 8)
        positions = 1 << np.arange(8)
        for stage in range(4):
            byte = (((signs >> stage) & 1) * positions).sum(axis=-1)
            words[..., stage] = np.where(depth >= stage - 1, byte, -1)
        return words
