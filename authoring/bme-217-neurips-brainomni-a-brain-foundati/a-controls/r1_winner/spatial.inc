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
        delay_groups = [(delay, np.flatnonzero(lag == delay)) for delay in np.unique(lag)]
        precision = np.array([1 / .16**2, 1 / .085**2])

        def memory(current):
            instant = field @ current
            return (1 - tap) * instant + tap * instant[rows, delayed]

        def memory_adjoint(value):
            adjoint = (1 - tap) * value
            for delay, take in delay_groups:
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

        def solve(g, a, weight, design=None, normal=None):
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
            solve(g, a, weight)
            return np.clip(idct(root * coefficients, norm="ortho"), -10, 10)

        for floor in (.7, .43, .30):
            solve(g, a, weight)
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
            change = solve(g, a, weight, design, normal)
            calibration += change
            gains = 1 + expand(calibration, boundaries)
            g, a = gains[..., 0], gains[..., 1]
            prediction = memory(idct(root * coefficients, norm="ortho"))
            reference = references(x - g * prediction, a, weight)
            weight = weights(x - g * prediction - a * reference, floor)

        solve(g, a, weight)
        return np.clip(idct(root * coefficients, norm="ortho"), -10, 10)
