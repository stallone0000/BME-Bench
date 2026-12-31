def calibrate(bank, offsets, study):
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1, user_api="blas"):
        return _joint_fit(bank, offsets, study)


def _joint_fit(bank, offsets, study):
    from scipy.linalg import solve
    from scipy.sparse import csr_matrix

    y, pulses = study["measured"], study["pattern"]
    E, F, M = y.shape
    widths = study["width"]
    size = np.diff(offsets)
    # Pack the spatial dimension for batched peak selection.
    pos = offsets[:-1, None] + np.minimum(np.arange(size.max()), size[:, None] - 1)
    traces = bank[pos]
    raw = np.log(y)
    aligned = raw.copy()
    artifact = np.zeros_like(raw)
    groups = np.array([np.flatnonzero(study["pool"] == k)
                       for k in np.unique(study["pool"])])
    modes = [None] * E
    mix = np.full((E, 4), 0.25)
    gain = np.ones((E, 20))
    bias = np.zeros((E, M))
    # Initialize at the study's median pulse width. Estimate intercepts
    # from observed log doses under the initial field, even with gaps.
    t = np.full(F, np.log(np.median(widths)))
    dose = np.log(y) + np.log(drives(bank, offsets, mix, gain, pulses))
    dose -= np.log1p(np.exp(t[0]) / widths[:, None, :])
    observed = np.ma.masked_invalid(dose[:, :, :24])
    r = np.ma.median(observed, axis=(0, 2)).filled(np.log(np.sqrt(0.5 * 180)))
    block = 24 + M
    n = E * block + 2 * F
    fi = E * block + np.arange(F)

    def incidence(idx, length):
        return csr_matrix(
            (np.ones(len(idx)), (idx, np.arange(len(idx)))), shape=(length, len(idx))
        )

    for step in range(21):
        if step in (6, 12):
            # An incorrect dominant node can trap a local pose update.
            # Compare alternate banks with the current fit at fixed gains,
            # profiling out the common errors of individual sweeps.
            for e in range(E):
                log_dose = r[:, None] + np.log1p(np.exp(t[:, None]) / widths[e])
                observed_log = aligned[e] - artifact[e] - log_dose
                mix[e] = _choose_pose(
                    bank, offsets, pulses[e], gain[e], mix[e], observed_log
                )

        # Graduated robustification allows the dominant site to move.
        normal = np.eye(n) * 0.0001
        rhs = np.zeros(n)
        for e in range(E):
            a = e * block
            cols = slice(a, a + 24)
            p = pulses[e]
            af = np.einsum("flbc,b->flc", traces, mix[e])
            current = p * gain[e]
            drive = (af.reshape(-1, 20) @ current.T).reshape(F, -1, M)
            nodes = np.abs(drive).argmax(1)
            field = drive[np.arange(F)[:, None], nodes, np.arange(M)]
            base = (r[:, None] + np.log1p(np.exp(t[:, None]) / widths[e])
                    - np.log(np.maximum(abs(field), 1e-6)) + bias[e])
            if step in (2, 4, 7, 10, 14, 18):
                aligned[e] = _associate(raw[e], base + artifact[e], groups,
                                        max(.09, .4 * .85**step))
            if step == 11:
                # Estimate a stable background once on the registered
                # residuals, then recalibrate with background subtracted.
                for iteration in range(7, 19):
                    modes[e], artifact[e] = _mode(aligned[e] - base, modes[e], iteration)
            f, j = np.where(np.isfinite(aligned[e]))
            k = nodes[f, j]
            peak = field[f, j]
            tau = np.exp(t[f])
            u = tau / (tau + widths[e, j])
            err = (aligned[e] - base - artifact[e])[f, j]
            # Robust scatter from available readings in this epoch.
            sigma = _scatter(err)
            if step < 16:
                scale = max(2 * sigma, 0.56 * 0.73**step)
                w = 1 / (1 + (err / scale) ** 2)
            else:
                w = _inliers(err, sigma)
            # Log threshold Jacobian at each active node, direct pose
            # coordinates and log channel efficiencies.
            panel = traces[f, k]
            J = -np.column_stack(
                (np.einsum("ibc,ic->ib", panel, current[j]), af[f, k] * current[j])
            )
            # The floored drive is locally constant.
            active = abs(peak) > 1e-6
            J[~active] = 0
            J[active] /= peak[active, None]
            jw = J * w[:, None]
            normal[cols, cols] += J.T @ jw
            rhs[cols] += jw.T @ err
            # Accumulate sparse incidence blocks by fiber and sweep.
            ix = fi[f]
            frows, brows = incidence(f, F), incidence(j, M)
            for indices, val in ((fi, w), (fi + F, w * u)):
                normal[indices, fi] += np.bincount(f, val, minlength=F)
                normal[indices, fi + F] += np.bincount(f, val * u, minlength=F)
                normal[indices, cols] += frows @ (J * val[:, None])
                rhs[indices] += np.bincount(f, val * err, minlength=F)
            b = a + 24 + j
            normal[b, ix] = w
            normal[b, ix + F] = w * u
            B = slice(a + 24, a + block)
            normal[B, cols] += brows @ jw
            normal[B, B] += 50
            lam = 38 * 0.57**step if step < 10 else 0.0
            normal[B, B] += np.diag(np.bincount(j, w, minlength=M) + lam)
            rhs[B] += np.bincount(j, w * err, minlength=M) - lam * bias[e]
            # Adjacent-pulse differential current monitor, with
            # reliability estimated from disagreement with fitted offsets.
            if step >= 10:
                left = a + 24 + np.arange(0, M, 2)
                right = left + 1
                discrepancy = study["monitor"][e] - (bias[e, 1::2] - bias[e, ::2])
                good = np.isfinite(discrepancy)
                d = np.where(good, discrepancy, 0.)
                strength = good * (sigma / .012)**2 / (1 + (d / .056)**6)
                normal[left, left] += strength
                normal[right, right] += strength
                normal[left, right] -= strength
                normal[right, left] -= strength
                rhs[left] -= strength * d
                rhs[right] += strength * d
            # Stabilize null directions and initially uncertain contacts.
            normal[a : a + 4, a : a + 4] += 1e3
            G = slice(a + 4, a + 24)
            normal[G, G] += 10 * np.outer(gain[e], gain[e])
            damp = max(0.04, 3 * 0.45**step)
            normal[cols, cols] += np.eye(24) * damp
        # Complete the off-diagonal blocks (the two-parameter fiber
        # blocks were already filled symmetrically).
        normal[E * block :, : E * block] += normal[: E * block, E * block :].T
        for e in range(E):
            a = e * block
            normal[a : a + 24, a + 24 : a + block] = normal[
                a + 24 : a + block, a : a + 24
            ].T
        normal[: E * block, E * block :] = normal[E * block :, : E * block].T
        delta = solve(normal, rhs, assume_a="pos", check_finite=False)
        rate = 0.8 if step < 5 else 0.97
        r = np.clip(r + rate * delta[fi], np.log(0.5), np.log(180))
        t = np.clip(t + rate * np.clip(delta[fi + F], -1, 1), np.log(15), np.log(1200))
        for e in range(E):
            v = rate * delta[e * block : (e + 1) * block]
            m = mix[e] + v[:4]
            ordered = np.sort(m)[::-1]
            mix[e] = np.maximum(0, m - np.max((ordered.cumsum() - 1) / np.arange(1, 5)))
            gain[e] *= np.exp(np.clip(v[4:24], -0.48, 0.48))
            gain[e] /= gain[e].mean()
            if gain[e].min() < 0.2 or gain[e].max() > 3.5:
                # Project onto the bounded mean-one hyperplane.
                lo, hi = -gain[e].max(), 3.5
                for _ in range(40):
                    shift = (lo + hi) / 2
                    if np.clip(gain[e] + shift, 0.2, 3.5).mean() < 1:
                        lo = shift
                    else:
                        hi = shift
                gain[e] = np.clip(gain[e] + shift, 0.2, 3.5)
            bias[e] += v[24:]
            bias[e] -= bias[e].mean()
    return mix, gain, (r, t, bias, aligned - artifact)


def _scatter(err):
    if not err.size:
        return 1.0
    mad = np.median(np.abs(err - np.median(err)))
    return max(1.4826 * mad, np.sqrt(np.finfo(float).eps))


def _inliers(err, sigma):
    # Near least squares in the central cloud, negligible influence
    # for large directional errors.
    scaled = (err / (3.5 * sigma))**2
    cube = scaled * scaled * scaled
    return 1 / (1 + cube * cube)


def _choose_pose(bank, offsets, patterns, gain, current, observed_log):
    valid = np.isfinite(observed_log)
    if not valid.any():
        return current

    def cost(pose):
        peak = drives(bank, offsets, [pose], [gain], [patterns])[0]
        residual = observed_log + np.log(peak)
        center = np.ma.median(np.ma.masked_invalid(residual), axis=0).filled(0)
        return np.median(np.abs((residual - center)[valid]))

    return min([current, *np.eye(len(current))], key=cost)


def _associate(raw, expected, groups, scale):
    """Assign complete tracks, including gaps, within each template pool."""
    from scipy.optimize import linear_sum_assignment

    result = raw.copy()
    for start in range(24, raw.shape[1], 24):
        sl = slice(start, start + 24)
        diff = expected[groups, sl][:, :, None, :] - raw[groups, sl][:, None, :, :]
        loss = np.nansum(np.log1p((diff / scale)**2), axis=3)
        for g, cost in zip(groups, loss):
            row, col = linear_sum_assignment(cost)
            result[g[row], sl] = raw[g[col], sl]
    return result


def _mode(raw, prior, step):
    """Robust weighted fit of the differential discriminator artifact."""
    valid = np.isfinite(raw)
    x = np.where(valid, raw, 0.)
    if prior is None:
        clipped = x.clip(-.35, .35)
        u = np.linalg.eigh(clipped @ clipped.T)[1][:, -1]
        v = u @ clipped
    else:
        u, v = prior
    for _ in range(3):
        error = x - np.outer(u, v)
        if step < 16:
            w = valid / (1 + (error / max(.105, .34 * .78**(step-7)))**2)
        else:
            w = valid * _inliers(error, _scatter(error[valid]))
        wx = w * x
        u = (wx @ v) / np.maximum(w @ (v*v), 1e-10)
        u -= np.sum(u * valid.any(1)) / max(valid.any(1).sum(), 1)
        v = (u @ wx) / np.maximum((u*u) @ w, 1e-10)
        v -= v.mean()
    return (u, v), np.outer(u, v)
