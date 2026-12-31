class Controller:
    """Estimate signed fields from calibration and control the four coupled drives."""

    def __init__(self, records, targets):
        quiet = targets.max(axis=1) == 0
        if not quiet.any():
            quiet = targets.max(axis=1) == targets.max(axis=1).min()
        cov = records[:, 32:1056].reshape(-1, 32, 32)
        self.noise = np.maximum(
            np.median(cov[quiet].diagonal(axis1=1, axis2=2), axis=0), 1e-10
        )
        self.hf = np.maximum(np.median(records[quiet, 1056:], axis=0), 1e-10)
        self.floor = np.median(self.noise)
        self.common = cov[quiet].mean() > 0.18 * self.floor
        rest = np.diag(self.noise)
        fields = np.linalg.lstsq(
            targets**2, (cov - rest).reshape(-1, 1024), rcond=None
        )[0]
        eig, vec = np.linalg.eigh(fields.reshape(4, 32, 32))
        # Keep modes resolved above the noise and numerical tails of each fit.
        # The leading direction also supplies a finite fallback on silence.
        modes = eig > np.maximum(eig[:, -1:] * 0.008, self.floor * 1.5)
        modes[:, -1] = True
        basis = vec.transpose(0, 2, 1)[modes] * np.sqrt(
            np.maximum(eig[modes, None], 1e-10)
        )
        self.digit = np.where(modes)[0]
        self.groups = np.eye(4)[self.digit].T
        # Fewer statistically independent fields give noisier energy measurements.
        self.spread = 1.7 / np.sqrt(self.groups.sum(axis=1))
        self.scale = np.mean(np.sum(basis**2, axis=1))
        # Sharply localized fields lose more power under misregistration.
        # Estimate their relative curvature on both rings. A smooth field
        # with the same residual can instead reflect contact gain changes.
        rings = basis.reshape(-1, 2, 16)
        curvature = np.roll(rings, 1, 2) + np.roll(rings, -1, 2) - 2 * rings
        self.roughness = min(1.0, np.sum(curvature**2) / np.sum(rings**2))
        self.positions = np.linspace(-2, 2, 25)
        # Periodic translation in the spatial frequency domain. The row
        # transform treats each longitudinal column independently.
        phase = np.exp(-2j * np.pi * self.positions[:, None] * np.fft.rfftfreq(16))
        spec = np.fft.rfft(basis.reshape(-1, 2, 16))
        self.bank = np.fft.irfft(spec * phase[:, None, None, :], n=16).reshape(
            len(phase), -1, 32
        )
        self.fields = self.groups @ (self.bank**2)
        self.shift = 0.0
        self.anchor = 0.0
        self.support = 0.0
        self.confidence = 0.0
        self.history = np.zeros(len(self.positions))
        self.loss = 0.0
        self.gain = np.ones(32)
        self.trend = np.zeros(4)
        self.prev = np.zeros(4)
        self.outlier = np.zeros(4)
        self.last = np.zeros(4)
        self.level = np.zeros(4)
        self.bad = np.zeros(32)
        self.rebuild(np.zeros(32, bool))

    def rebuild(self, mask):
        """Cache the spatial operators for the currently usable electrodes."""
        self.mask = mask
        good = (~mask).astype(float)
        self.center = np.diag(good) - self.common * np.outer(good, good) / good.sum()
        raw_b = self.bank * good
        self.reject = np.diag(good) - raw_b.transpose(0, 2, 1) @ np.linalg.solve(
            raw_b @ raw_b.transpose(0, 2, 1)
            + np.eye(len(self.digit)) * self.scale * 0.002,
            raw_b,
        )
        b = self.bank @ self.center
        self.b = b
        gram = b @ b.transpose(0, 2, 1)
        self.gram = gram
        reg = max(self.floor * 5, self.scale * 0.035)
        dual = np.linalg.solve(gram + np.eye(len(self.digit)) * reg, b)
        self.resid = self.center - b.transpose(0, 2, 1) @ np.linalg.solve(
            gram + np.eye(len(self.digit)) * reg * 0.12, b
        )
        self.match = (b.transpose(0, 2, 1) @ dual).reshape(len(b), -1)
        # Keep the signed covariance of every digit separate when scoring
        # a placement. A single span can fit aliases of neighboring fingers.
        template = np.stack(
            [
                m.transpose(0, 2, 1) @ m
                for m in (b[:, self.digit == d] for d in range(4))
            ],
            axis=1,
        ).reshape(len(b), 4, -1)
        norm = np.linalg.norm(template, axis=2, keepdims=True)
        self.templates = template / np.maximum(norm, 1e-12)
        self.norm = np.maximum(norm[:, :, 0], 1e-12)
        self.trace = np.maximum(self.templates[:, :, ::33].sum(2), 1e-12)
        self.overlap = self.templates @ self.templates.transpose(0, 2, 1)
        self.fit = np.linalg.inv(self.overlap + 0.01 * np.eye(4))

    def step(self, record):
        q = record[32:1056].reshape(32, 32)
        h = record[1056:]
        diag = np.diag(q)
        # Broadband impedance spikes contain energy well above the muscle band.
        ratio = h / np.maximum(self.hf + 0.02 * diag, 1e-10)
        expected = (
            self.level**2 @ self.fields[np.argmin(abs(self.positions - self.shift))]
        )
        missing = (diag < 2.8 * self.floor) & (expected > 15 * self.floor)
        ratio += missing * 20
        suspect = ratio > max(10.0, 7 * np.median(ratio))
        self.bad = np.where(suspect, 3.0, np.maximum(0, self.bad - 1))
        mask = self.bad > 0
        if mask.sum() > 4:
            mask[np.argsort(ratio)[:-4]] = False
        if not np.array_equal(mask, self.mask):
            self.rebuild(mask)
        unscaled = q
        q = self.center @ q @ self.center
        # Update the floor only for diffuse windows with high effective
        # spatial rank. A single spasm must not reset our noise estimate.
        noise = self.floor
        total = np.trace(q)
        if total > 0 and total**2 > 11 * np.sum(q * q):
            observed = np.median(np.diag(q)[~mask])
            self.floor = 0.8 * noise + 0.2 * min(observed, noise * 4)
        # Correct electrode gains before referencing, so common subtraction
        # does not mix residual gain errors into the other electrodes.
        unscaled = (unscaled - np.eye(32) * self.floor) * np.outer(self.gain, self.gain)
        clean = self.center @ unscaled @ self.center
        k, power, proposal = self.register(clean)
        mass = max(np.trace(clean), self.floor * 16)
        previous = np.argmin(abs(self.positions - self.shift))
        r = self.reject[previous if self.confidence > 0.15 and self.common else k]
        out = r @ unscaled @ r
        # Regress out a coherent source seen in the orthogonal complement.
        if np.trace(out) > 0.032 * mass + 4 * self.floor:
            v = out[np.argmax(out.diagonal())]
            v = out @ v
            v /= max(np.linalg.norm(v), 1e-12)
            e = v @ unscaled @ v
            if (
                e > 0.022 * mass + 6 * self.floor
                and np.max(v * v) < 0.42
                and e > 0.68 * np.trace(out)
                and (self.common or e > 0.20 * mass)
            ):
                vec = self.center @ (unscaled @ v)
                clean -= np.outer(vec, vec) / (e + self.floor)
                k, power, proposal = self.register(clean)
                mass = max(np.trace(clean), self.floor * 16)
        # A single coherent transient can fit the combined subspace
        # without matching any calibrated mixture. Do not learn a new
        # placement or gain from that transient.
        coherent = np.sum(clean * clean) > 0.87 * mass**2
        supported = not coherent or self.fit_quality >= 1.0
        if (
            supported
            and np.trace(clean) > 24 * self.floor
            and np.sum(self.resid[proposal] * clean) < 0.095 * mass
        ):
            self.shift = self.positions[k]
            # Retain an independent, slower reference through quiet intervals.
            # Isolated bursts should not set the prior for the next movement.
            self.anchor += (self.shift - self.anchor) * (1 - 0.84 * self.support)
            self.support = min(1.0, self.support + 0.1)
            self.history = 0.65 * self.history + 0.35 * self.evidence
            self.confidence = min(1.0, self.confidence + 0.2)
        else:
            self.confidence *= 0.975
            self.history *= 0.94
            if self.support > 0.35:
                k = previous
        r = self.resid[k]
        # Track the fraction of energy lost to spatial mismatch. For small
        # mismatches descend the residual energy in log electrode gain,
        # shrinking back toward unit mean to preserve calibration scale.
        lost = np.trace(r @ clean @ r) / mass
        if mass > 120 * self.floor:
            self.loss += 0.06 * (np.clip(lost, 0, 0.04) - self.loss)
        # A pending slip is not evidence of electrode gain drift.
        if (
            supported
            and k == proposal
            and mass > 120 * self.floor
            and 0 < np.sum(r * clean) < 0.035 * mass
        ):
            grad = (r * clean).sum(1)
            delta = grad / (np.maximum(clean.diagonal(), 0) + mass * 0.018)
            # Remove common scale in log space. The correction multiplies
            # voltage, so its bounds are reciprocal to the sensor gains.
            log_gain = np.log(self.gain) - 0.12 * np.clip(delta, -0.12, 0.12)
            log_gain = 0.981 * (log_gain - log_gain.mean())
            self.gain = np.clip(np.exp(log_gain), 1 / 1.55, 1 / 0.55)
        return self.decode(k, power[k], clean, mass)

    def register(self, clean):
        """Score nonnegative mixtures and penalize discontinuities in pose and placement."""
        mass = max(np.trace(clean), self.floor * 16)
        response = np.einsum("ij,j->i", self.match, clean.ravel())
        corr = np.einsum("ijk,k->ij", self.templates, clean.ravel())
        coef = np.maximum(0, np.einsum("ijk,ik->ij", self.fit, corr))
        residual = corr - np.einsum("ijk,ik->ij", self.overlap, coef)
        quality = np.sum(coef * (corr + residual), axis=1) / max(
            np.sum(clean * clean), self.floor**2
        )
        power = coef / self.norm
        amps = np.sqrt(power)
        penalty = np.sum((amps - self.level) ** 2, axis=1)
        fit = quality * 0.35 + response / mass
        # Check the converse as well. The observed subspace should support
        # the calibrated fields of a proposed digit. This distinguishes
        # an untrained, coherent source from a rotation onto a neighbor.
        if mass > 24 * self.floor:
            values, vectors = np.linalg.eigh(clean)
            ridge = 0.012 * mass + 2 * self.floor
            weight = ridge / (np.maximum(values, 0) + ridge)
            outside = (vectors * weight) @ vectors.T
            missing = np.einsum("ijk,k->ij", self.templates, outside.ravel())
            missing /= self.trace
            fit -= 0.67 * (coef * missing).sum(1) / np.maximum(coef.sum(1), 0.15 * mass)
        self.evidence = np.clip(fit - fit.max(), -0.16, 0)
        score = (
            fit
            + 1.5 * self.history
            - 0.018 * penalty / (0.02 + np.sum(self.level**2) + np.sum(power, axis=1))
        )
        # Acquisition can begin anywhere on the bracelet. Once locked,
        # only adjacent physical positions are reachable in one tick.
        distance = abs(self.positions - self.shift)
        # A lack of recent signal increases uncertainty in placement.
        # Repeated evidence can outweigh the prior even across a long gap.
        recent = self.confidence**4
        score -= (0.008 + 0.017 * recent) * distance
        score -= 0.004 * self.support * (self.positions - self.anchor) ** 2
        proposal = score.argmax()
        self.fit_quality = fit[proposal]
        k = proposal
        if self.support > 0.35:
            # A slip can span a quiet interval. Test the full hypothesis,
            # then advance at most half a row toward it on this tick.
            delta = self.positions[proposal] - self.shift
            target = self.shift + np.clip(delta, -0.5, 0.5)
            k = np.argmin(abs(self.positions - target))
        return k, power, proposal

    def decode(self, k, power, clean, mass):
        # Update spatial regularization from the current mixture and the
        # recent pose. Correct cross-talk using the actual transfer matrix.
        b = self.b[k]
        prior = (0.09**2 + 0.55 * self.level**2 + 0.45 * power)[self.digit]
        reg = self.floor * 1.5 + 0.002 * mass
        dual = np.linalg.solve(self.gram[k] + np.diag(reg / prior), b)
        response = dual @ b.T
        weights = self.groups @ (response**2)
        cross = weights @ self.groups.T
        projected = dual @ clean @ dual.T
        observed = self.groups @ np.diag(projected)
        raw = np.linalg.solve(cross + np.eye(4) * 0.001, observed)
        uncertainty = (
            self.floor
            * (self.groups @ (dual**2).sum(1))
            / np.maximum(np.diag(cross), 0.01)
        )
        # A common interferer is nearly rank one even after demixing.
        # Retain independent evidence within each recruitment territory.
        energy = np.maximum(observed, 1e-12)
        purity = np.diag(self.groups @ (projected**2) @ self.groups.T) / energy**2
        transfer_purity = np.diag(
            self.groups @ ((response @ response.T) ** 2) @ self.groups.T
        )
        reference = transfer_purity / np.maximum(weights.sum(1) ** 2, 1e-15)
        excess = np.clip(
            (purity - reference - 0.22) / np.maximum(0.99 - reference - 0.22, 0.05),
            0,
            1,
        )
        instant = np.sqrt(np.maximum(raw - 0.24 * uncertainty, 0)) * (1 - 0.87 * excess)
        return self.command(instant)

    def command(self, instant):
        # Smooth power more strongly on noisy holds. Consistent innovations
        # open the bandwidth and a bounded trend leads the causal servo.
        innovation = instant - self.level
        # Downweight surprising single-tick changes during a settled hold.
        # Restore sensitivity after a sustained innovation in one direction.
        predicted = self.level + self.trend
        jump = instant - predicted
        limit = 0.13 + 0.14 * self.level + abs(self.trend)
        persistent = jump * self.outlier > 0
        self.outlier = np.where(abs(jump) > limit, jump, 0)
        instant = np.where(persistent, instant, predicted + np.clip(jump, -limit, limit))
        innovation = instant - self.level
        diff = abs(innovation)
        consistent = innovation * (self.prev - self.level)
        self.prev = instant
        alpha = np.clip(
            0.14 + 0.35 * (diff / (0.07 + 0.32 * self.level * self.spread)) ** 2,
            0.17,
            0.87,
        )
        alpha += 0.30 * np.clip(
            consistent / (0.045 + 0.115 * self.level * self.spread) ** 2, 0, 1
        )
        alpha = np.minimum(alpha, 0.9)
        alpha = np.maximum(
            alpha,
            0.96
            * np.clip(
                (0.90 * self.level - instant)
                / (0.02 + 0.21 * self.level * self.spread),
                0,
                1,
            ),
        )
        self.trend = 0.45 * self.trend + 0.55 * np.clip(alpha * innovation, -0.16, 0.16)
        self.level = np.sqrt(
            np.maximum(self.level**2 + alpha * (instant**2 - self.level**2), 0)
        )
        # Bound the amplitude correction even on complete loss of fit.
        goal = (
            1.012 + min(0.085, self.roughness * np.sqrt(self.loss))
        ) * self.level + 0.98 * self.trend / self.spread
        # Interpolate from a feasible low drive to preserve component
        # slew limits when the aggregate budget binds.
        low = np.maximum(0, self.last - 0.2)
        u = np.clip(goal, low, np.minimum(1, self.last + 0.2))
        if u.sum() > 2.6:
            u = low + (u - low) * ((2.6 - low.sum()) / (u - low).sum())
        self.last = u
        return u
