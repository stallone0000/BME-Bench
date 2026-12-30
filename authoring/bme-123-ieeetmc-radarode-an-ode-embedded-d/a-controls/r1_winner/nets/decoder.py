from torch import nn


class CNNLSTMDecoder(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, radar, quiet, kernel, count):
        # EDIT BELOW
        epoch = getattr(self, "_epoch", 0)
        switched = ((0, 1, 2, 3, 4), (0, 2), (1, 3), (0, 4))
        banks = switched[epoch] if epoch < len(switched) else switched[0]
        noise = _Noise(quiet[:, :1200])
        previous = getattr(self, "_calibration_state", None)
        response, settings, covariance, derivative = _calibrate(
            quiet, kernel, banks, previous, noise
        )
        self._epoch = epoch + 1
        model = _Packets(radar, response, noise)
        model.calibration = settings, covariance, kernel, derivative
        self._calibration_state = settings, covariance
        packets = model.detect(count)
        return model, packets, count


import numpy as np
from scipy import fft, linalg, ndimage, signal
from scipy.sparse.linalg import LinearOperator, cg


class _Noise:
    """Diagonal receiver noise plus the motion subspace measured in quiet."""

    def __init__(self, quiet):
        difference = np.diff(quiet, n=2, axis=-1)
        self.scale = np.maximum(np.median(abs(difference), axis=-1) /
                                (0.67448975 * np.sqrt(6)), 0.22)
        # Use the much lower variance power estimate when quiet is Gaussian.
        power = np.mean(difference**2, axis=-1) / 6
        self.scale = np.sqrt(np.clip(power, self.scale**2 * 0.75,
                                     self.scale**2 * 1.25))
        length = quiet.shape[-1]
        spectrum = fft.rfft(signal.detrend(quiet, axis=-1), axis=-1)
        omega = 2 * np.pi * fft.rfftfreq(length)
        band = (omega >= 0.06) & (omega <= 0.80)
        samples = spectrum[:, band] / self.scale[:, None]
        covariance = ((samples @ samples.conj().T).real /
                      (length * band.sum()))
        covariance -= np.eye(quiet.shape[0])
        values, vectors = linalg.eigh(covariance, subset_by_index=(len(power)-4,
                                                                  len(power)-1))
        smooth_power = np.mean(_smoothing(omega[band]))
        self.motion = (self.scale[:, None] * vectors *
                       np.sqrt(np.maximum(values, 0) / smooth_power))

    def filter(self, length, channels=slice(None)):
        scale = self.scale[channels]
        motion = self.motion[channels] / scale[:, None]
        u, s, _ = linalg.svd(motion, full_matrices=False)
        omega = 2 * np.pi * fft.rfftfreq(length)
        attenuation = 1 / np.sqrt(1 + s[:, None]**2 * _smoothing(omega)) - 1
        highpass = np.sqrt(-np.expm1(-(omega / 0.047)**4))

        def whiten(spectrum):
            scaled = spectrum / scale[:, None]
            return (scaled + u @ (attenuation * (u.T @ scaled))) * highpass

        def precision(spectrum):
            scaled = spectrum / scale[:, None]
            correction = attenuation * (2 + attenuation)
            return ((scaled + u @ (correction * (u.T @ scaled))) *
                    highpass**2 / scale[:, None])

        return whiten, precision


def _smoothing(omega):
    offsets = np.arange(-6, 7)
    taps = np.exp(-0.5 * (offsets / 1.5)**2)
    return ((taps @ np.cos(offsets[:, None] * omega)) / taps.sum())**2


def _calibrate(quiet, kernel, banks, previous, noise):
    derivative = np.empty_like(kernel)
    derivative[..., 1:-1] = (kernel[..., :-2] - kernel[..., 2:]) * 0.5
    derivative[..., 0] = -kernel[..., 1] * 0.5
    derivative[..., -1] = kernel[..., -2] * 0.5
    settings = (np.broadcast_to([1., 0.], (2, 5, 2)).copy()
                if previous is None else previous[0].copy())
    channels = np.repeat(np.arange(5), 10)
    design = []
    for vibration in range(2):
        for bank in banks:
            masked = channels == bank
            for basis in (kernel, derivative):
                design.append(basis[vibration, 0] * masked[:, None])
    design = np.asarray(design)
    prior = np.tile([1., 0.75], len(design)//2)
    gram = np.diag(prior)
    rhs = np.tile([1., 0.], len(design)//2)
    active = np.isin(channels, banks)
    length = 192
    midpoint = length // 2
    for center, sign in ((1280, 1), (1480, -1)):
        pilot = quiet[:, center-midpoint:center+midpoint]
        window = pilot[:, midpoint-32:midpoint+33]
        # Second differences expose interference while suppressing both
        # the shared motion and the comparatively narrowband pilot.
        nominal = 1.2 * (kernel[0, 0] + sign*kernel[1, 0])
        residual = window - active[:, None]*nominal
        interference = np.mean(np.diff(residual, n=2, axis=-1)**2, axis=-1)
        good = ~active | (interference < 1.85 * 6 * noise.scale**2)
        if good.sum() < 10:
            good[:] = True
        whiten, _ = noise.filter(length, good)
        target = fft.irfft(whiten(fft.rfft(pilot[good])), n=length).ravel()
        basis = np.zeros((len(design), good.sum(), length))
        basis[..., midpoint-32:midpoint+33] = 1.2 * design[:, good]
        basis[len(design)//2:] *= sign
        matrix = np.array([fft.irfft(whiten(fft.rfft(row)), n=length).ravel()
                           for row in basis])
        gram += matrix @ matrix.T
        rhs += matrix @ target
    fitted = linalg.solve(gram, rhs, assume_a="pos").reshape(2, len(banks), 2)
    fitted[..., 0] = np.clip(fitted[..., 0], 0.64, 1.36)
    fitted[..., 1] = np.clip(fitted[..., 1], -0.79 * fitted[..., 0],
                             0.79 * fitted[..., 0])
    settings[:, banks, :] = fitted
    response = (settings[:, channels, 0][:, None, :, None] * kernel +
                settings[:, channels, 1][:, None, :, None] * derivative)
    selected = np.arange(20).reshape(2, 5, 2)[:, banks].ravel()
    retained = np.setdiff1d(np.arange(20), selected)
    covariance = np.zeros((20, 20))
    covariance[np.ix_(selected, selected)] = linalg.solve(
        gram, np.eye(len(gram)), assume_a="pos")
    if previous is not None:
        covariance[np.ix_(retained, retained)] = previous[1][np.ix_(retained, retained)]
    return response, settings, covariance, derivative


class _Packets:
    """Matched-filter statistics for fractional translates of four responses."""

    def __init__(self, radar, response, noise):
        self.radar = radar
        self.noise = noise
        self.size = radar.shape[-1]
        self.length = fft.next_fast_len(self.size + 256)
        self.offset = 96
        self.whiten, self.precision = noise.filter(self.length)
        self.set_response(response)
        self.update(radar)

    def set_response(self, response):
        self.response = response.reshape(4, *response.shape[-2:])
        basis = np.zeros((4, self.radar.shape[0], self.length))
        basis[..., :33] = self.response[..., 32:]
        basis[..., -32:] = self.response[..., :32]
        self.templates = np.array([self.whiten(fft.rfft(row)) for row in basis])
        products = np.einsum("icf,jcf->ijf", self.templates.conj(),
                             self.templates, optimize=False)
        self.gram = fft.irfft(products, n=self.length)

    def _spectrum(self, data):
        padded = np.zeros((data.shape[0], self.length))
        padded[:, self.offset:self.offset+self.size] = data
        return self.whiten(fft.rfft(padded))

    def update(self, radar):
        self.cleaned = radar
        self.data = self._spectrum(radar)
        data = self.data
        products = np.einsum("icf,cf->if", self.templates.conj(), data)
        self.match = np.roll(fft.irfft(products, n=self.length), -self.offset,
                             axis=-1)

    def _profile(self, residual, vibration, positions):
        basis = np.arange(2 * vibration, 2 * vibration + 2)
        j = np.floor(positions).astype(int)
        f = positions - j
        correlation = (residual[basis[:, None], j] * (1-f) +
                       residual[basis[:, None], j+1] * f)
        auto = self.gram[basis[:, None], basis, 0]
        adjacent = self.gram[basis[:, None], basis, 1]
        blend = f * (1-f)
        gram = (auto[..., None] * (1-2*blend) +
                (adjacent + adjacent.T)[..., None] * blend)
        m00, m11, m01 = gram[0, 0], gram[1, 1], gram[0, 1]
        y0, y1 = correlation
        determinant = np.maximum(m00*m11 - m01*m01, 1e-12)
        c0 = (m11*y0 - m01*y1) / determinant
        c1 = (m00*y1 - m01*y0) / determinant
        # Project onto the two physical orientation limits if needed.
        p = np.sign(c1)
        limited = (c0 < abs(c1))
        endpoint = np.maximum((y0 + p*y1) / (m00 + m11 + 2*p*m01), 0.)
        c0 = np.where(limited, endpoint, c0)
        c1 = np.where(limited, p*endpoint, c1)
        return c0*y0 + c1*y1, c0, c1

    def _contribution(self, packet, positions):
        vibration, center, amplitude, oriented = packet
        j = int(np.floor(center))
        f = center - j
        amps = np.array([amplitude, oriented])
        columns = self.gram[:, 2*int(vibration):2*int(vibration)+2]
        contributions = ((1-f)*columns[..., (positions-j) % self.length] +
                         f*columns[..., (positions-j-1) % self.length])
        return np.einsum("ijp,j->ip", contributions, amps)

    def detect(self, count):
        candidates = self._pursue(count)
        primary = sorted((packet for packet in candidates if packet[0] == 0),
                         key=lambda packet: packet[1])
        secondary = sorted((packet for packet in candidates if packet[0] == 1),
                           key=lambda packet: packet[1])
        if len(primary) >= count and secondary:
            pairs = self._pair(primary, secondary, count)
            if pairs:
                self._add_reflections(pairs, count)
                return pairs
        return self._detect_grid(count)

    def _pursue(self, count):
        positions = np.arange(83, self.size-16)
        if not len(positions):
            return []
        residual = self.match[:, :self.size].copy()
        packets = []
        for _ in range(3*count+4):
            probes = [self._pick(residual, mode, positions) for mode in (0, 1)]
            packet, score = max(probes, key=lambda probe: probe[1])
            if score < 75:
                break
            mode, center = packet[:2]
            packet, _ = self._pick(residual, mode,
                                   np.arange(center-0.90, center+0.91, 0.10))
            packets.append(packet)
            residual -= self._contribution(packet, np.arange(self.size))
        self._refine(packets, 2)
        return [packet for packet in packets if packet[2] > 0.22]

    def _pair(self, primary, secondary, count):
        pairs = []
        for packet in primary:
            _, c0, a0, q0 = packet
            for later in secondary:
                _, c1, a1, q1 = later
                if not 38.5 <= c1-c0 <= 74.5:
                    continue
                g = (a0+a1/0.70)/2
                a = (a0/g-1)/0.36
                b = (c1-c0-56+5*a)/12
                p0, p1 = q0/a0, q1/a1
                error = ((max(0., 0.85-g, g-1.22)/0.035)**2 +
                         (max(0., abs(a)-0.95)/0.09)**2 +
                         (max(0., abs(b)-0.91)/0.09)**2 +
                         ((p0-p1)/0.16)**2)
                score = 18 + 5*(a0+a1) - min(error, 150)
                pairs.append((packet, later, score))
        if not pairs:
            return []
        centers = np.array([packet[1] for packet, _, _ in pairs])
        next_centers = np.array([packet[1] for _, packet, _ in pairs])
        scores = np.array([score for _, _, score in pairs])
        separation = centers[:, None]-centers
        valid = ((separation >= 88) & (separation <= 255) &
                 (next_centers[:, None] > next_centers))
        best = np.where((centers >= 90) & (centers <= 165), scores, -np.inf)
        paths = []
        for _ in range(count-1):
            options = np.where(valid, best[None, :], -np.inf)
            index = options.argmax(axis=-1)
            best = scores + options[np.arange(len(index)), index]
            paths.append(index)
        best = np.where((self.size-centers >= 94) & (self.size-centers <= 160),
                        best, -np.inf)
        index = best.argmax()
        if not np.isfinite(best[index]):
            return []
        ordered = [pairs[index][:2]]
        for path in reversed(paths):
            index = path[index]
            ordered.append(pairs[index][:2])
        return [list(packet) for pair in reversed(ordered) for packet in pair]

    def _detect_grid(self, count):
        positions = np.arange(self.size)
        score0 = self._profile(self.match, 0, positions)[0]
        score1 = self._profile(self.match, 1, positions)[0]
        secondary = np.pad(score1, (0, 77))
        best_secondary = np.max(np.lib.stride_tricks.sliding_window_view(
            secondary[38:], 38)[:self.size], axis=-1)
        value = score0 + 0.40 * best_secondary

        first = np.full(self.size, -np.inf)
        first[90:166] = value[90:166]
        paths = []
        for _ in range(count - 1):
            padded = np.pad(first, (255, 0), constant_values=-np.inf)
            choices = np.lib.stride_tricks.sliding_window_view(
                padded, 255-88+1)[:self.size]
            index = np.argmax(choices, axis=-1)
            first = value + choices[positions, index]
            paths.append(positions + index - 255)
        last = np.arange(max(0, self.size-160), max(0, self.size-92))
        if len(last) == 0 or not np.isfinite(first[last]).any():
            return []
        index = last[np.argmax(first[last])]
        anchors = [index]
        for path in reversed(paths):
            index = path[index]
            anchors.append(index)
        packets = []
        for center in reversed(anchors):
            candidates = np.arange(center-1, center+1.1, 0.25)
            packets.append(self._pick(self.match, 0, candidates)[0])
            candidates = np.arange(center+39, min(center+74, self.size-1), 0.25)
            packets.append(self._pick(self.match, 1, candidates)[0])
        self._refine(packets, 2)
        self._add_reflections(packets, count)
        return packets

    def _add_reflections(self, packets, count):
        positions = np.arange(self.size)
        residual = self._residual(packets)
        for primary in packets[0:2*count:2]:
            center = primary[1]
            candidates = np.arange(center+42.8, center+68.3, 0.25)
            reflection, score = self._pick(residual, 0, candidates)
            if score > 60 and reflection[2] > 0.20:
                packets.append(reflection)
                residual -= self._contribution(reflection, positions)
        self._refine(packets, 3)

    def _pick(self, residual, mode, candidates):
        scores, amps, oriented = self._profile(residual, mode, candidates)
        i = np.argmax(scores)
        return [mode, candidates[i], amps[i], oriented[i]], scores[i]

    def _residual(self, packets):
        positions = np.arange(self.size)
        residual = self.match[:, :self.size].copy()
        for packet in packets:
            residual -= self._contribution(packet, positions)
        return residual

    def _refine(self, packets, iterations):
        residual = self._residual(packets)
        for iteration in range(iterations):
            for i, packet in enumerate(packets):
                mode, center = packet[:2]
                step = 0.25 if iteration == 0 else 0.10
                radius = 4 if iteration == 0 else 1.5
                positions = np.arange(max(0, int(center-138)),
                                      min(self.size, int(center+139)))
                changes = self._contribution(packet, positions)
                residual[:, positions] += changes
                candidates = np.arange(center-radius, center+radius+step/2, step)
                local = residual[:, positions]
                new, _ = self._pick(local, mode, candidates-positions[0])
                new[1] += positions[0]
                packets[i] = new
                residual[:, positions] -= self._contribution(new, positions)
            # Keep the residual exact beyond the small fitting windows.
            if iteration+1 < iterations:
                residual = self._residual(packets)

    def predict(self, packets):
        result = np.zeros_like(self.radar)
        for vibration, center, amplitude, oriented in packets:
            j = int(np.floor(center))
            f = center - j
            packet = (amplitude*self.response[2*int(vibration)] +
                      oriented*self.response[2*int(vibration)+1])
            for k, weight in ((j, 1-f), (j+1, f)):
                start = max(k-32, 0)
                end = min(k+33, self.size)
                result[:, start:end] += weight*packet[:, start-k+32:end-k+32]
        return result

    def calibration_design(self, packets):
        _, _, kernel, derivative = self.calibration
        waveforms = np.zeros((20, *self.radar.shape))
        for vibration, center, amplitude, oriented in packets:
            vibration = int(vibration)
            j = int(np.floor(center))
            f = center-j
            for offset, basis in enumerate((kernel, derivative)):
                packet = amplitude*basis[vibration, 0] + oriented*basis[vibration, 1]
                for k, weight in ((j, 1-f), (j+1, f)):
                    start = max(0, k-32)
                    end = min(self.size, k+33)
                    for bank in range(5):
                        channels = slice(10*bank, 10*(bank+1))
                        waveforms[10*vibration+2*bank+offset, channels, start:end] += (
                            weight*packet[channels, start-k+32:end-k+32])
        spectra = np.array([self._spectrum(waveform) for waveform in waveforms])
        filtered = fft.irfft(spectra, n=self.length).reshape(20, -1)
        innovation = self.data - self._spectrum(self.predict(packets))
        innovation = fft.irfft(innovation, n=self.length).ravel()
        cross = np.einsum("icf,jcf->ijf", self.templates.conj(), spectra)
        cross = np.roll(fft.irfft(cross, n=self.length), -self.offset, axis=-1)
        return filtered @ filtered.T, filtered @ innovation, cross

    def refine_response(self, change, posterior):
        settings, covariance, kernel, derivative = self.calibration
        settings += change.reshape(settings.shape)
        covariance[:] = posterior
        channels = np.repeat(np.arange(5), 10)
        response = (settings[:, channels, 0][:, None, :, None] * kernel +
                    settings[:, channels, 1][:, None, :, None] * derivative)
        self.set_response(response)
        self.update(self.cleaned)

    def repair(self, packets):
        prediction = self.predict(packets)
        residual = self.radar - prediction
        mask = _bursts(residual, self.noise.scale)
        if not mask.any():
            return False
        channels, times = np.nonzero(mask)
        indices = times + self.offset
        work = np.zeros((len(self.noise.scale), self.length))

        def restricted(values):
            work[channels, indices] = values
            transformed = fft.irfft(self.precision(fft.rfft(work)), n=self.length)
            return transformed[channels, indices]

        work[:, self.offset:self.offset+self.size] = residual
        target = fft.irfft(self.precision(fft.rfft(work)), n=self.length)
        rhs = target[channels, indices]
        work.fill(0)
        operator = LinearOperator((len(rhs), len(rhs)), matvec=restricted)
        variances = self.noise.scale[channels]**2
        preconditioner = LinearOperator(operator.shape,
                                        matvec=lambda values: variances*values)
        correction, _ = cg(operator, rhs, M=preconditioner, maxiter=9, rtol=0.006)
        repaired = self.radar.copy()
        repaired[channels, times] -= correction
        self.update(repaired)
        return True


def _bursts(residual, noise_scale):
    # A high-frequency energy test isolates receiver interference from
    # residual errors in the fitted vibration packets.
    taps = signal.firwin(19, 0.40, pass_zero=False)
    filtered = ndimage.convolve1d(residual, taps, axis=-1)
    normal = np.sum(taps**2) * noise_scale[:, None]**2
    power = filtered**2 / normal
    score = 33 * ndimage.uniform_filter1d(power, size=33, axis=-1)
    mask = np.zeros_like(residual, dtype=bool)
    for channel in range(len(residual)):
        evidence = score[channel].copy()
        for _ in range(13):
            center = np.argmax(evidence)
            if evidence[center] < 80:
                break
            candidates = np.arange(max(0, center-12),
                                   min(len(evidence), center+13))
            starts = np.maximum(candidates-20, 0)
            ends = np.minimum(candidates+21, len(evidence))
            prefix = np.r_[0., np.cumsum(np.minimum(power[channel], 22))]
            likelihood = prefix[ends]-prefix[starts] - 1.55*(ends-starts)
            selected = candidates[np.argmax(likelihood)]
            mask[channel, max(0, selected-22):selected+23] = True
            evidence[max(0, selected-34):selected+35] = 0
    return mask
