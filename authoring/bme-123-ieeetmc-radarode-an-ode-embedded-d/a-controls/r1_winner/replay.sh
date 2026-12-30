#!/bin/bash
set -euo pipefail

# === item_10 ===
sed -i '/raise NotImplementedError/,$d' nets/decoder.py
cat >> nets/decoder.py <<'PY'
        epoch = getattr(self, "_epoch", 0)
        switched = ((0, 1, 2, 3, 4), (0, 2), (1, 3), (0, 4))
        banks = switched[epoch] if epoch < len(switched) else switched[0]
        noise = _Noise(quiet[:, :1200])
        previous = getattr(self, "_receiver_settings", None)
        response, self._receiver_settings = _calibrate(
            quiet, kernel, banks, previous, noise
        )
        self._epoch = epoch + 1
        model = _Packets(radar, response, noise)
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
                if previous is None else previous.copy())
    channels = np.repeat(np.arange(5), 10)
    design = []
    for vibration in range(2):
        for bank in banks:
            masked = channels == bank
            for basis in (kernel, derivative):
                design.append(basis[vibration, 0] * masked[:, None])
    design = np.asarray(design)
    gram = np.eye(len(design)) * 1e-7
    rhs = np.zeros(len(design))
    active = np.isin(channels, banks)
    length = 192
    midpoint = length // 2
    for center, sign in ((1280, 1), (1480, -1)):
        pilot = quiet[:, center-midpoint:center+midpoint]
        window = pilot[:, midpoint-32:midpoint+33]
        # Second differences expose interference while suppressing both
        # the shared motion and the comparatively narrowband pilot.
        interference = np.mean(np.diff(window, n=2, axis=-1)**2, axis=-1)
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
    return response, settings


class _Packets:
    """Matched-filter statistics for fractional translates of four responses."""

    def __init__(self, radar, response, noise):
        self.radar = radar
        self.response = response.reshape(4, *response.shape[-2:])
        self.noise = noise
        self.size = radar.shape[-1]
        self.length = fft.next_fast_len(self.size + 256)
        self.offset = 96
        self.whiten, self.precision = noise.filter(self.length)
        basis = np.zeros((4, radar.shape[0], self.length))
        basis[..., :33] = self.response[..., 32:]
        basis[..., -32:] = self.response[..., :32]
        self.templates = np.array([self.whiten(fft.rfft(row)) for row in basis])
        products = np.einsum("icf,jcf->ijf", self.templates.conj(),
                             self.templates, optimize=False)
        self.gram = fft.irfft(products, n=self.length)
        self.update(radar)

    def update(self, radar):
        padded = np.zeros((radar.shape[0], self.length))
        padded[:, self.offset:self.offset+self.size] = radar
        data = self.whiten(fft.rfft(padded))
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
        positions = np.arange(self.size)
        score0 = self._profile(self.match, 0, positions)[0]
        score1 = self._profile(self.match, 1, positions)[0]
        secondary = np.pad(score1, (0, 77))
        best_secondary = np.max(np.lib.stride_tricks.sliding_window_view(
            secondary[38:], 38)[:self.size], axis=-1)
        value = score0 + 0.40 * best_secondary

        first = np.full(self.size, -np.inf)
        first[90:164] = value[90:164]
        paths = []
        for _ in range(count - 1):
            padded = np.pad(first, (253, 0), constant_values=-np.inf)
            choices = np.lib.stride_tricks.sliding_window_view(
                padded, 253-91+1)[:self.size]
            index = np.argmax(choices, axis=-1)
            first = value + choices[positions, index]
            paths.append(positions + index - 253)
        last = np.arange(max(0, self.size-154), max(0, self.size-92))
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
        residual = self._residual(packets)
        for primary in packets[0:2*count:2]:
            center = primary[1]
            candidates = np.arange(center+42.8, center+68.3, 0.25)
            reflection, score = self._pick(residual, 0, candidates)
            if score > 60 and reflection[2] > 0.20:
                packets.append(reflection)
                residual -= self._contribution(reflection, positions)
        self._refine(packets, 3)
        return packets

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
                positions = np.arange(max(0, int(center-radius-1)),
                                      min(self.size, int(center+radius+3)))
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
PY

# === item_12 ===
python3 - <<'PY'
p='nets/decoder.py'
s=open(p).read().replace('int(center-radius-1)', 'int(center-138)').replace('int(center+radius+3)', 'int(center+139)')
open(p,'w').write(s)
PY
sed -i '/raise NotImplementedError/,$d' nets/ODE_solver.py
cat >> nets/ODE_solver.py <<'PY'
        model, detected, count = x
        if len(detected) < 2 * count:
            anchors = np.linspace(105, max(105, model.size-140), count)
            anchors = np.clip(anchors, 0, model.size-1)
            return np.column_stack((anchors, np.zeros((count, 2))))

        loads = getattr(self, "_loads", (0., 0.))
        fit = _MechanicalFit(model, detected, count, loads)
        parameters = fit.solve(fit.initial, iterations=12)
        packets = fit.packets(parameters)
        if model.repair(packets):
            parameters = fit.solve(parameters, iterations=12)
        beats = parameters[:5*count].reshape(count, 5)[:, :3].copy()
        beats[:, 1:] = np.clip(beats[:, 1:], -1, 1)
        beats[:, 0] = np.clip(beats[:, 0], 0, model.size-1)
        for i in range(1, count):
            beats[i, 0] = max(beats[i, 0], beats[i-1, 0] + 90)
        load, recovery = loads
        for _, contraction, duration in beats:
            load = 0.78*load + 0.22*contraction
            recovery = 0.61*recovery + 0.39*duration
        self._loads = load, recovery
        return beats


import numpy as np
from scipy import linalg


class _MechanicalFit:
    """Fit a sequence of packet pairs with a single load-state trajectory."""

    def __init__(self, model, detected, count, loads):
        self.model = model
        self.count = count
        self.echoes = len(detected) - 2*count
        self.modes = np.asarray(detected, dtype=float)[:, 0].astype(int)
        self.modes = (2*self.modes[:, None] + [0, 1, 0, 1]).ravel()
        self.echo_parent = np.array([
            np.argmin(abs(np.asarray(detected[:2*count:2])[:, 1] - (row[1]-55)))
            for row in detected[2*count:]
        ], dtype=int)
        self.width = 5*count + 3*self.echoes
        self.initial = np.zeros(self.width)
        load, recovery = loads
        for i in range(count):
            _, c0, a0, q0 = detected[2*i]
            _, c1, a1, q1 = detected[2*i+1]
            g = max((a0 + a1/0.70)*0.5, 0.55)
            a = (a0/g-1)/0.36
            b = (c1-c0-56+5*a)/12
            s = np.clip((a-0.30*load-0.10*recovery)/0.60, -1., 1.)
            d = np.clip((b-0.23*recovery+0.12*load)/0.65, -1., 1.)
            r = c0-15+5*s-2*d-4*load+3*recovery
            p = np.clip((q0*a0 + q1*a1) / max(a0*a0+a1*a1, 0.10), -1., 1.)
            self.initial[5*i:5*i+5] = r, s, d, np.clip(g, 0.78, 1.29), p
            load = 0.78*load + 0.22*s
            recovery = 0.61*recovery + 0.39*d
        for i, (_, c, a, q) in enumerate(detected[2*count:]):
            self.initial[5*count+3*i:5*count+3*i+3] = c, a, q/max(a, 0.1)

        unit = np.eye(self.width)
        jr, js, jd, jg, jp = unit[:5*count].reshape(count, 5, -1).transpose(1, 0, 2)
        jl = np.zeros_like(jr)
        ju = np.zeros_like(jr)
        for i in range(1, count):
            jl[i] = 0.78*jl[i-1] + 0.22*js[i-1]
            ju[i] = 0.61*ju[i-1] + 0.39*jd[i-1]
        self.ja = 0.60*js + 0.30*jl + 0.10*ju
        jb = 0.65*jd + 0.23*ju - 0.12*jl
        jc0 = jr - 5*js + 2*jd + 4*jl - 3*ju
        jc1 = jc0 + 12*jb - 5*self.ja
        self.a0 = 0.30*loads[0]*0.78**np.arange(count) + 0.10*loads[1]*0.61**np.arange(count)
        b0 = 0.23*loads[1]*0.61**np.arange(count) - 0.12*loads[0]*0.78**np.arange(count)
        c0 = 15 + 4*loads[0]*0.78**np.arange(count) - 3*loads[1]*0.61**np.arange(count)
        c1 = c0 + 56 + 12*b0 - 5*self.a0
        echo_jac = unit[5*count:].reshape(self.echoes, 3, self.width)
        self.jcenter = np.vstack((np.stack((jc0, jc1), axis=1).reshape(-1, self.width),
                                  echo_jac[:, 0]))
        self.center_offset = np.r_[np.column_stack((c0, c1)).ravel(), np.zeros(self.echoes)]
        self.jorientation = np.vstack((np.repeat(jp, 2, axis=0), echo_jac[:, 2]))
        self.echo_amp = echo_jac[:, 1]
        self.jg = jg
        self.constraints = [
            (js, -1., 1., 0.017),
            (jd, -1., 1., 0.020),
            (jg, 0.85, 1.22, 0.009),
            (self.jorientation[::2][:count], -1., 1., 0.012),
            (np.diff(jp, axis=0), -0.29, 0.29, 0.018),
            (jr[[0]], 90., 135., 0.08),
            (jr[[-1]], model.size-160., model.size-125., 0.08),
            (np.diff(jr, axis=0), 108., 235., 0.10),
        ]
        if self.echoes:
            self.constraints.extend([
                (echo_jac[:, 2], -1., 1., 0.025),
                (self.echo_amp, 0.32, 0.82, 0.020),
            ])
        self.constraint_matrix = np.concatenate([rows/scale
                                                for rows, _, _, scale in self.constraints])
        self.lower = np.concatenate([np.full(len(rows), low/scale)
                                     for rows, low, _, scale in self.constraints])
        self.upper = np.concatenate([np.full(len(rows), high/scale)
                                     for rows, _, high, scale in self.constraints])

    def _physical(self, parameters, jacobian):
        center = self.jcenter @ parameters + self.center_offset
        orientation = self.jorientation @ parameters
        a = 0.36*(self.ja @ parameters + self.a0)
        g = parameters[3:5*self.count:5]
        ratio = np.column_stack((1+a, 0.70*(1-a)))
        amplitude = np.r_[(g[:, None]*ratio).ravel(), self.echo_amp @ parameters]
        if not jacobian:
            return center, amplitude, orientation
        da = 0.36*g[:, None]*self.ja
        jamp = np.stack((ratio[:, 0, None]*self.jg+da,
                         ratio[:, 1, None]*self.jg-0.70*da), axis=1)
        jamp = np.vstack((jamp.reshape(-1, self.width), self.echo_amp))
        return center, amplitude, orientation, jamp

    def packets(self, parameters):
        center, amplitude, orientation = self._physical(parameters, False)
        return np.column_stack((self.modes[::4]//2, center,
                                amplitude, amplitude*orientation))

    def _loss(self, parameters, jacobian):
        physical = self._physical(parameters, jacobian)
        center, amplitude, orientation = physical[:3]
        indices = np.floor(center).astype(int)
        f = center - indices
        rows = (indices[:, None] + [0, 0, 1, 1]).ravel()
        values = np.column_stack((amplitude, amplitude*orientation))
        weights = np.column_stack(((1-f)[:, None]*values, f[:, None]*values)).ravel()
        lag = (rows[:, None] - rows) % self.model.length
        gram = self.model.gram[self.modes[:, None], self.modes, lag]
        statistic = self.model.match[self.modes, rows % self.model.length]
        difference = gram @ weights - statistic
        constraint = self.constraint_matrix @ parameters
        exceedance = constraint - np.clip(constraint, self.lower, self.upper)
        loss = weights @ (difference-statistic) + exceedance @ exceedance
        if not jacobian:
            return loss

        jamp = physical[3]
        jvalue = np.stack((jamp, orientation[:, None]*jamp +
                           amplitude[:, None]*self.jorientation), axis=1)
        jshift = self.jcenter[:, None, :] * values[..., None]
        derivative = np.concatenate(((1-f)[:, None, None]*jvalue-jshift,
                                     f[:, None, None]*jvalue+jshift), axis=1)
        derivative = derivative.reshape(-1, self.width)
        active = self.constraint_matrix[exceedance != 0]
        gradient = derivative.T @ difference + self.constraint_matrix.T @ exceedance
        hessian = derivative.T @ (gram @ derivative) + active.T @ active
        return loss, gradient, hessian

    def solve(self, initial, iterations):
        parameters = initial.copy()
        for _ in range(iterations):
            loss, gradient, hessian = self._loss(parameters, True)
            hessian.flat[::self.width+1] += 0.15
            step = linalg.solve(hessian, -gradient, assume_a="pos")
            if np.max(abs(step)) < 0.0004:
                break
            accepted = False
            for fraction in (1., 0.5, 0.25, 0.125, 0.0625, 0.03125):
                candidate = parameters + fraction*step
                if self._loss(candidate, False) < loss:
                    parameters = candidate
                    accepted = True
                    break
            if not accepted:
                break
        return parameters
PY

# === item_20 ===
python3 - <<'PY'
p='nets/decoder.py'
s=open(p).read()
a=s.index('    def detect(self, count):')
b=s.index('    def _pick(',a)
s=s[:a]+'''    def detect(self, count):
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
        valid = ((separation >= 91) & (separation <= 251) &
                 (next_centers[:, None] > next_centers))
        best = np.where((centers >= 90) & (centers <= 163), scores, -np.inf)
        paths = []
        for _ in range(count-1):
            options = np.where(valid, best[None, :], -np.inf)
            index = options.argmax(axis=-1)
            best = scores + options[np.arange(len(index)), index]
            paths.append(index)
        best = np.where((self.size-centers >= 94) & (self.size-centers <= 154),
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
''' +s[a+len('    def detect(self, count):')+1:b]+s[b:]
s=s.replace('        self._refine(packets, 2)\n        residual = self._residual(packets)\n','        self._refine(packets, 2)\n        self._add_reflections(packets, count)\n        return packets\n\n    def _add_reflections(self, packets, count):\n        positions = np.arange(self.size)\n        residual = self._residual(packets)\n')
s=s.replace('        self._refine(packets, 3)\n        return packets','        self._refine(packets, 3)')
open(p,'w').write(s)
PY

# === item_27 ===
cp nets/decoder.py /tmp/packet_baseline.py
cp nets/ODE_solver.py /tmp/estimator_baseline.py
python3 - <<'PY'
p='nets/decoder.py'
s=open(p).read()
s=s.replace('response, self._receiver_settings = _calibrate(\n            quiet, kernel, banks, previous, noise\n        )','model_input = _calibrate(quiet, kernel, banks, previous, noise)\n        response, self._receiver_settings = model_input[:2]')
s=s.replace('model = _Packets(radar, response, noise)\n        packets', 'model = _Packets(radar, response, noise)\n        model.calibration = model_input[1:]\n        packets')
s=s.replace('if previous is None else previous.copy())','if previous is None else previous[0].copy())')
# Store the live settings and covariance together so that the estimator can
# refine calibration in place while keeping it owned by the decoder.
s=s.replace('previous = getattr(self, "_receiver_settings", None)','previous = getattr(self, "_calibration_state", None)')
s=s.replace('model.calibration = model_input[1:]','model.calibration = model_input[1:]\n        self._calibration_state = model_input[1:3]')
s=s.replace('    return response, settings','''    selected = np.arange(20).reshape(2, 5, 2)[:, banks].ravel()
    retained = np.setdiff1d(np.arange(20), selected)
    covariance = np.zeros((20, 20))
    covariance[np.ix_(selected, selected)] = linalg.solve(
        gram, np.eye(len(gram)), assume_a="pos")
    if previous is not None:
        covariance[np.ix_(retained, retained)] = previous[1][np.ix_(retained, retained)]
    return response, settings, covariance, kernel, derivative''')
s=s.replace('        basis = np.zeros((4, radar.shape[0], self.length))','''        self.set_response(response)
        self.update(radar)

    def set_response(self, response):
        self.response = response.reshape(4, *response.shape[-2:])
        basis = np.zeros((4, self.radar.shape[0], self.length))''')
s=s.replace('        self.gram = fft.irfft(products, n=self.length)\n        self.update(radar)','        self.gram = fft.irfft(products, n=self.length)')
s=s.replace('    def update(self, radar):\n        padded = np.zeros((radar.shape[0], self.length))\n        padded[:, self.offset:self.offset+self.size] = radar\n        data = self.whiten(fft.rfft(padded))','''    def _spectrum(self, data):
        padded = np.zeros((data.shape[0], self.length))
        padded[:, self.offset:self.offset+self.size] = data
        return self.whiten(fft.rfft(padded))

    def update(self, radar):
        self.cleaned = radar
        self.data = self._spectrum(radar)
        data = self.data''')
a=s.index('    def repair(self, packets):')
s=s[:a]+'''    def calibration_design(self, packets):
        settings, covariance, kernel, derivative = self.calibration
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

'''+s[a:]
open(p,'w').write(s)
p='nets/ODE_solver.py'
s=open(p).read()
s=s.replace('        beats = parameters[:5*count]', '''        parameters = fit.refine_calibration(parameters)
        if model.repair(fit.packets(parameters)):
            parameters = fit.solve(parameters, iterations=7)
        beats = parameters[:5*count]''')
s=s.replace('def _loss(self, parameters, jacobian):','def _loss(self, parameters, jacobian, calibration=False):')
s=s.replace('        return loss, gradient, hessian','''        if calibration:
            return gradient, hessian, rows, derivative
        return loss, gradient, hessian''')
a=s.index('    def solve(self, initial, iterations):')
s=s[:a]+'''    def refine_calibration(self, parameters):
        model = self.model
        _, covariance, _, _ = model.calibration
        gradient, hessian, indices, derivative = self._loss(
            parameters, True, calibration=True)
        gram, innovation, cross = model.calibration_design(self.packets(parameters))
        cross = derivative.T @ cross[self.modes, :, indices % model.length]
        hessian.flat[::self.width+1] += 0.15
        factor = linalg.cho_factor(hessian)
        projected = linalg.cho_solve(factor, cross)
        prior = linalg.solve(covariance, np.eye(len(covariance)), assume_a="pos")
        posterior_factor = linalg.cho_factor(prior + gram - cross.T @ projected)
        posterior = linalg.cho_solve(posterior_factor, np.eye(len(covariance)))
        change = posterior @ (innovation + cross.T @ linalg.cho_solve(factor, gradient))
        updated = parameters - linalg.cho_solve(factor, gradient + cross @ change)
        model.refine_response(change, posterior)
        return self.solve(updated, iterations=8)

'''+s[a:]
open(p,'w').write(s)
PY

# === item_35 ===
python3 - <<'PY'
p='nets/decoder.py'
s=open(p).read()
a=s.index('        difference = np.diff(quiet')
b=s.index('    def filter(',a)
s=s[:a]+'''        length = quiet.shape[-1]
        taper = signal.windows.tukey(length, alpha=0.12)
        spectrum = fft.rfft(signal.detrend(quiet, axis=-1)*taper, axis=-1)
        omega = 2 * np.pi * fft.rfftfreq(length)
        smoothed = _smoothing(omega)
        normalization = taper @ taper
        low = (omega >= 0.06) & (omega <= 0.80)
        high = (omega >= 1.85) & (omega < np.pi)
        receiver_power = np.mean(abs(spectrum[:, high])**2, axis=-1) / normalization
        samples = spectrum[:, low]
        covariance = (samples @ samples.conj().T).real / (normalization*low.sum())
        smoothing = np.mean(smoothed[low])
        difference_power = (2-2*np.cos(omega))**2
        leak = (np.sum(difference_power*smoothed) / np.sum(difference_power))
        difference = np.diff(quiet, n=2, axis=-1)
        broadband_power = np.mean(difference**2, axis=-1) / 6
        for _ in range(2):
            scale = np.sqrt(np.maximum(receiver_power, 0.22**2))
            standardized = covariance / (scale[:, None]*scale) - np.eye(len(scale))
            values, vectors = linalg.eigh(
                standardized, subset_by_index=(len(scale)-4, len(scale)-1))
            motion = (scale[:, None]*vectors *
                      np.sqrt(np.maximum(values, 0)/smoothing))
            # Debias the high-frequency variance with the power attributable
            # to the motion factors, then use the broader variance estimate.
            power = broadband_power - leak*np.sum(motion**2, axis=-1)
            receiver_power = 0.7*np.clip(power, receiver_power*0.75,
                                         receiver_power*1.25) + 0.3*receiver_power
        self.scale = scale
        self.motion = motion

'''+s[b:]
s=s.replace('        self.response = response.reshape(4, *response.shape[-2:])\n        self.noise', '        self.noise',1)
s=s.replace('        settings, covariance, kernel, derivative = self.calibration\n        waveforms', '        _, _, kernel, derivative = self.calibration\n        waveforms')
open(p,'w').write(s)
p='nets/ODE_solver.py'
s=open(p).read()
s=s.replace('        beats[:, 0] = np.clip(beats[:, 0], 0, model.size-1)\n        for i in range(1, count):\n            beats[i, 0] = max(beats[i, 0], beats[i-1, 0] + 90)','''        last_limit = model.size-125
        if last_limit >= 90*count:
            beats[0, 0] = np.clip(beats[0, 0], 90, 135)
            beats[-1, 0] = max(beats[-1, 0], model.size-160)
            lower = 90.
            for i in range(count):
                upper = last_limit - 90*(count-i-1)
                beats[i, 0] = np.clip(beats[i, 0], lower, upper)
                lower = beats[i, 0] + 90
        else:
            beats[:, 0] = np.clip(beats[:, 0], 0, model.size-1)''')
# Clarify the purpose of the two dense systems and the bounded fit.
s=s.replace('        gram, innovation, cross = model.calibration_design(self.packets(parameters))','''        gram, innovation, cross = model.calibration_design(self.packets(parameters))
        # Marginalize the beat parameters so calibration cannot absorb
        # gain or timing changes that are already explained by the beats.''')
open(p,'w').write(s)
PY

# === item_41 ===
python3 - <<'PY'
from pathlib import Path
p=Path('nets/decoder.py')
s=p.read_text()
baseline=Path('/tmp/packet_baseline.py').read_text()
key='    def __init__(self, quiet):'
end='    def filter('
s=s[:s.index(key)]+baseline[baseline.index(key):baseline.index(end)]+s[s.index(end):]
s=s.replace('centers <= 163', 'centers <= 165').replace('separation >= 91', 'separation >= 88').replace('separation <= 251','separation <= 255')
s=s.replace('self.size-centers <= 154','self.size-centers <= 160')
s=s.replace('first[90:164] = value[90:164]','first[90:166] = value[90:166]')
s=s.replace('(253, 0)', '(255, 0)').replace('253-91+1','255-88+1').replace('index - 253','index - 255')
s=s.replace('self.size-154','self.size-160')
p.write_text(s)
p=Path('nets/ODE_solver.py')
s=p.read_text()
s=s.replace('''        self.echo_parent = np.array([
            np.argmin(abs(np.asarray(detected[:2*count:2])[:, 1] - (row[1]-55)))
            for row in detected[2*count:]
        ], dtype=int)
''','')
p.write_text(s)
PY

# === item_43 ===
python3 - <<'PY'
from pathlib import Path
p=Path('nets/decoder.py')
s=p.read_text().replace('''    gram = np.eye(len(design)) * 1e-7
    rhs = np.zeros(len(design))''','''    prior = np.tile([1., 0.75], len(design)//2)
    gram = np.diag(prior)
    rhs = np.tile([1., 0.], len(design)//2)''')
s=s.replace('''        interference = np.mean(np.diff(window, n=2, axis=-1)**2, axis=-1)''','''        nominal = 1.2 * (kernel[0, 0] + sign*kernel[1, 0])
        residual = window - active[:, None]*nominal
        interference = np.mean(np.diff(residual, n=2, axis=-1)**2, axis=-1)''')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
import hashlib
for p in Path('nets').glob('*.py'):
    b = p.read_bytes()
    marker = b'# EDIT BELOW\n'
    before = b.split(marker)[0] + (marker if marker in b else b'')
    print(p, len(b), hashlib.sha256(before).hexdigest())
PY

# === item_51 ===
python3 - <<'PY'
from pathlib import Path
p=Path('nets/decoder.py')
s=p.read_text()
s=s.replace('''        model_input = _calibrate(quiet, kernel, banks, previous, noise)
        response, self._receiver_settings = model_input[:2]
        self._epoch = epoch + 1
        model = _Packets(radar, response, noise)
        model.calibration = model_input[1:]
        self._calibration_state = model_input[1:3]''','''        response, settings, covariance, derivative = _calibrate(
            quiet, kernel, banks, previous, noise
        )
        self._epoch = epoch + 1
        model = _Packets(radar, response, noise)
        model.calibration = settings, covariance, kernel, derivative
        self._calibration_state = settings, covariance''')
s=s.replace('    return response, settings, covariance, kernel, derivative',
            '    return response, settings, covariance, derivative')
p.write_text(s)
p=Path('nets/ODE_solver.py')
s=p.read_text().replace('self.constraints', 'constraints')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
from hashlib import sha256
expected = {
    '__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
    'ODE_solver.py': '9eb6aaacdb6158de4c4f8eb75e403ed02cc0206297070cda2fd69c2958068d1a',
    'decoder.py': 'b5c35b830d62071c448f940625a554fbe66a104f5df0c2b28c752e7152bb7484',
    'equations.py': '2a6d473ca8565bd976e61cd9424b7182db434123f72475386d9f3177eb4fec2f',
    'ode_params.py': 'cea0c4c3e6ff40de38146dfdf332951d664cbfea5b66746543ad0f91f020d72d',
    'readout.py': '401629bc9e287b6bb4658dfdfe456eeee4da3c37374cab154ff55af5bcae5c43',
}
for filename, digest in expected.items():
    p = Path('nets') / filename
    source = p.read_bytes()
    marker = b'# EDIT BELOW\n'
    preserved, sep, _ = source.partition(marker)
    assert sha256(preserved + sep).hexdigest() == digest
    assert p.is_file() and not p.is_symlink() and len(source) <= 1048576
print('Source integrity OK')
PY

# === item_65 ===
python3 - <<'PY'
from pathlib import Path
p = Path('nets/ODE_solver.py')
s = p.read_text()
s = s.replace('''        last_limit = model.size-125
        if last_limit >= 90*count:''', '''        last_limit = model.size-125
        # Leave room for rounding when epoch offsets are added to the anchors.
        minimum_gap = 90.00001
        if last_limit >= minimum_gap*count:''')
s = s.replace('last_limit - 90*(count-i-1)', 'last_limit - minimum_gap*(count-i-1)')
s = s.replace('lower = beats[i, 0] + 90', 'lower = beats[i, 0] + minimum_gap')
p.write_text(s)
PY
