"""Joint photometric calibration and pulse reconstruction for a binned sensor."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import maximum_filter1d
from scipy.optimize import least_squares


def basis(n):
    return CubicSpline(np.linspace(0, 299, n), np.eye(n), bc_type="natural")(np.arange(300))


def fit(X, w, z, penalty):
    # X can be shared or batched. Final axis of z is the observation axis.
    A = X.swapaxes(-1, -2) * w[..., None, :]
    return np.linalg.solve(A @ X + np.diag(penalty), A @ z[..., None])[..., 0]


def smooth(y, w, dof=45):
    b = basis(dof)
    return b @ fit(b, w, y, np.full(dof, 0.035))


def zscore(a):
    return (a - a.mean()) / max(a.std(), 1.0e-8)


def persistence(H, lag):
    H = H.copy()
    for i in range(1, len(H)):
        H[i] += lag[i] * (H[i - 1] - H[i])
    return H


def harmonic(raw, w, H):
    # Coarse chirp search followed by variable-phase, variable-amplitude fit.
    t = (np.arange(300) - 150) / 30
    y = raw - smooth(raw, w, 12)
    slopes = np.arange(-0.15, 0.151, 0.01)
    spectra = np.fft.fft((w * y)[None] * np.exp(-1j * np.pi * slopes[:, None] * t**2), n=1500)
    j, k = np.unravel_index(np.abs(spectra[:, 38:135]).argmax(), (len(slopes), 97))
    theta = np.pi * (2 * (k + 38) * 0.02 * t + slopes[j] * t * t)
    theta += np.angle(np.sum(w * y * np.exp(-1j * theta)))
    # Periodic shape plus a smooth residual baseline. Penalize rapid changes
    # in angular velocity and in pulsatile amplitude during frame loss.
    P = basis(13)
    A = basis(11)
    D = basis(8)
    scale = np.std(y[w > 0])
    y = raw / max(scale, 0.1)
    init = np.r_[np.zeros(13), np.full(11, 1.29), np.zeros(6 + 8)]
    prior = np.zeros((11 + 9 + 6 + 8, len(init)))
    prior[:11, :13] = 0.5 * np.diff(np.eye(13), 2, axis=0)
    prior[11:20, 13:24] = .52 * np.diff(np.eye(11), 2, axis=0)
    prior[20:26, 24:30] = np.diag([.7, 1., 3., .7, 1., 3.])
    prior[26:, 30:] = 0.18 * np.eye(8)

    def model(z):
        angle = theta + P @ z[:13]
        amp = A @ z[13:24]
        a = angle[:, None] * np.arange(2, 5)
        co, si = np.cos(a), np.sin(a)
        R = np.column_stack([co, si])
        dR = np.column_stack([-si, co]) * [2, 3, 4, 2, 3, 4]
        shape = np.cos(angle) + R @ z[24:30]
        der = -np.sin(angle) + dR @ z[24:30]
        wave = amp * shape
        J = np.column_stack([P * (amp * der)[:, None], A * shape[:, None], R * amp[:, None]])
        return wave, J

    def fun(z):
        return np.r_[(H @ model(z)[0] + D @ z[30:] - y) * np.sqrt(w), prior @ z]

    def jac(z):
        return np.vstack([np.column_stack([H @ model(z)[1], D]) * np.sqrt(w[:, None]), prior])

    res = least_squares(fun, init, jac=jac, max_nfev=25, ftol=1e-6, method="lm")
    return zscore(model(res.x)[0])


def local_rates(batch):
    # Interpolate spectral peaks on a one bpm grid for sub-bin precision.
    frames = np.lib.stride_tricks.sliding_window_view(batch, 120, axis=1)[:, ::30]
    centered = frames - frames.mean(-1, keepdims=True)
    power = np.abs(np.fft.rfft(centered * np.hanning(120), 1800)) ** 2
    k = power[..., 40:181].argmax(-1) + 40
    left, mid, right = np.take_along_axis(
        power, k[..., None] + np.arange(-1, 2), axis=-1
    ).transpose(2, 0, 1)
    offset = (right - left) / np.maximum(2 * (2 * mid - left - right), 1e-10)
    return np.clip(k + offset, 40, 180)


def refine(codec, pulse, extended=False):
    """Optimize discrete moves, then project to a reachable sequence."""
    import torch
    book = codec.codebook.weight
    pos = torch.arange(75)
    x = torch.tensor(pulse, dtype=torch.float32, requires_grad=True)

    def scores():
        y = (x - x.mean()) / x.std(correction=0)
        return 2 * codec.encoder(y[None]) @ book.T - book.square().sum(1)

    affinity = scores().detach()
    base = affinity.argmax(1)
    delta = (book[base, None] - book).square().mean(2) / book.var(correction=0)
    rank = (affinity - 5 * delta).topk(6 if extended else 4, dim=1).indices
    anchor = local_rates(pulse[None])
    scale = np.mean(np.diff(pulse)**2)

    # Approximate spectral displacement from the local power derivative.
    clock = np.arange(120)*2*np.pi/1800
    phasor = np.exp(1j * anchor.T * clock) * np.hanning(120)
    op = np.zeros((300, 7, 3), complex)
    for j, row in enumerate(phasor):
        f = row[:, None] * (1j*clock[:, None])**np.arange(3)
        op[j*30:j*30+120, j] = f - f.mean(0)
    proj = op.reshape(300, -1).view(float)

    @torch.no_grad()
    def cost(labels):
        y = codec.decoder(book[labels].reshape(-1, 16)).double().numpy()
        y -= y.mean(1, keepdims=True)
        y /= y.std(1, keepdims=True)
        a, b, c = (y @ proj).view(complex).reshape(-1,7,3).transpose(2,0,1)
        dr = (a.conj()*b).real / np.maximum(-(b.conj()*b+a.conj()*c).real, .1)
        err = y - pulse
        return (np.mean(err**2, 1) + .31*np.mean(np.diff(err,axis=1)**2,1)/scale
                + (.49 if extended else .34)*np.mean(dr**2,1) + .46*delta[pos,labels].mean(1).numpy())

    target = base.clone()
    best = cost(target[None])[0]
    for _ in range(5):
        j, k = torch.where(rank != target[:, None])
        trial = target.repeat(len(j), 1)
        trial[torch.arange(len(j)), j] = rank[j,k]
        loss = cost(trial)
        n = loss.argmin()
        if loss[n] >= best:
            break
        target, best = trial[n], loss[n]
    # A damped projection per active decision surface. Recheck actual codes
    # because moving a token can also move its neighbors across a boundary.
    history = {}
    for _ in range(28):
        z = scores()
        labels = z.detach().argmax(1)
        history[tuple(labels.tolist())] = x.detach().double().numpy()
        if torch.equal(labels, target):
            break
        other = z.detach().clone()
        other[pos,target] = -torch.inf
        competitor = other.argmax(1)
        gap = z[pos,competitor] - z[pos,target] + .045
        violation = gap.clamp_min(0)
        energy = violation.square().sum()
        grad, = torch.autograd.grad(energy, x)
        with torch.no_grad():
            x -= (2.6 * energy / grad.square().sum().clamp_min(1e-10)) * grad
    return list(history.values())[cost(torch.tensor(list(history))).argmin()]


def unmix(rgb, blur, response):
    # The flux redistribution on the open grid has a fixed eigenbasis.
    D = np.diff(np.eye(8), axis=0)
    ev, U = np.linalg.eigh(D.T @ D)
    eig = (ev[:, None] + ev).ravel()
    E = np.kron(U, U)
    valid = np.isfinite(rgb[:, 0, 0, 0])
    data = np.where(valid[:, None, None, None], rgb.astype(float), 0.5).reshape(-1, 64, 3)
    data = E @ ((E.T @ data) / (1 - blur[:, None, None] * eig[:, None]))
    od = -1000 * np.log(np.clip(data, 0.08, 1.2))
    od -= np.median(od[valid], axis=0)
    od[~valid] = 0
    grey, blood, gloss = (
        od @ np.linalg.inv(np.array([[1., 1., 1.], response, [1., 0., -1.]]))
    ).transpose(2, 0, 1)
    # A rail in one footprint also compromises the inverse of its neighbors.
    shade = grey - np.median(grey, axis=1, keepdims=True)
    a = np.maximum(abs(shade) / 29, abs(gloss) / 18)
    a = maximum_filter1d(a, size=3, axis=0)
    weights = valid[:, None] / (1 + a**6)
    return blood, gloss, weights


def pressure(rate, command, start):
    """Occupancy and sensitivity to the tile's refill rate, in inverse seconds."""
    q, dq = start, np.zeros_like(rate)
    off = np.exp(-rate / 30)
    on = np.exp(-1 / 6)
    states = []
    for load in command:
        if load:
            q, dq = 1 + (q - 1) * on, dq * on
        else:
            q = q * off
            dq = off * dq - q / 30
        states.append((q, dq))
    return np.array(states).transpose(1, 0, 2)


def coherent(light, camera, drift, w):
    """Denoise well-supported spectral lines in the measured illumination."""
    from scipy.optimize import minimize_scalar
    t = np.arange(len(w)) * (2*np.pi/30)
    osc = np.column_stack([t, t])
    def eval_line(f):
        basis = np.column_stack([drift, camera @ np.cos(osc * f + [0, np.pi/2])])
        coef = np.linalg.solve((basis.T * w) @ basis + 1e-5*np.eye(basis.shape[1]),
                               (basis.T * w) @ y)
        fit = basis @ coef
        return np.sum(w * (fit-y)**2), fit

    result = []
    for y in light.T:
        high = y - drift @ np.linalg.lstsq(drift * w[:,None], y*w,rcond=None)[0]
        freq = np.argmax(abs(np.fft.rfft(high * w, n=3000))[45:375]) + 45
        bounds = ((freq-7)/100, (freq+7)/100)
        best = minimize_scalar(lambda f: eval_line(f)[0],bounds=bounds,method='bounded')
        loss, pred = eval_line(best.x)
        strength = np.clip(1 - loss / max((w*high**2).sum(), 1.e-8), 0., 1.)
        result.append(y + min(1., 1.6 * strength) * (pred-y))
    return np.array(result).T


def measure(front, rgb, reference, response, lag):
    y, gloss, mask = unmix(rgb, front.blur, response)
    skin = ~reference.ravel()
    e = front.epoch
    if e == 0:
        front.rest = 6. * skin
        front.loaded = 4. * skin
        front.state = np.zeros(64)
    B, L = front.rest, front.loaded
    rate = np.full(64, .78)
    x, z = np.mgrid[-1:1:8j, -1:1:8j].reshape(2, -1)
    surf = np.stack([x*0+1, x, z, x*z, x*x-.43, z*z-.43], 1)
    camera = persistence(np.eye(300), lag)
    vessel = persistence(np.eye(300), front.hold)
    kernel = camera @ vessel
    drift = camera @ basis(7)
    fixed = np.concatenate((np.broadcast_to(drift, (64, *drift.shape)), gloss.T[..., None]), 2)
    w = mask.copy()
    nuisance = np.zeros_like(y)
    pulse = np.zeros(300)
    light = np.zeros_like(y)
    # Alternate a field-marginalized pulse with per-tile variable projection.
    # The site fit uses the full camera operator on the changing amplitude.
    # In the frame fit only, lag across a gain transition is linearized.
    for iteration in range(16):
        if e == 2 or not iteration:
            q, dq = pressure(rate, front.command, front.state)
            load_dc = -32 * (camera @ q) * skin
        if not iteration:
            y -= np.median((y-load_dc)[mask.sum(1)>0], axis=0)
        amp = B + (L-B) * q
        v = vessel @ pulse
        correction = camera @ (amp * v[:, None]) - amp * (camera @ v)[:, None]
        design = np.concatenate((np.broadcast_to(surf, (300, 64, 6)), amp[..., None]), 2)
        coef = fit(design, w, y - nuisance - load_dc - correction, [.001]*6 + [.01])
        light = coef[:, :6] @ surf.T
        raw = coef[:, -1]
        confidence = (w * amp**2).sum(1)
        confidence /= max(np.median(confidence), 1.)
        if iteration in (3, 8, 12, 15):
            pulse = harmonic(raw, confidence, kernel)
        elif iteration < 3:
            # Use a broad smooth initializer until optical color is identified.
            pulse = zscore(smooth(raw - smooth(raw, confidence, 10), confidence, 83))

        v = vessel @ pulse
        predicted = load_dc + camera @ (amp * v[:, None])
        if iteration>=3:
            light = fit(surf, w, y - nuisance - predicted, [.001]*6) @ surf.T
        if iteration>=12:
            # Anchor the response after subtracting illumination inferred only
            # from the passive pads, to avoid trading a pulse for a spatial mode.
            pad = ~skin
            lamps = fit(surf[pad], w[:, pad], (y - nuisance)[:, pad], [.006]*6)
            light = lamps @ surf.T
        if e == 2:
            jac = camera @ (dq * ((L-B) * v[:, None] - 32*skin))
        else:
            jac = camera @ ((q if e else 1-q) * v[:, None]) * skin
        local = np.concatenate((fixed, jac.T[..., None]), 2)
        beta = fit(local, w.T, (y - light - predicted).T, [.04]*7 + [9., 1.])
        updated = drift @ beta[:, :7].T + gloss * np.clip(beta[:, 7], -1., 1.)
        if iteration>=12:
            updated[:, ~skin] = nuisance[:, ~skin]
        nuisance = updated
        step = beta[:, -1]
        if e == 0:
            B = np.clip(B + step, .01, 11.99) * skin
        elif e == 1:
            L = np.minimum(B, np.maximum(.01, L+step)) * skin
        else:
            new = np.clip(rate + step, .15, 3.)
            step = new - rate
            rate = new
        residual = y - light - predicted - nuisance - jac * step
        w = mask / (1 + (residual / (5 if iteration < 4 else 2.8))**2)**2
    if e == 1:
        # Under compression the weak pulse is particularly sensitive to
        # extrapolated pad noise. Measure how much of the fitted AC response
        # depends on incoherent light, in physical (uncentered) coordinates.
        lamps[:, 0] -= .43 * (lamps[:, 4] + lamps[:, 5])
        narrow = coherent(lamps, camera, drift, w[:, pad].mean(1))
        narrow[:, 0] += .43 * (narrow[:, 4] + narrow[:, 5])
        change = fit(local, w.T, (light - narrow @ surf.T).T,
                     [.04]*7 + [9., 1.])[:, -1]
        # Shrink the entire correction field when its power is consistent
        # with small broadband variations in the illuminant.
        power = np.mean(change[skin]**2)
        adjustment = change * max(0., 1 - .04**2 / max(power, 1e-10))
        L = np.minimum(B, np.maximum(.01, L + adjustment)) * skin
    front.state = q[-1]
    front.rest, front.loaded = B, L
    gain = [B, L, -12*np.expm1(-rate)][e]
    gain = np.clip(gain, .001, 11.999)
    # Tile estimates of the camera-filtered drive with a common posterior
    # contribution where there is little evidence. Each tile's residual
    # corrects the fitted drive in proportion to its optical sensitivity.
    den = np.maximum((w * amp**2).sum(1), 1.)
    filtered = kernel @ pulse
    corrected = filtered[:, None] + residual * w * amp * skin.sum() / den[:, None]
    traces = np.zeros_like(corrected)
    traces[:, skin] = corrected[:, skin]
    traces[:, np.flatnonzero(~skin)[:4]] = np.c_[front.hold, confidence, raw, pulse]
    return traces.reshape(300,8,8), np.log(gain / (12-gain)).reshape(8,8)


def estimate(codec, traces, gain, lag):
    data = traces.reshape(300, -1)
    g = gain.ravel()
    hold, confidence, raw, prior = data[:, g == 0][:,:4].T
    pooled = data @ g / g.sum()
    kernel = persistence(persistence(np.eye(300), hold), lag)
    updated = harmonic(.55 * raw + .45 * pooled, confidence, kernel)
    pulse = zscore(.25 * prior + .75 * updated)
    x = refine(codec, pulse)
    # Resolve difficult timing errors by increasing the size of the local
    # neighborhood and checking the actual, rather than linearized, shift.
    from bench import read_signal
    y = read_signal(codec, x)[0]
    desired = local_rates(pulse[None])
    mismatch = np.mean(abs(local_rates(y[None])-desired))
    # Reserve the wider search for cameras attenuating the Nyquist
    # response by at least half, where timing cues are poorly resolved.
    attenuation = np.mean((1 - lag) / (1 + lag))
    if attenuation < .5 and mismatch > .06:
        other = refine(codec, pulse, extended=True)
        check = read_signal(codec, other)[0]
        if np.mean(abs(local_rates(check[None])-desired)) < mismatch:
            return other
    return x
