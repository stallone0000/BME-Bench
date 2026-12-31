import numpy as np
from scipy.linalg import block_diag
from scipy.fft import dct, idct


def clean_data(y):
    c, t = y.shape
    t //= 2
    P = np.eye(c) - 1 / c
    cov = np.cov(y[:, :t])
    noise = np.sqrt(np.median(cov.diagonal()))
    D, U = np.linalg.eigh(0.48 * cov + 0.52 * np.eye(c) * noise**2)
    W = (U / np.sqrt(D)) @ U.T @ P
    data = y[:, t:]
    data = data - np.median(data, axis=0)
    return data, W, noise


def smooth(y):
    freq = np.arange(y.shape[1])
    return idct(dct(y, norm="ortho") / (1 + (freq / 13.0) ** 10), norm="ortho")


def transient_mask(data, noise):
    # Reject short high-amplitude events with localized high-frequency energy.
    n = data.shape[1]
    x = np.arange(n)
    diff = x[:, None] - x
    shapes = np.vstack([np.exp(-0.5 * (diff / w) ** 2) for w in (0.7, 1.4, 2.2)])
    hi = shapes - smooth(shapes)
    hi /= np.linalg.norm(hi, axis=1, keepdims=True)
    scores = np.abs(data @ hi.T)
    loc = scores.argmax(1)
    strength = scores.max(1)
    return (strength[:, None] > 4.8 * noise) & (
        np.abs(x - loc[:, None] % n) <= np.array([2, 4, 6])[loc // n, None]
    )


def pursuit(dictionary, data, count):
    # Rank by explained multiframe energy, then exchange supports conditionally.
    atoms = dictionary / np.maximum(1.0e-9, np.linalg.norm(dictionary, axis=0))
    indices = []
    for iteration in range(count * 3):
        if len(indices) == count:
            indices.pop(0)
        if indices:
            q = np.linalg.qr(atoms[:, indices])[0]
            residual = data - q @ (q.T @ data)
            projection = q.T @ atoms
            den = np.maximum(0.18, 1 - (projection**2).sum(0))
        else:
            residual = data
            den = 1
        scores = ((atoms.T @ residual) ** 2).sum(1) / den
        indices.append(scores.argmax())
    return np.array(indices)


def prepare_sim_data(eeg_data, leadfield, xyz, evals, emodes):
    A = block_diag(*emodes)
    lam = evals.copy()
    lam[:, 0] = lam[:, 1]
    scale = np.sqrt(-1 / np.log(lam.ravel()))
    gain = leadfield @ A
    data, W, noise = clean_data(eeg_data)
    patches = np.hstack(
        [
            np.exp(-0.5 * s * s * evals.ravel()[:, None]) * A.T
            for s in [10, 13, 16, 19, 23]
        ]
    )
    patches /= np.linalg.norm(patches, axis=0)
    dictionary = W @ gain @ patches
    pred = np.zeros_like(data)
    # Detect transients through temporal innovation, retaining smooth high-gain peaks.
    valid = ~transient_mask(data, noise)
    base = smooth(np.where(valid, data, 0.4 * data))
    for _ in range(4):
        base = smooth(np.where(valid, data, base))
    for it in range(3):
        resid = data - pred
        resid -= np.median(resid, axis=0)
        limit = [10.0, 4.0, 3.3][it] * noise + np.abs(pred) * 0.35
        cleaned = (
            base
            if it == 0
            else smooth(
                pred
                + np.where(
                    (np.abs(resid) < limit)
                    & (valid | (np.abs(resid) < 2.6 * noise + 0.28 * np.abs(pred))),
                    resid,
                    0,
                )
            )
        )
        target = W @ cleaned
        idx = pursuit(dictionary, dct(target, norm="ortho")[:, :15], 4)
        F = patches[:, idx]
        B = W @ gain @ F
        coeff = np.linalg.solve(B.T @ B + 0.03 * np.eye(4), B.T @ target)
        pred = gain @ F @ coeff
    # Fit local propagation delays jointly, eliminating nuisance amplitudes.
    gradients = np.column_stack(
        [
            A.T @ ((A @ p)[:, None] * (xyz[xyz_idx] - xyz))
            for p, xyz_idx in zip(F.T, idx % len(xyz))
        ]
    )
    wg = W @ gain
    L = wg @ gradients
    left = np.linalg.solve(B.T @ B + 0.045 * np.eye(4), B.T)
    spatial = L - B @ (left @ L)
    deriv = np.repeat(np.gradient(coeff, axis=1), 3, axis=0)
    residual = target - B @ coeff
    mat = (spatial.T @ spatial) * (deriv @ deriv.T)
    rhs = np.sum((spatial.T @ residual) * deriv, axis=1)
    delays = np.linalg.solve(mat + 110 * np.eye(12), rhs).reshape(-1, 3)
    delays /= np.maximum(1.0, np.linalg.norm(delays, axis=1, keepdims=True) / 0.31)

    widths = np.array([10.0, 13.0, 16.0, 19.0, 23.0])[idx // len(xyz)]
    centers = idx % len(xyz)
    # Use the evolving source covariance, leaving final data fusion to the engine.
    modal = refine(wg, A, evals.ravel(), xyz, centers, widths, delays, target)
    forecast = gain @ modal
    cleaned = 0.55 * cleaned + 0.45 * forecast
    prior = np.column_stack([modal / np.sqrt(data.shape[1] * 0.32), F * 0.22])
    if prior.shape[1] > len(lam.ravel()):
        prior = np.linalg.qr(prior.T, mode="r").T
    return cleaned, W, prior * scale[:, None]


def refine(gain, A, lambdas, pos, centers, widths, delays, data):
    # Variable projection of source spectra. Pulse shapes remain free, while
    # direction and spatial extent are common across temporal frequencies.
    n = 96
    bands = 10
    omega = 2 * np.pi * np.arange(bands) / n
    y = np.fft.rfft(data, n=n, axis=1)[:, :bands].T / np.sqrt(n)
    z = pos[None, :, :] - pos[centers, None, :]
    transfer = gain @ A.T
    prior = widths.copy()
    for it in range(4):
        peak = A[centers] * np.exp(-0.5 * lambdas * widths[:, None] ** 2)
        peak /= np.linalg.norm(peak, axis=1, keepdims=True)
        profiles = peak @ A.T
        shifts = (z * delays[:, None, :]).sum(-1)
        phase = np.exp(-1j * omega[:, None, None] * np.clip(shifts, -9, 9))
        patterns = phase * profiles
        J = (patterns @ transfer.T).transpose(0, 2, 1)
        jt = J.conj().transpose(0, 2, 1)
        pinv = np.linalg.solve(jt @ J + 0.027 * np.eye(len(centers)), jt)
        pulse = (pinv @ y[:, :, None])[:, :, 0]
        if it == 3:
            break
        residual = y - (J @ pulse[:, :, None])[:, :, 0]
        slope = -widths[:, None] * lambdas * peak
        slope -= peak * (slope * peak).sum(1, keepdims=True)
        deriv = [phase * (slope @ A.T)]
        for j in range(3):
            deriv.append((-1j * omega[:, None, None]) * patterns * z[:, :, j])
        jac = np.concatenate(deriv, axis=1) * np.tile(pulse, (1, 4))[:, :, None]
        jac = (
            (jac.reshape(-1, A.shape[0]) @ transfer.T)
            .reshape(bands, 16, -1)
            .transpose(0, 2, 1)
        )
        jac -= J @ (pinv @ jac)
        jac = jac.reshape(-1, 16)
        penalty = np.repeat([0.2, 95, 95, 95], 4)
        offset = np.r_[widths - prior, delays.T.ravel()]
        rhs = (jac.conj().T @ residual.ravel()).real - penalty * offset
        step = np.linalg.solve((jac.conj().T @ jac).real + np.diag(penalty), rhs)
        widths = np.clip(widths + 0.85 * step[:4], 9, 26)
        delays += 0.85 * step[4:].reshape(3, 4).T
        delays /= np.maximum(1.0, np.linalg.norm(delays, axis=1, keepdims=True) / 0.32)
    strengths = np.linalg.norm(pulse, axis=0) * np.linalg.norm(J[0], axis=0)
    pulse *= np.clip((strengths - 4) / 10, 0.13, 1)
    spectrum = (patterns.transpose(0, 2, 1) @ pulse[:, :, None])[:, :, 0]
    spectrum *= 1 / (1 + (np.arange(bands)[:, None] / 8.0) ** 10)
    return A.T @ np.fft.irfft(spectrum.T * np.sqrt(n), n=n)[:, : data.shape[1]]
