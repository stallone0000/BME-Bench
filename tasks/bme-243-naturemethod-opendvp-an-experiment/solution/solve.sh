#!/bin/bash
set -eu
cd /workspace
sed -i '/^def calibrate(/,$d' coverage_qc.py
cat >> coverage_qc.py <<'PY'
def calibrate(adata):
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        return estimate(adata)


def estimate(adata):
    from recovery import decompose

    # Additive instrument surface in log units. Constrain the gauge for
    # each protein, including runs where its intensity is unobserved.
    rt = adata.var.RT.to_numpy(float)
    window = adata.var["Protein.Names"].to_numpy()
    bands = np.eye(len(np.unique(window)))[np.unique(window, return_inverse=True)[1]]
    from scipy.interpolate import BSpline

    knots = np.r_[np.zeros(4), np.arange(1, 4) / 4, np.ones(4)]
    curve = BSpline.design_matrix(rt, knots, 3).toarray()
    B = np.column_stack([bands, curve[:, 1:]])
    B = np.linalg.qr(B)[0]
    y = adata.X
    offset = np.zeros_like(y)
    # Alternate instrument and biological fits with decreasing Huber cutoffs.
    for i in range(3):
        target = np.nanmedian(y - offset, axis=0) if i == 0 else pred
        residual = y - target
        for j in range([9, 6, 5][i]):
            step = np.nan_to_num(residual - offset)
            limit = [max(0.5, 2.0 * 0.73**j), 0.38, 0.32][i]
            change = np.clip(step, -limit, limit)
            offset += 1.23 * (change @ B) @ B.T
            offset -= offset.mean(0)
        if i < 2:
            pred = decompose(adata, y - offset, 9)
    pred = decompose(adata, y - offset, 12)
    offset += disentangle(adata, pred, B)
    # Preserve the gauge even if extrapolation saturates the response.
    offset = np.clip(offset, -8.0, 8.0)
    offset -= offset.mean(0)
    offset /= np.maximum(1.0, np.max(abs(offset), axis=0) / 8.0)
    return np.clip(offset, -8.0, 8.0)


def fields(adata, pred, B):
    # A residual response along a biological sample direction is hard
    # to distinguish from true expression by row normalization. Estimate
    # that overlap using sparsity of protein loadings across programs.
    obs = adata.obs
    group = (obs.slide * 3 + obs.niche).to_numpy()
    g = np.eye(6)[group]
    f = obs[["tumor", "immune"]].to_numpy() / 100
    D = np.c_[g, f]
    q = np.linalg.qr(D)[0]
    residual = pred - q @ (q.T @ pred)
    from scipy.linalg import eigh

    _, U = eigh(residual @ residual.T, subset_by_index=[len(pred) - 8, len(pred) - 1])
    # Whiten and rotate to resolve concentrated protein modules.
    L = U.T @ residual
    scale = np.maximum(np.linalg.norm(L, axis=1, keepdims=True), 1e-8)
    L /= scale
    rot = np.eye(len(U.T))
    for _ in range(26):
        h, _, v = np.linalg.svd(((rot @ L) ** 3) @ L.T)
        rot = h @ v
    scores = (rot @ L) * np.sqrt(pred.shape[1])
    reg = np.linalg.pinv(D) @ pred
    # Estimate projection of each latent field on baseline covariates
    # via robust regression. Include elution and window nuisance columns.
    joint = np.c_[scores.T, B]
    weights = reg @ np.linalg.pinv(joint.T)
    for _ in range(8):
        a = 1 / np.hypot(reg - weights @ joint.T, 0.09)
        wj = joint.T * a[:, None, :]
        weights = np.linalg.solve(
            wj @ joint + 1e-9 * np.eye(joint.shape[1]), wj @ reg[:, :, None]
        )[:, :, 0]
    factors = U @ (scale * rot.T) / np.sqrt(pred.shape[1]) + D @ weights[:, :8]
    return g, f, factors


def disentangle(adata, pred, B):
    g, f, factors = fields(adata, pred, B)
    # Paired niche means and contrasts, phenotype effects and fields.
    A = np.c_[g[:, :3] + g[:, 3:], (g[:, 3:] - g[:, :3]) * 0.5, f, factors]
    coef = np.linalg.pinv(A) @ pred
    coef[:3] -= coef[:3].mean(0)
    # Allow high uncertainty for phenotype effects in homogeneous niches.
    eps = np.array([0.06] * 3 + [0.055] * 3 + [0.18] * 2 + [0.016] * 8)[:, None]
    projection = coef @ B
    for _ in range(14):
        w = 1 / np.hypot((coef - projection @ B.T) / eps, 1) ** 1.65
        wb = B.T * w[:, None, :]
        projection = np.linalg.solve(wb @ B + 1e-9 * np.eye(B.shape[1]), wb @ coef[:, :, None])[
            :, :, 0
        ]
    return (A - A.mean(0)) @ projection @ B.T
PY
sed -i '/^def recover(/,$d' recovery.py
cat >> recovery.py <<'PY'
def recover(adata):
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        pred = decompose(adata, adata.X, 20)
        return np.clip(refine(adata, pred), 0.0, 40.0)


def decompose(adata, x, iters):
    from scipy.linalg import eigh
    from scipy.spatial.distance import cdist

    obs = adata.obs
    group = (obs.slide * 3 + obs.niche).to_numpy()
    g = np.eye(6)[group]
    f = obs[["tumor", "immune"]].to_numpy() / 100
    D = np.c_[g, f]
    q = np.linalg.qr(D)[0]
    # Taper across spatial distance within a single section.
    coords = obs[["x", "y"]].to_numpy()
    d = cdist(coords, coords)
    K = np.exp(-0.5 * (d / 310) ** 2) * (group[:, None] // 3 == group // 3)
    K /= K.sum(1)[:, None]
    # Coverage is guaranteed only over BOTH slides in at least one niche.
    # Masked medians also handle a completely unmeasured niche.
    measured = np.ma.masked_invalid(x)
    center = np.ma.median(measured, axis=0).filled(20.0)
    paired = np.array(
        [np.ma.median(measured[group % 3 == k], axis=0).filled(center) for k in range(3)]
    )
    pred = np.array(
        [np.ma.median(measured[group == k], axis=0).filled(paired[k % 3]) for k in range(6)]
    )[group]
    # Robust missing-data subspace iteration. Never feed gross positive
    # interference back into the estimate once the subspace has stabilized.
    for j in range(iters):
        delta = np.nan_to_num(x - pred)
        lim = max(0.48, 1.18 * 0.86**j)
        change = np.clip(delta, -lim, lim)
        if j >= 5:
            good = np.clip((1.03 - 0.05 * min(j - 5, 6) - delta) * 4, 0, 1)
            change *= good
        fill = pred + (1 if j == 0 else 1.18) * change
        bulk = q @ (q.T @ fill)
        rest = fill - bulk
        if j == 0:
            _, U = eigh(rest @ rest.T, subset_by_index=[len(x) - 8, len(x) - 1])
        else:
            U = rest @ (rest.T @ U)
        # Diffuse within slides to suppress isolated high-leverage detections.
        U += 0.24 * (K @ U - U)
        U = np.linalg.qr(U - q @ (q.T @ U))[0]
        # An isolated contaminated run can capture a whole singular vector.
        # Limit its influence relative to the field in adjacent tissue.
        rough = U - K @ U
        leverage = np.linalg.norm(rough, axis=1, keepdims=True)
        U -= rough * np.maximum(0.0, 1 - 0.19 / np.maximum(leverage, 1e-8))
        load = U.T @ rest
        pred = bulk + U @ load
    return pred


def refine(adata, pred):
    from coverage_qc import fields

    x = adata.X
    p = x.shape[1]
    # Estimate shared expression axes separately from mixture and group means.
    g, f, u = fields(adata, pred - pred.mean(0), np.empty((p, 0)))
    u /= np.maximum(u.std(0), 1e-6)
    slide = g[:, 3:].sum(1)
    niche = g[:, :3] + g[:, 3:]
    # Common niche deviations, recurrence and niche-specific recurrence.
    Z = np.c_[niche, slide, g[:, 3:], u]
    F = np.c_[f, adata.obs.stroma.to_numpy() / 100]
    from scipy.special import expit

    # Infer the background loss rate from bright proteins, then locate
    # the detection transition on the measured (pre-calibration) scale.
    detected = np.isfinite(x)
    response = adata.layers["response"]
    signal = pred + response
    keep = np.clip(detected[signal >= np.median(signal)].mean(), 0.75, 0.999)
    lo, hi = np.percentile(signal, [0, 80])
    informative = (hi - lo > 0.1) and not detected.all()
    for _ in range(14):
        mid = (lo + hi) / 2
        if keep * expit(2 * (signal - mid)).mean() > detected.mean():
            lo = mid
        else:
            hi = mid
    counts = detected.T @ g
    weak = np.minimum(counts[:, :3], counts[:, 3:])
    sparse = (np.clip((12 - counts) / 10, 0, 1) @ g.T).T
    beta = np.zeros((p, Z.shape[1] + 3))
    mu = pred.mean(0)
    x = x - mu
    pred = pred - mu
    # Robust Gauss-Newton. E is the positive per-cell abundance, with the
    # same three components on both slides. The Jacobian consists of their
    # fractional contributions to the predicted abundance.
    # Limit the dynamic range of cell ratios in poorly observed populations.
    for j in range(12):
        E = np.exp2(beta[:, :3].T)
        mix = F @ E
        fit = np.log2(mix) + Z @ beta[:, 3:].T
        J = F[None, :, :] * E.T[:, None, :] / mix.T[:, :, None]
        design = np.concatenate([J, np.broadcast_to(Z, (p, *Z.shape))], axis=2)
        delta = x - pred if j < 3 else x - (0.25 * pred + 0.75 * fit)
        weight = np.isfinite(delta) * np.clip((0.77 - np.nan_to_num(delta)) * 5, 0.0, 1.0)
        signal = fit + mu + response
        prob = expit(2 * (signal - mid))
        # Censored observations also supply evidence about abundance.
        # Use the Bernoulli score and Fisher information, downweighting
        # missing high-signal values likely lost to unrelated causes.
        q = 2 * (1 - prob) / (1 - keep * prob)
        info = q**2 * keep * prob * (1 - keep * prob)
        score = q * (detected - keep * prob)
        weight *= 1 - sparse * (
            0.8 if j < 3 else np.clip((np.nan_to_num(x - fit) - 0.25) * 3, 0, 1)
        )
        likelihood = (0.05 + 0.22 * sparse) if informative else 0.0
        w = (weight + likelihood * info).T[:, :, None] * design
        normal = w.transpose(0, 2, 1) @ design
        target = (weight * np.nan_to_num(x - fit) + likelihood * score).T
        rhs = (design.transpose(0, 2, 1) @ target[:, :, None])[:, :, 0]
        # Softly pool uncommon cell types and borrow across paired niches.
        prior = np.zeros_like(normal)
        prior[:, :3, :3] = 0.14 * (np.eye(3) - 1 / 3)
        penalty = np.r_[np.full(3, 2.0), 1.0, np.full(3, 4.0), np.full(8, 1.0)]
        # Start with ridge, then reweight to favor sparse shifts and loadings.
        if j > 1:
            penalty = 0.18 + 0.10 / (beta[:, 3:] ** 2 + 0.023**2)
            penalty[:, 7:] *= 0.7
        idx = np.arange(3, beta.shape[1])
        prior[:, idx, idx] = penalty
        # Avoid extrapolating a shift from a handful of detections.
        low = np.clip((mid + 1.4 - mu) / 0.7, 0, 1)
        prior[:, 7:10, 7:10] += np.eye(3) * (
            30 * low[:, None, None] * np.clip((14 - weak[:, None, :]) / 10, 0, 1)
        )
        rhs -= (prior @ beta[:, :, None])[:, :, 0]
        step = np.linalg.solve(normal + prior + 1e-7 * np.eye(beta.shape[1]), rhs[:, :, None])
        beta += step[:, :, 0]
        np.clip(beta, -40.0, 40.0, out=beta)
        mean = beta[:, :3].mean(1, keepdims=True)
        beta[:, :3] = mean + np.clip(beta[:, :3] - mean, -2.5, 2.5)
    fit = np.log2(F @ np.exp2(beta[:, :3].T)) + Z @ beta[:, 3:].T
    residual = np.nan_to_num(x - fit)
    clean = residual * np.clip((0.69 - residual) * 5, 0.0, 1.0)
    # Subtract expected projection noise from each protein's within-slide
    # variance before retaining spatial structure.
    for s in (0, 1):
        rows = slide == s
        centered = fit[rows] - fit[rows].mean(0)
        var = np.mean(centered**2, axis=0)
        # Estimate noise on observed, non-interfered values and pool
        # with the slide median when coverage is low.
        valid = np.isfinite(x[rows]) & (residual[rows] < 0.6)
        count = valid.sum(0)
        energy = np.sum(valid * np.minimum(clean[rows] ** 2, 0.4**2), axis=0)
        typical = np.median(energy / np.maximum(count, 1))
        noise = (energy + 24 * typical) / (count + 24)
        gain = np.maximum(0.0, 1 - 0.18 * noise / (var + 1e-9))
        fit[rows] -= (1 - gain) * centered
    return mu + fit + 0.22 * clean
PY
