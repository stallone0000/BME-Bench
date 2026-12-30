"""Independent blind forward physical simulator and evaluator strictly from CONTRACT.md."""
import numpy as np
import torch
import torch.nn.functional as F

REGIMES = ("excitation", "leakage", "motion", "receiver", "loss", "combined")

POOLED_CEILINGS = {
    "bold": 0.198,
    "amp": 0.238,
    "temp": 0.238,
    "conn": 0.052,
    "echo": 0.206,
    "peak": 0.357,
}

REGIME_CEILINGS = {
    "bold": 0.24,
    "amp": 0.278,
    "temp": 0.249,
    "conn": 0.0556,
    "echo": 0.2225,
    "peak": 0.393,
}

METRICS = ("bold", "amp", "temp", "conn", "echo", "peak")


def _window_partition(x, ws=(2, 2, 2, 4)):
    b, d, h, w, t, c = x.shape
    x = x.view(
        b,
        d // ws[0], ws[0],
        h // ws[1], ws[1],
        w // ws[2], ws[2],
        t // ws[3], ws[3],
        c,
    )
    return (
        x.permute(0, 1, 3, 5, 7, 2, 4, 6, 8, 9)
        .contiguous()
        .view(-1, ws[0] * ws[1] * ws[2] * ws[3], c)
    )


def _window_reverse(windows, ws, dims):
    b, d, h, w, t = dims
    x = windows.view(
        b,
        d // ws[0],
        h // ws[1],
        w // ws[2],
        t // ws[3],
        ws[0], ws[1], ws[2], ws[3],
        -1,
    )
    return x.permute(0, 1, 5, 2, 6, 3, 7, 4, 8, 9).contiguous().view(b, d, h, w, t, -1)


def _build_local_masks(ws=(2, 2, 2, 4)):
    d, h, w, t = ws
    coords = torch.stack(
        torch.meshgrid(torch.arange(d), torch.arange(h), torch.arange(w), torch.arange(t), indexing="ij"),
        dim=-1,
    ).reshape(-1, 4)
    di = coords[:, 0:1] - coords[:, 0:1].T
    hi = coords[:, 1:2] - coords[:, 1:2].T
    wi = coords[:, 2:3] - coords[:, 2:3].T
    ti = coords[:, 3:4] - coords[:, 3:4].T
    eye = torch.eye(coords.size(0), dtype=torch.bool)
    mask_s = (di.abs() <= 1) & (hi.abs() <= 1) & (wi.abs() <= 1) & (ti == 0) & ~eye
    # Trailing temporal neighborhood (causal trailing redundancy)
    mask_t = (di == 0) & (hi == 0) & (wi == 0) & (ti > 0) & (ti <= 2) & ~eye
    return mask_s, mask_t


_MASK_S, _MASK_T = _build_local_masks((2, 2, 2, 4))
_CARD_S = _MASK_S.sum(dim=-1).to(torch.float32)
_CARD_T = _MASK_T.sum(dim=-1).to(torch.float32)


def _local_survival_grid(vol_e):
    """Compute patch-level survival weights based on local spatial & trailing temporal redundancy."""
    D, H, W, T = vol_e.shape
    d2, h2, w2 = D // 2, H // 2, W // 2
    x = torch.from_numpy(vol_e).view(1, d2, 2, h2, 2, w2, 2, T)
    patches = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous().view(1, d2, h2, w2, T, 8)
    ws = (2, 2, 2, 4)
    pad_d = (ws[0] - d2 % ws[0]) % ws[0]
    pad_h = (ws[1] - h2 % ws[1]) % ws[1]
    pad_w = (ws[2] - w2 % ws[2]) % ws[2]
    pad_t = (ws[3] - T % ws[3]) % ws[3]
    xp = F.pad(patches, (0, 0, 0, pad_t, 0, pad_w, 0, pad_h, 0, pad_d))
    dims = [1, xp.shape[1], xp.shape[2], xp.shape[3], xp.shape[4]]
    h = _window_partition(xp, ws)
    scale = h.size(-1) ** -0.5
    A_hat = torch.softmax(h @ h.transpose(-2, -1) * scale, dim=-1)
    neg_inf = torch.finfo(A_hat.dtype).min
    f_spat = A_hat.masked_fill(~_MASK_S, neg_inf).max(dim=-1).values.clamp(min=0.0)
    f_temp = A_hat.masked_fill(~_MASK_T, neg_inf).max(dim=-1).values.clamp(min=0.0)
    eps = 1e-8
    sum_s = (A_hat * _MASK_S).sum(dim=-1, keepdim=True)
    sum_t = (A_hat * _MASK_T).sum(dim=-1, keepdim=True)
    has_s = (_CARD_S > 0).unsqueeze(0).unsqueeze(-1)
    has_t = (_CARD_T > 0).unsqueeze(0).unsqueeze(-1)
    term_s = torch.where(has_s, f_temp.unsqueeze(-1) * A_hat / (sum_s + eps), torch.zeros_like(A_hat))
    term_t = torch.where(has_t, f_spat.unsqueeze(-1) * A_hat / (sum_t + eps), torch.zeros_like(A_hat))
    W_mat = (0.5 * (term_s + term_t)).clamp(0.0, 1.0)
    card = (_CARD_S + _CARD_T).clamp(min=1.0)
    score = (W_mat.sum(dim=-1) / card.unsqueeze(0)).clamp(0.0, 1.0)
    surv = 1.0 - score
    grid = _window_reverse(surv.unsqueeze(-1), ws, dims)[0, :d2, :h2, :w2, :T, 0]
    return grid.numpy()


def pack_tokens(y_masked, shifts):
    """Pack [E, D, H, W, T] float64 array into [E, L, 32, 8] tokens with exact shift/padding semantics."""
    E, D, H, W, T = y_masked.shape
    d2, h2, w2 = D // 2, H // 2, W // 2
    ws = (2, 2, 2, 4)
    pad_d = (ws[0] - d2 % ws[0]) % ws[0]
    pad_h = (ws[1] - h2 % ws[1]) % ws[1]
    pad_w = (ws[2] - w2 % ws[2]) % ws[2]
    pad_t = (ws[3] - T % ws[3]) % ws[3]
    out = []
    for e in range(E):
        arr = torch.from_numpy(np.ascontiguousarray(y_masked[e], dtype=np.float64))
        patches = (
            arr.view(d2, 2, h2, 2, w2, 2, T)
            .permute(0, 2, 4, 6, 1, 3, 5)
            .contiguous()
            .view(1, d2, h2, w2, T, 8)
        )
        xp = F.pad(patches, (0, 0, 0, pad_t, 0, pad_w, 0, pad_h, 0, pad_d), value=float("nan"))
        sh = tuple(int(s) for s in shifts[e])
        if any(i > 0 for i in sh):
            xp = torch.roll(xp, shifts=(-sh[0], -sh[1], -sh[2], -sh[3]), dims=(1, 2, 3, 4))
        out.append(_window_partition(xp, ws).numpy())
    return np.stack(out, axis=0)


def restore_tokens(tokens, shifts, shape):
    """Reference inverse of pack_tokens for independent verification."""
    D, H, W, T = map(int, shape)
    d2, h2, w2 = D // 2, H // 2, W // 2
    ws = (2, 2, 2, 4)
    dims = [
        1,
        ((d2 + ws[0] - 1) // ws[0]) * ws[0],
        ((h2 + ws[1] - 1) // ws[1]) * ws[1],
        ((w2 + ws[2] - 1) // ws[2]) * ws[2],
        ((T + ws[3] - 1) // ws[3]) * ws[3],
    ]
    out = []
    for e in range(tokens.shape[0]):
        sh = tuple(int(s) for s in shifts[e])
        x = _window_reverse(torch.from_numpy(tokens[e]), ws, dims)
        if any(i > 0 for i in sh):
            x = torch.roll(x, shifts=sh, dims=(1, 2, 3, 4))
        x = x[0, :d2, :h2, :w2, :T, :].contiguous()
        vox = x.view(d2, h2, w2, T, 2, 2, 2).permute(0, 4, 1, 5, 2, 6, 3).contiguous().view(D, H, W, T)
        out.append(vox.numpy())
    return np.stack(out, axis=0)


def interp1d_clamped(f, u):
    w = f.shape[0]
    u_c = np.clip(u, 0.0, w - 1.0)
    i0 = np.floor(u_c).astype(np.int64)
    i1 = np.minimum(i0 + 1, w - 1)
    frac = u_c - i0
    return (1.0 - frac) * f[i0] + frac * f[i1]


def trilinear_sample(vol, px, py, pz):
    D, H, W = vol.shape
    px_c = np.clip(px, 0.0, D - 1.0)
    py_c = np.clip(py, 0.0, H - 1.0)
    pz_c = np.clip(pz, 0.0, W - 1.0)
    x0 = np.floor(px_c).astype(np.int64)
    x1 = np.minimum(x0 + 1, D - 1)
    fx = px_c - x0
    y0 = np.floor(py_c).astype(np.int64)
    y1 = np.minimum(y0 + 1, H - 1)
    fy = py_c - y0
    z0 = np.floor(pz_c).astype(np.int64)
    z1 = np.minimum(z0 + 1, W - 1)
    fz = pz_c - z0
    c00 = vol[x0, y0, z0] * (1.0 - fz) + vol[x0, y0, z1] * fz
    c01 = vol[x0, y1, z0] * (1.0 - fz) + vol[x0, y1, z1] * fz
    c10 = vol[x1, y0, z0] * (1.0 - fz) + vol[x1, y0, z1] * fz
    c11 = vol[x1, y1, z0] * (1.0 - fz) + vol[x1, y1, z1] * fz
    c0 = c00 * (1.0 - fy) + c01 * fy
    c1 = c10 * (1.0 - fy) + c11 * fy
    return c0 * (1.0 - fx) + c1 * fx


def sample_gp(rng, T, tr, amp, tau):
    idx = np.arange(T, dtype=np.float64)
    dt = (idx[:, None] - idx[None, :]) * tr
    cov = (amp ** 2) * (np.exp(-0.5 * (dt / tau) ** 2) + 0.0001 * np.eye(T))
    L = np.linalg.cholesky(cov)
    return L @ rng.standard_normal(T)


def smooth_3d_field(rng, D, H, W, n_modes=4, scale=1.0):
    gx = np.linspace(0.0, 1.0, D)[:, None, None]
    gy = np.linspace(0.0, 1.0, H)[None, :, None]
    gz = np.linspace(0.0, 1.0, W)[None, None, :]
    out = np.zeros((D, H, W), dtype=np.float64)
    for _ in range(n_modes):
        fx = rng.uniform(0.5, 2.2) * np.pi
        fy = rng.uniform(0.5, 2.2) * np.pi
        fz = rng.uniform(0.5, 2.2) * np.pi
        px = rng.uniform(0.0, 2.0 * np.pi)
        py = rng.uniform(0.0, 2.0 * np.pi)
        pz = rng.uniform(0.0, 2.0 * np.pi)
        out += rng.normal() * np.cos(fx * gx + px) * np.cos(fy * gy + py) * np.cos(fz * gz + pz)
    std = out.std()
    if std > 1e-9:
        out = (out - out.mean()) / std
    return out * scale


def make_spatial_maps(rng, K, M, D, H, W):
    gx, gy, gz = np.meshgrid(
        np.linspace(0.0, 1.0, D),
        np.linspace(0.0, 1.0, H),
        np.linspace(0.0, 1.0, W),
        indexing="ij",
    )
    maps = np.zeros((K, D, H, W), dtype=np.float64)
    for k in range(K):
        cx1, cy1, cz1 = rng.uniform(0.1, 0.9, 3)
        cx2, cy2, cz2 = rng.uniform(0.1, 0.9, 3)
        s1 = rng.uniform(0.18, 0.34)
        s2 = rng.uniform(0.18, 0.34)
        g1 = np.exp(-0.5 * (((gx - cx1) ** 2 + (gy - cy1) ** 2 + (gz - cz1) ** 2) / (s1 ** 2)))
        g2 = np.exp(-0.5 * (((gx - cx2) ** 2 + (gy - cy2) ** 2 + (gz - cz2) ** 2) / (s2 ** 2)))
        sgn = float(rng.choice([-1.0, 1.0]))
        harm = smooth_3d_field(rng, D, H, W, n_modes=2, scale=0.35)
        m = g1 + sgn * 0.6 * g2 + harm
        m = m - 0.5 * m.mean()
        maps[k] = m / max(np.sqrt(np.mean(m ** 2)), 1e-6)
    for sl in (slice(0, M), slice(M, K)):
        mat = maps[sl].reshape(-1, D * H * W)
        if mat.shape[0] > 1:
            u, s, vt = np.linalg.svd(mat, full_matrices=False)
            s_new = np.sqrt(0.5 * s + 0.5 * np.mean(s))
            s_new = s_new / max(np.sqrt(np.mean(s_new ** 2)), 1e-9)
            mat_new = (u * s_new[:, None]) @ vt
        else:
            mat_new = mat.copy()
        for idx in range(mat_new.shape[0]):
            rms = np.sqrt(np.mean(mat_new[idx] ** 2))
            mat_new[idx] = mat_new[idx] / max(rms, 1e-6) * rng.uniform(0.75, 1.0)
        maps[sl] = mat_new.reshape(-1, D, H, W)
    return maps


def make_atlas(rng, D, H, W, n_regions=10):
    gx, gy, gz = np.meshgrid(
        np.arange(D, dtype=np.float64),
        np.arange(H, dtype=np.float64),
        np.arange(W, dtype=np.float64),
        indexing="ij",
    )
    coords = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    chosen = rng.choice(coords.shape[0], size=n_regions, replace=False)
    centers = coords[chosen]
    d2 = np.sum((coords[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    labels = np.argmin(d2, axis=1).reshape(D, H, W)
    # Every region is guaranteed nonempty because centers are distinct voxel coordinates
    return labels


def compute_conn_pairs(B_field, labels, n_regions=10):
    T = B_field.shape[-1]
    flat = B_field.reshape(-1, T)
    lflat = labels.ravel()
    reg = np.zeros((n_regions, T), dtype=np.float32)
    for r in range(n_regions):
        reg[r] = flat[lflat == r].mean(axis=0).astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.corrcoef(reg)
    C = np.where(np.isfinite(C), C, 0.0)
    iu = np.triu_indices(n_regions, k=1)
    return C[iu]


def generate_clip(seed, regime, cohort, override_dims=None, all_missing=False, extreme_sparse=False):
    """Generate a physically valid synthetic clip strictly obeying every CONTRACT.md equation."""
    rng = np.random.default_rng(seed)
    E = 3
    if override_dims is not None:
        D, H, W, T = override_dims["shape"]
        K = override_dims["K"]
        M = override_dims["M"]
        J_dim = override_dims["J"]
        P_dim = override_dims["P"]
        Q_dim = override_dims["Q"]
        R_dim = override_dims["R"]
        U_dim = override_dims["U"]
    else:
        if cohort == 0:
            D, H, W = [(6, 6, 6), (6, 8, 6), (8, 6, 6)][int(rng.integers(0, 3))]
            T = int(rng.integers(18, 25))
        else:
            D, H, W = [(8, 8, 6), (8, 8, 8), (8, 10, 6)][int(rng.integers(0, 3))]
            T = int(rng.integers(26, 35))
        K = int(rng.integers(8, 12))
        M = K // 2
        J_dim = int(rng.integers(2, 5))
        P_dim = int(rng.integers(2, 5))
        Q_dim = int(rng.integers(2, 5))
        R_dim = int(rng.integers(2, 4))
        U_dim = int(rng.integers(2, 4))

    te = np.array([
        rng.uniform(11.0, 15.0),
        rng.uniform(28.0, 33.0),
        rng.uniform(45.0, 53.0),
    ], dtype=np.float64)
    tr = float(rng.uniform(0.75, 1.02))

    # Paired scanner slices have strictly equal timing in [0, 1)
    half_w = W // 2
    order = rng.permutation(half_w)
    half_timing = order.astype(np.float64) / float(half_w) * rng.uniform(0.70, 0.88)
    timing = np.concatenate([half_timing, half_timing])
    t1 = rng.uniform(1.08, 2.38, size=W)

    anat_scale = 28.0 if regime in ("leakage", "motion", "combined") else 19.0
    anat = smooth_3d_field(rng, D, H, W, n_modes=5, scale=anat_scale)
    maps = make_spatial_maps(rng, K, M, D, H, W)

    t_sec = np.arange(T, dtype=np.float64) * tr
    design = np.zeros((K, T, Q_dim), dtype=np.float64)
    for k in range(K):
        for q in range(Q_dim):
            freq = rng.uniform(0.03, 0.13)
            phase = rng.uniform(0.0, 2.0 * np.pi)
            if q == 0:
                reg = np.sin(2.0 * np.pi * freq * t_sec + phase)
            elif q == 1:
                reg = np.cos(2.0 * np.pi * freq * t_sec + phase)
            else:
                center = rng.uniform(0.15, 0.85) * max(t_sec[-1], tr)
                width = rng.uniform(2.2, 5.0)
                reg = np.exp(-0.5 * ((t_sec - center) / width) ** 2) - 0.3
            std = np.std(reg)
            if std > 1e-6:
                reg = reg / std
            design[k, :, q] = reg * rng.uniform(0.32, 0.55)

    amp = rng.uniform(0.22, 0.34, size=K)
    tau = rng.uniform(2.5, 4.2, size=K)

    beta = rng.standard_normal((K, Q_dim))
    c = np.zeros((K, T), dtype=np.float64)
    for k in range(K):
        c[k] = design[k] @ beta[k] + sample_gp(rng, T, tr, amp[k], tau[k])

    B_true = np.einsum("kt,kdhw->dhwt", c[:M], maps[:M])
    N_true = np.einsum("kt,kdhw->dhwt", c[M:], maps[M:])

    # Unknown head motion delta_true in [-2, 2]^3
    mot_scale = 0.70 if regime in ("motion", "combined") else (0.55 if regime == "excitation" else 0.35)
    delta_true = np.zeros((T, 3), dtype=np.float64)
    for ax in range(3):
        delta_true[:, ax] = sample_gp(rng, T, tr, mot_scale, rng.uniform(4.2, 8.0))
    n_steps = 2 if regime in ("motion", "combined") else (1 if regime == "excitation" else 0)
    for _ in range(n_steps):
        if T > 6:
            t0 = int(rng.integers(3, T - 3))
            step = rng.uniform(-0.85, 0.85, size=3)
            nrm = np.linalg.norm(step)
            if nrm < 0.38:
                step = step / max(nrm, 1e-6) * 0.58
            delta_true[t0:] += step[None, :]
    delta_true = np.clip(delta_true, -1.85, 1.85)

    # Navigator telemetry = delta_true + nav_drift^T B_nav + eps_nav + unflagged glitches
    nav_drift = np.zeros((U_dim, T), dtype=np.float64)
    drift_mag = 0.38 if regime in ("motion", "combined") else 0.15
    t_norm = np.linspace(0.0, 1.0, T)
    for u in range(U_dim):
        if u == 0:
            nav_drift[u] = drift_mag * (t_norm - 0.3)
        elif u == 1:
            nav_drift[u] = drift_mag * np.sin(np.pi * t_norm * rng.uniform(0.8, 1.8))
        else:
            nav_drift[u] = drift_mag * (t_norm ** 2 - 0.3)
    nav_sd = (
        rng.uniform(0.07, 0.13, size=3)
        if regime in ("motion", "combined")
        else rng.uniform(0.03, 0.06, size=3)
    )
    B_nav = rng.standard_normal((U_dim, 3))
    delta_nav = delta_true + nav_drift.T @ B_nav + rng.standard_normal((T, 3)) * nav_sd[None, :]

    if regime in ("motion", "combined"):
        n_gl = min(int(rng.integers(2, 4)), max(1, T - 2))
        gl_frames = rng.choice(np.arange(1, T), size=n_gl, replace=False)
        for tf in gl_frames:
            delta_nav[tf] += rng.choice([-1.0, 1.0], size=3) * rng.uniform(0.75, 1.6, size=3)
        if T > 7:
            tf_hold = int(rng.integers(2, T - 4))
            hold_len = int(rng.integers(2, 4))
            delta_nav[tf_hold : tf_hold + hold_len] = delta_nav[tf_hold - 1]
    elif T > 2 and rng.random() < 0.35:
        tf = int(rng.integers(1, T))
        delta_nav[tf] += rng.normal(0.0, 0.55, size=3)

    # Coupled dynamic off-resonance B0 distortion & spin-density conservation
    b0_scale = 0.24 if regime in ("motion", "combined") else 0.13
    b0_basis = np.stack([smooth_3d_field(rng, D, H, W, n_modes=3, scale=b0_scale) for _ in range(R_dim)], axis=0)
    b0_motion = rng.normal(0.0, 0.48 if regime in ("motion", "combined") else 0.25, size=(R_dim, 3))
    b0_amp = (
        rng.uniform(0.20, 0.36, size=R_dim)
        if regime in ("motion", "combined")
        else rng.uniform(0.10, 0.20, size=R_dim)
    )
    b0_tau = rng.uniform(2.5, 5.0, size=R_dim)
    s0 = float(rng.choice([-1.0, 1.0]))
    pe_scale = np.array(
        [s0 * rng.uniform(0.8, 1.1), -s0 * rng.uniform(0.9, 1.2), s0 * rng.uniform(0.9, 1.25)],
        dtype=np.float64,
    )

    psi = np.zeros((R_dim, T), dtype=np.float64)
    for r in range(R_dim):
        psi[r] = delta_true @ b0_motion[r] + sample_gp(rng, T, tr, b0_amp[r], b0_tau[r])
    w = np.einsum("rdhw,rt->dhwt", b0_basis, psi)
    dw_dj = np.gradient(w, axis=1)
    max_abs = float(np.max(np.abs(pe_scale[:, None, None, None, None] * dw_dj[None, ...])))
    if max_abs > 0.55:
        shrink = 0.55 / max_abs
        b0_basis *= shrink
        w *= shrink
        dw_dj *= shrink
    J_det = 1.0 + pe_scale[:, None, None, None, None] * dw_dj[None, ...]
    if not np.all(J_det > 0.0):
        raise AssertionError(f"Diffeomorphic Jacobian violated: min={J_det.min()}")

    # Excitation history in moving tissue
    z_lin = np.linspace(-1.0, 1.0, W)
    if regime in ("excitation", "combined"):
        base_prof = 0.85 + 0.19 * z_lin + rng.uniform(-0.04, 0.04, size=W)
        flip = np.repeat(base_prof[:, None], T, axis=1)
        if T > 6:
            t_step1 = int(rng.integers(3, max(4, T // 2 + 1)))
            alt_prof = 0.85 - 0.18 * z_lin + rng.uniform(-0.05, 0.05, size=W)
            flip[:, t_step1:] = alt_prof[:, None]
        if T > 18:
            t_step2 = int(rng.integers(T // 2 + 2, T - 3))
            flip[:, t_step2:] = np.clip(
                0.85 + 0.16 * np.sin(np.pi * z_lin)[:, None] + rng.uniform(-0.04, 0.04, size=(W, 1)),
                0.62,
                1.08,
            )
        flip = np.clip(flip, 0.62, 1.08)
        rf_mag = 0.90
    else:
        base_prof = 0.85 + 0.09 * z_lin + rng.uniform(-0.03, 0.03, size=W)
        flip = np.clip(np.repeat(base_prof[:, None], T, axis=1), 0.62, 1.08)
        rf_mag = 0.35
    rf = np.zeros((U_dim, T), dtype=np.float64)
    for u in range(U_dim):
        rf[u] = rf_mag * np.cos(np.pi * (u + 0.5) * t_norm + rng.uniform(0.0, 2.0 * np.pi))

    b_rf = rng.standard_normal(U_dim)
    a0 = 0.85
    E_q = np.exp(-tr / t1)
    m0 = (1.0 - E_q) / (1.0 - E_q * np.cos(a0))
    m_state = m0.copy()
    S_spin = np.zeros((W, T), dtype=np.float64)
    q_idx = np.arange(W, dtype=np.float64)
    for t in range(T):
        d_z = delta_true[t, 2]
        g_t = 1.0 + 0.12 * np.tanh(b_rf @ rf[:, t])
        a_q = g_t * interp1d_clamped(flip[:, t], q_idx - d_z)
        R_q = 100.0 * np.log((m_state * np.sin(a_q)) / (m0 * np.sin(a0)))
        m_state = 1.0 - E_q + E_q * m_state * np.cos(a_q)
        if not np.all((m_state > 0.0) & (m_state <= 1.0 + 1e-12)):
            raise AssertionError("Spin magnetization bound violated")
        S_spin[:, t] = interp1d_clamped(R_q, q_idx + d_z)

    # Warped backward-causal slice sampling
    ii, jj, zz = np.meshgrid(
        np.arange(D, dtype=np.float64),
        np.arange(H, dtype=np.float64),
        np.arange(W, dtype=np.float64),
        indexing="ij",
    )
    wt = timing[None, None, :]
    Se_A0 = np.zeros((E, D, H, W, T), dtype=np.float64)
    F_true = np.zeros((E, D, H, W, T), dtype=np.float64)
    for e in range(E):
        te_ratio = te[e] / 30.0
        for t in range(T):
            px = ii + delta_true[t, 0]
            py = jj + delta_true[t, 1] + pe_scale[e] * w[:, :, :, t]
            pz = zz + delta_true[t, 2]
            Se_A0[e, :, :, :, t] = trilinear_sample(anat, px, py, pz)
            t_prev = max(t - 1, 0)
            Se_B = (
                (1.0 - wt) * trilinear_sample(B_true[:, :, :, t], px, py, pz)
                + wt * trilinear_sample(B_true[:, :, :, t_prev], px, py, pz)
            )
            Se_N = (
                (1.0 - wt) * trilinear_sample(N_true[:, :, :, t], px, py, pz)
                + wt * trilinear_sample(N_true[:, :, :, t_prev], px, py, pz)
            )
            F_true[e, :, :, :, t] = Se_N + te_ratio * Se_B

    # Simultaneous slices pre-log leakage
    if regime in ("leakage", "combined"):
        mix = rng.uniform(0.1, 1.9, size=(E, 1)) * np.ones((E, T))
        if T > 6:
            t_sw = int(rng.integers(3, T - 3))
            mix[:, t_sw:] += rng.uniform(-1.5, 1.5, size=(E, 1))
    else:
        mix = rng.uniform(-1.8, -0.3, size=(E, 1)) * np.ones((E, T))
    h_leak = rng.standard_normal(E)
    l_leak = 0.35 / (1.0 + np.exp(-mix - 0.55 * h_leak[:, None]))

    D_e = J_det * np.exp((Se_A0 + S_spin[None, None, None, :, :] + F_true) / 100.0)
    j_p = (np.arange(H) + H // 2) % H
    z_p = (np.arange(W) + W // 2) % W
    D_e_p = D_e[:, :, j_p[:, None], z_p[None, :], :]
    Y_e = (1.0 - l_leak[:, None, None, None, :]) * D_e + l_leak[:, None, None, None, :] * D_e_p
    Y_e_p = Y_e[:, :, j_p[:, None], z_p[None, :], :]
    if not np.allclose(Y_e + Y_e_p, D_e + D_e_p, rtol=1e-11, atol=1e-11):
        raise AssertionError("Paired slice intensity conservation violated")
    C_clean = 100.0 * np.log(Y_e) - anat[None, :, :, :, None]

    # Receiver coil drift & nominal Gaussian noise
    coil = np.stack([smooth_3d_field(rng, D, H, W, n_modes=3, scale=1.0) for _ in range(J_dim)], axis=0)
    coil[0] = 1.0
    drift_scale = 2.6 if regime in ("receiver", "combined") else 0.9
    drift = np.zeros((P_dim, T), dtype=np.float64)
    for p in range(P_dim):
        if p == 0:
            drift[p] = drift_scale * np.ones(T)
        elif p == 1:
            drift[p] = drift_scale * (t_norm - 0.5)
        else:
            drift[p] = drift_scale * np.sin(np.pi * p * t_norm + rng.uniform(0.0, 2.0 * np.pi))
    G_drift = rng.standard_normal((E, J_dim, P_dim))
    drift_field = np.einsum("ejp,jdhw,pt->edhwt", G_drift, coil, drift)

    sd = np.array([rng.uniform(0.62, 0.78), rng.uniform(0.72, 0.90), rng.uniform(0.84, 1.06)], dtype=np.float64)
    if regime == "receiver":
        sd *= 1.06
    y_obs = C_clean + drift_field + rng.standard_normal((E, D, H, W, T)) * sd[:, None, None, None, None]

    # Unflagged readout corruptions
    if regime in ("receiver", "combined"):
        spike_mask = rng.random((E, D, H, W, T)) < 0.015
        n_sp = int(spike_mask.sum())
        if n_sp > 0:
            y_obs[spike_mask] += rng.choice([-1.0, 1.0], size=n_sp) * rng.uniform(15.0, 42.0, size=n_sp)
        n_fail = 3 if regime == "receiver" else 2
        for _ in range(n_fail):
            ef = int(rng.integers(0, E))
            tf = int(rng.integers(1, T)) if T > 1 else 0
            atten = rng.uniform(-18.0, -6.0)
            bias = rng.uniform(-8.0, 8.0)
            cgain = np.einsum("j,jdhw->dhw", rng.normal(0.0, 3.5, size=J_dim), coil)
            ghost = 0.35 * np.roll(C_clean[ef, :, :, :, tf], H // 2, axis=1)
            elev = rng.normal(0.0, sd[ef] * 5.0, size=(D, H, W))
            y_obs[ef, :, :, :, tf] = 0.7 * y_obs[ef, :, :, :, tf] + atten + bias + cgain + ghost + elev
    else:
        spike_mask = rng.random((E, D, H, W, T)) < 0.002
        n_sp = int(spike_mask.sum())
        if n_sp > 0:
            y_obs[spike_mask] += rng.choice([-1.0, 1.0], size=n_sp) * rng.uniform(12.0, 28.0, size=n_sp)

    # Patch-level masking
    d2, h2, w2 = D // 2, H // 2, W // 2
    if all_missing:
        keep_patch = np.zeros((E, d2, h2, w2, T), dtype=bool)
    elif extreme_sparse:
        keep_patch = np.zeros((E, d2, h2, w2, T), dtype=bool)
        keep_patch[0, 0, 0, 0, min(3, T - 1)] = True
    else:
        keep_patch = np.ones((E, d2, h2, w2, T), dtype=bool)
        base_keep = 0.60 if regime == "loss" else (0.72 if regime == "combined" else 0.80)
        for e in range(E):
            surv_grid = _local_survival_grid(C_clean[e])
            s_std = float(surv_grid.std())
            s_norm = (surv_grid - float(surv_grid.mean())) / max(s_std, 1e-6)
            p_keep = np.clip(base_keep + 0.10 * s_norm, 0.30, 0.96)
            keep_patch[e] = rng.random((d2, h2, w2, T)) < p_keep

        if regime == "loss" and T >= 10:
            tg1 = int(rng.integers(4, T // 2 + 1))
            keep_patch[:, :, :, :, tg1 : tg1 + 2] = False
            tg2 = int(rng.integers(T // 2 + 3, T - 2))
            keep_patch[:, :, :, :, tg2] = False
            t_sp = int(rng.integers(2, T - 4))
            keep_patch[:, : max(1, d2 // 2), : max(1, h2 // 2), :, t_sp : t_sp + 4] = False
        elif regime == "combined" and T >= 8:
            tg1 = int(rng.integers(3, T - 2))
            keep_patch[:, :, :, :, tg1] = False
            t_sp = int(rng.integers(2, T - 3))
            keep_patch[:, : max(1, d2 // 2), : max(1, h2 // 2), :, t_sp : t_sp + 3] = False
        else:
            t_sp = int(rng.integers(1, max(2, T - 3)))
            keep_patch[:, : max(1, d2 // 2), : max(1, h2 // 2), :, t_sp : min(T, t_sp + 2)] = False
            if T >= 8 and rng.random() < 0.6:
                tg1 = int(rng.integers(3, T - 2))
                keep_patch[:, :, :, :, tg1] = False

    keep_vox = np.repeat(np.repeat(np.repeat(keep_patch, 2, axis=1), 2, axis=2), 2, axis=3)
    y_masked = np.where(keep_vox, y_obs, np.nan)
    H_mask = ~np.any(np.isfinite(y_masked), axis=0)
    if not all_missing and not H_mask.any():
        y_masked[:, :2, :2, :2, min(2, T - 1)] = np.nan
        H_mask = ~np.any(np.isfinite(y_masked), axis=0)

    shifts = np.stack([
        np.array(
            [int(rng.integers(0, 2)), int(rng.integers(0, 2)), int(rng.integers(0, 2)), int(rng.integers(0, 4))],
            dtype=np.int64,
        )
        for _ in range(E)
    ], axis=0)
    tokens = pack_tokens(y_masked, shifts)

    # Verify exact lossless packing round-trip
    restored = restore_tokens(tokens, shifts, (D, H, W, T))
    if not np.array_equal(np.isnan(restored), np.isnan(y_masked)):
        raise AssertionError("Token pack/restore NaN mask mismatch")
    fin = np.isfinite(y_masked)
    if fin.any() and not np.array_equal(restored[fin], y_masked[fin]):
        raise AssertionError("Token pack/restore value mismatch")

    packet = dict(
        shape=np.array([D, H, W, T], dtype=np.int64),
        tokens=tokens,
        shift=shifts,
        te=te,
        tr=np.array(tr, dtype=np.float64),
        timing=timing,
        t1=t1,
        flip=flip,
        rf=rf,
        mix=mix,
        delta=delta_nav,
        nav_drift=nav_drift,
        nav_sd=nav_sd,
        anat=anat,
        b0_basis=b0_basis,
        b0_motion=b0_motion,
        b0_amp=b0_amp,
        b0_tau=b0_tau,
        pe_scale=pe_scale,
        maps=maps,
        split=np.array(M, dtype=np.int64),
        design=design,
        amp=amp,
        tau=tau,
        coil=coil,
        drift=drift,
        sd=sd,
    )
    atlas = make_atlas(rng, D, H, W, 10) if D * H * W >= 10 else None
    truth = dict(
        B=B_true,
        N=N_true,
        F=F_true,
        H_mask=H_mask,
        delta_true=delta_true,
        w=w,
        atlas=atlas,
        y_masked=y_masked,
    )
    return packet, truth


def span_max_residual(pred, maps, split):
    """Max absolute residual of returned frames outside calibrated spatial map span."""
    M = int(split)
    res_b = _component_span_residual(pred[0], maps[:M])
    res_n = _component_span_residual(pred[1], maps[M:])
    return max(res_b, res_n)


def _component_span_residual(field, maps_sub):
    U = maps_sub.reshape(maps_sub.shape[0], -1).T
    V = field.reshape(-1, field.shape[-1])
    coef = np.linalg.lstsq(U, V, rcond=None)[0]
    return float(np.max(np.abs(V - U @ coef)))


def eval_clip_metrics(pred, packet, truth):
    """Compute all 6 CONTRACT.md metrics + span residual for one scored clip."""
    D, H, W, T = map(int, packet["shape"])
    B_pred = pred[0]
    N_pred = pred[1]
    eB = B_pred - truth["B"]
    eN = N_pred - truth["N"]
    Hm = truth["H_mask"]

    bold = float(np.sqrt(np.mean(eB[Hm] ** 2)))
    amp = float(np.sqrt(np.mean(eN[Hm] ** 2)))
    tr = float(packet["tr"])
    temp = float(np.sqrt(np.mean(((eB[..., 1:] - eB[..., :-1]) / tr) ** 2)))

    c_pred = compute_conn_pairs(B_pred, truth["atlas"], 10)
    c_true = compute_conn_pairs(truth["B"], truth["atlas"], 10)
    conn = float(np.sqrt(np.mean((c_pred - c_true) ** 2)))

    ii, jj, zz = np.meshgrid(
        np.arange(D, dtype=np.float64),
        np.arange(H, dtype=np.float64),
        np.arange(W, dtype=np.float64),
        indexing="ij",
    )
    wt = packet["timing"][None, None, :]
    F_pred = np.zeros_like(truth["F"])
    for e in range(3):
        te_r = packet["te"][e] / 30.0
        for t in range(T):
            px = ii + truth["delta_true"][t, 0]
            py = jj + truth["delta_true"][t, 1] + packet["pe_scale"][e] * truth["w"][:, :, :, t]
            pz = zz + truth["delta_true"][t, 2]
            t_prev = max(t - 1, 0)
            Se_B = (
                (1.0 - wt) * trilinear_sample(B_pred[..., t], px, py, pz)
                + wt * trilinear_sample(B_pred[..., t_prev], px, py, pz)
            )
            Se_N = (
                (1.0 - wt) * trilinear_sample(N_pred[..., t], px, py, pz)
                + wt * trilinear_sample(N_pred[..., t_prev], px, py, pz)
            )
            F_pred[e, :, :, :, t] = Se_N + te_r * Se_B
    echo = float(np.sqrt(np.mean((F_pred - truth["F"]) ** 2)))
    peak = float(np.max(np.sqrt(np.mean(eB ** 2, axis=(0, 1, 2)))))
    span = span_max_residual(pred, packet["maps"], packet["split"])
    return dict(bold=bold, amp=amp, temp=temp, conn=conn, echo=echo, peak=peak, span=span)
