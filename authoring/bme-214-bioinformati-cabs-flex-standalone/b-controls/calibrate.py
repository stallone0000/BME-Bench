import time
import numpy as np
from scipy.optimize import minimize, nnls


def kabsch(target, query, weights):
    t_com = np.average(target, axis=0, weights=weights)
    q_com = np.average(query, axis=0, weights=weights)
    t = target - t_com
    q = query - q_com
    c = np.dot(weights * t.T, q)
    v, _, w = np.linalg.svd(c)
    d = np.identity(3)
    if np.linalg.det(c) < 0:
        d[2, 2] = -1.0
    rot = np.dot(np.dot(w.T, d), v.T)
    return np.dot(q, rot) + t_com


def align_and_contacts(reference, confidence, coordinates, cutoff):
    n = len(reference)
    f = coordinates.shape[0] * coordinates.shape[1]
    raw = coordinates.reshape(f, n, 3)
    aligned = np.empty_like(raw)
    for idx in range(f):
        aligned[idx] = kabsch(reference, raw[idx], confidence)
    pairs = np.triu_indices(n, 4)
    p = len(pairs[0])
    contacts = np.empty((f, p), dtype=np.float64)
    for idx in range(f):
        diff = aligned[idx, pairs[0]] - aligned[idx, pairs[1]]
        dist = np.sqrt(np.sum(diff * diff, axis=1))
        contacts[idx] = (dist < cutoff).astype(np.float64)
    return aligned, contacts


def compute_observables(X, C, w):
    M = np.einsum("sm,mnc->snc", w, X)
    diff = X[None, :, :, :] - M[:, None, :, :]
    norms = np.linalg.norm(diff, axis=-1)
    A = np.einsum("sm,smn->sn", w, norms)
    D = np.einsum("sm,smic,smjc->sij", w, diff, diff)
    H = w @ C
    return M, A, D, H


def eval_errors(X, C, base, bias, ids, u):
    p = bias * base[None, :]
    p /= p.sum(axis=1, keepdims=True)
    q = bias[:, ids] * u[None, :]
    q /= q.sum(axis=1, keepdims=True)

    Mf, Af, Df, Hf = compute_observables(X, C, p)
    Ma, Aa, Da, Ha = compute_observables(X[ids], C[ids], q)

    V = np.trace(Df, axis1=1, axis2=2)
    J = np.sum(Hf * (1.0 - Hf), axis=1)

    dM = Ma - Mf
    dA = Aa - Af
    dD = Da - Df
    dH = Ha - Hf

    e_pos = np.sum(dM * dM, axis=(1, 2)) / V
    e_exc = np.sum(dA * dA, axis=1) / V
    e_cov = np.sum(dD * dD, axis=(1, 2)) / (V * V)
    e_con = np.sum(dH * dH, axis=1) / J
    return (
        float(np.mean(e_pos)),
        float(np.mean(e_exc)),
        float(np.mean(e_cov)),
        float(np.mean(e_con)),
    )


def exact_loss_and_grad(theta, Xs, Cs, bs, Mf, Af, Df, Hf, V, J, weights_obj):
    wM, wA, wD, wH = weights_obj
    S, k = bs.shape
    th = theta - np.max(theta)
    eu = np.exp(th)
    u = eu / eu.sum()

    ub = bs * u[None, :]
    Z = ub.sum(axis=1)
    q = ub / Z[:, None]  # (S, k)

    Ma = np.einsum("sk,knc->snc", q, Xs)
    diff = Xs[None, :, :, :] - Ma[:, None, :, :]  # (S, k, N, 3)
    norms = np.linalg.norm(diff, axis=-1)         # (S, k, N)
    Aa = np.einsum("sk,skn->sn", q, norms)
    Da = np.einsum("sk,skic,skjc->sij", q, diff, diff)
    Ha = q @ Cs

    dM = Ma - Mf
    dA = Aa - Af
    dD = Da - Df
    dH = Ha - Hf

    eM = np.sum(dM * dM, axis=(1, 2)) / V
    eA = np.sum(dA * dA, axis=1) / V
    eD = np.sum(dD * dD, axis=(1, 2)) / (V * V)
    eH = np.sum(dH * dH, axis=1) / J

    loss = float((wM * eM.mean() + wA * eA.mean() + wD * eD.mean() + wH * eH.mean()))

    # Gradient w.r.t. q (S, k):
    invS = 1.0 / S
    # dL/dM_direct = (2 wM / (S V)) dM
    # Plus indirect through A: dA/dM = -sum_h q_sh (diff_sh / norm_sh)
    safe_norms = np.maximum(norms, 1e-12)
    unit = diff / safe_norms[:, :, :, None]
    # dL/dA = (2 wA / (S V)) dA
    gA = (2.0 * wA * invS / V)[:, None] * dA  # (S, N)
    # Note: dD/dM = -2 sum_h q_sh diff_sh = 0! (because sum_h q_sh diff_sh = 0 identically!)
    gM = (2.0 * wM * invS / V)[:, None, None] * dM - np.einsum("sn,sk,sknc->snc", gA, q, unit)

    # dL/dq from M: gM . Xs
    gq_M = np.einsum("snc,knc->sk", gM, Xs)
    # dL/dq from A: gA . norms
    gq_A = np.einsum("sn,skn->sk", gA, norms)
    # dL/dq from D: gD = (2 wD / (S V^2)) dD; <gD, diff_k diff_k^T>
    gD = (2.0 * wD * invS / (V * V))[:, None, None] * dD  # (S, N, N)
    # temp = einsum("sij,skjc->skic", gD, diff); gq_D = sum_{i,c} diff * temp
    temp = np.einsum("sij,skjc->skic", gD, diff)
    gq_D = np.sum(diff * temp, axis=(2, 3))
    # dL/dq from H: gH = (2 wH / (S J)) dH
    gH = (2.0 * wH * invS / J)[:, None] * dH
    gq_H = gH @ Cs.T

    gq = gq_M + gq_A + gq_D + gq_H  # (S, k)

    # Chain rule q_sh = u_h b_sh / Z_s  =>  dL/d(log u_h) = sum_s q_sh (gq_sh - sum_l q_sl gq_sl)
    # Wait: u_h = exp(theta_h) / sum exp(theta), and q_sh is invariant to scaling u -> c*u!
    # Therefore dL/dtheta_h = sum_s q_sh (gq_sh - sum_l q_sl gq_sl) directly!
    mean_gq = np.sum(q * gq, axis=1, keepdims=True)
    g_theta = np.sum(q * (gq - mean_gq), axis=0)
    return loss, g_theta


def random_rotation(rng):
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q


# ---- Realistic coarse-grained backbone builders ----
def build_helix(n, rng):
    i = np.arange(n, dtype=float)
    r = 2.3 + rng.uniform(-0.08, 0.08)
    omega = 1.745 + rng.uniform(-0.03, 0.03)
    rise = 1.50 + rng.uniform(-0.04, 0.04)
    return np.stack([r * np.cos(i * omega), r * np.sin(i * omega), rise * i], axis=1)


def build_hairpin(n, rng):
    n_strands = 2 if n < 28 else 3
    per = n // n_strands
    pts = []
    for s in range(n_strands):
        m = per if s < n_strands - 1 else (n - per * (n_strands - 1))
        direction = 1.0 if s % 2 == 0 else -1.0
        for k in range(m):
            z = (k if direction > 0 else (m - 1 - k)) * 3.3
            x = s * 4.8 + 0.6 * ((-1) ** k)
            y = 0.8 * np.sin(k * 0.5 + s * 0.7) + 0.4 * s * (s - 1)
            pts.append([x, y, z])
    pts = np.array(pts, dtype=float)
    ang = 0.04 * (pts[:, 2] - pts[:, 2].mean())
    c, sn = np.cos(ang), np.sin(ang)
    pts[:, 0], pts[:, 1] = c * pts[:, 0] - sn * pts[:, 1], sn * pts[:, 0] + c * pts[:, 1]
    return pts


def build_two_domain(n, rng):
    n1 = n // 2 - 2
    nlink = 5
    n2 = n - n1 - nlink
    d1 = build_helix(n1, rng)
    mid1 = n1 // 2
    d1[mid1:] = np.stack([-d1[mid1:, 0] + 6.5, d1[mid1:, 1] + 2.0, d1[mid1 - 1, 2] - (d1[mid1:, 2] - d1[mid1, 2])], axis=1)
    p_end = d1[-1]
    link = np.array([p_end + np.array([2.2 * (k + 1), 1.2 * np.sin(k), 1.5 * (k + 1)]) for k in range(nlink)])
    d2 = build_helix(n2, rng)
    d2 = d2 @ random_rotation(rng).T
    d2 = d2 - d2[0] + link[-1] + np.array([2.5, 1.0, 2.0])
    return np.vstack([d1, link, d2])


def build_bundle3(n, rng):
    h1 = n // 3
    h2 = n // 3
    h3 = n - h1 - h2
    a = build_helix(h1, rng)
    b = build_helix(h2, rng)
    b[:, 2] = a[-1, 2] - b[:, 2]
    b[:, 0] += 7.2
    b[:, 1] += 1.5
    c = build_helix(h3, rng)
    c[:, 0] += 3.6
    c[:, 1] += 6.5
    return np.vstack([a, b, c])


def build_loop_scaffold(n, rng):
    n_core1 = n // 3
    n_loop = max(7, n // 4)
    n_core2 = n - n_core1 - n_loop
    c1 = build_helix(n_core1, rng)
    c2 = build_helix(n_core2, rng)
    c2[:, 2] = c1[-1, 2] - c2[:, 2]
    c2[:, 0] += 6.8
    t = np.linspace(0, 1, n_loop + 2)[1:-1]
    p0, p1 = c1[-1], c2[0]
    loop = (1 - t)[:, None] * p0 + t[:, None] * p1
    loop[:, 2] += 7.5 * np.sin(np.pi * t)
    loop[:, 1] += 3.5 * np.sin(np.pi * t)
    return np.vstack([c1, loop, c2])


def build_core_tail(n, rng):
    n_core = int(round(0.65 * n))
    n_tail = n - n_core
    core = build_bundle3(n_core, rng)
    tail = []
    pos = core[-1].copy()
    dir_v = np.array([1.8, 1.4, 2.5])
    dir_v = dir_v / np.linalg.norm(dir_v) * 3.8
    for k in range(n_tail):
        step = dir_v + np.array([0.8 * np.sin(k * 0.7), 0.8 * np.cos(k * 0.5), 0.3 * np.sin(k)])
        step = step / np.linalg.norm(step) * 3.8
        pos = pos + step
        tail.append(pos.copy())
    return np.vstack([core, np.array(tail)])


def build_barrel(n, rng):
    n_hel = max(7, n // 4)
    n_bar = n - n_hel
    ns = 4
    per = n_bar // ns
    pts = []
    R = 5.6
    for s in range(ns):
        m = per if s < ns - 1 else (n_bar - per * (ns - 1))
        phi0 = s * (2 * np.pi / ns)
        for k in range(m):
            kk = k if s % 2 == 0 else (m - 1 - k)
            phi = phi0 + 0.08 * kk
            z = kk * 3.3
            pts.append([R * np.cos(phi), R * np.sin(phi), z])
    hel = build_helix(n_hel, rng)
    hel[:, 0] += R + 5.0
    hel[:, 1] += 1.0
    return np.vstack([np.array(pts), hel])


def build_solenoid(n, rng):
    i = np.arange(n, dtype=float)
    r = 4.6 + 1.2 * np.sin(i * 0.55)
    theta = i * 0.55
    z = 0.85 * i + 0.9 * np.cos(i * 0.55)
    return np.stack([r * np.cos(theta), r * np.sin(theta), z], axis=1)


def make_smooth_modes(ref, kind, n_modes, rng):
    n = len(ref)
    s = np.linspace(0, 1, n)
    modes = []
    com = ref.mean(axis=0)
    rel = ref - com

    for m in range(n_modes):
        if kind == "hinge" and m == 0:
            hinge = n // 2
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            pivot = ref[hinge]
            w_h = 1.0 / (1.0 + np.exp(-(np.arange(n) - hinge) / 1.5))
            disp = w_h[:, None] * np.cross(axis[None, :], ref - pivot[None, :])
        elif kind == "loop" and m < 2:
            c1 = n // 3
            c2 = c1 + max(7, n // 4)
            env = np.zeros(n)
            idx = np.arange(c1, c2)
            env[idx] = np.sin(np.pi * (idx - c1 + 1) / (len(idx) + 1)) ** 1.3
            vec = rng.normal(size=3)
            vec /= np.linalg.norm(vec)
            disp = env[:, None] * vec[None, :] * (1.0 + 0.35 * np.cos(np.pi * (m + 1) * s))[:, None]
            disp += 0.08 * np.sin(np.pi * (m + 1) * s)[:, None] * rng.normal(size=(1, 3))
        elif kind == "tail" and m < 2:
            n_core = int(round(0.65 * n))
            env = np.zeros(n)
            t = np.linspace(0, 1, n - n_core)
            env[n_core:] = (t ** 1.1) * np.cos(0.5 * np.pi * m * t)
            vec = rng.normal(size=3)
            vec /= np.linalg.norm(vec)
            disp = env[:, None] * vec[None, :]
            disp[:n_core] += 0.06 * (rel[:n_core] / (np.linalg.norm(rel[:n_core], axis=1, keepdims=True) + 1.0)) * (1 if m == 0 else -0.5)
        else:
            if m % 3 == 0:
                k_freq = (m // 3) + 1
                phase = rng.uniform(0, np.pi)
                amp_vec = rng.normal(size=(3,))
                amp_vec /= np.linalg.norm(amp_vec)
                wave = np.sin(np.pi * k_freq * s + phase)
                disp = wave[:, None] * amp_vec[None, :]
                amp2 = rng.normal(size=(3,))
                amp2 -= np.dot(amp2, amp_vec) * amp_vec
                amp2 /= np.linalg.norm(amp2) + 1e-12
                disp += 0.45 * np.cos(np.pi * k_freq * s + phase)[:, None] * amp2[None, :]
            elif m % 3 == 1:
                axis = rng.normal(size=3)
                axis /= np.linalg.norm(axis)
                angle_prof = (s - 0.5) * np.pi * 0.5 * (1.0 + 0.3 * np.sin(2 * np.pi * s))
                disp = angle_prof[:, None] * np.cross(axis[None, :], rel) / (np.std(rel) + 1.0)
            else:
                disp = rel * (0.3 * np.cos(np.pi * ((m // 3) + 1) * s))[:, None] / (np.std(rel) + 1.0)
                disp += 0.35 * np.sin(np.pi * ((m // 3) + 1) * s)[:, None] * rng.normal(size=(1, 3))
        rms = np.sqrt(np.mean(np.sum(disp * disp, axis=1)))
        modes.append(disp / (rms + 1e-12))
    return np.stack(modes, axis=0)


def generate_trajectory(regime_id, traj_idx, seed):
    rng = np.random.default_rng(seed)

    # 12 diverse protein flexibility regimes varying geometry, motion localization/amplitude,
    # occupancy shifts, contact cutoffs, restraint selectivity, and compression budget.
    # Multi-mode ENM-like decaying spectrum (4-6 modes) + bonded local thermal fluctuations.
    cfgs = {
        0:  dict(name="R01_helix_bend",          geom="helix",      mode_kind="global", N=(22, 30), R=(2, 3), T=(45, 55), S=3, k=(15, 19), n_modes=4, n_basins=3, amp=2.1, jitter=0.036, cutoff=6.5, sel=1.55, skew=0.35),
        1:  dict(name="R02_hairpin_zip",         geom="hairpin",    mode_kind="global", N=(22, 32), R=(2, 3), T=(45, 55), S=4, k=(18, 22), n_modes=4, n_basins=3, amp=2.3, jitter=0.036, cutoff=7.0, sel=1.65, skew=0.45),
        2:  dict(name="R03_two_domain_hinge",    geom="two_domain", mode_kind="hinge",  N=(34, 46), R=(2, 3), T=(50, 60), S=4, k=(20, 26), n_modes=4, n_basins=3, amp=3.1, jitter=0.040, cutoff=8.2, sel=1.70, skew=0.45),
        3:  dict(name="R04_localized_loop",      geom="loop",       mode_kind="loop",   N=(30, 42), R=(2, 3), T=(45, 55), S=4, k=(20, 26), n_modes=4, n_basins=3, amp=2.6, jitter=0.036, cutoff=7.5, sel=1.60, skew=0.40),
        4:  dict(name="R05_core_disordered_tail",geom="core_tail",  mode_kind="tail",   N=(26, 38), R=(2, 3), T=(45, 60), S=4, k=(19, 25), n_modes=4, n_basins=3, amp=2.9, jitter=0.040, cutoff=7.8, sel=1.80, skew=0.60),
        5:  dict(name="R06_three_helix_shear",   geom="bundle3",    mode_kind="global", N=(34, 46), R=(2, 4), T=(40, 50), S=4, k=(21, 27), n_modes=4, n_basins=3, amp=2.3, jitter=0.036, cutoff=7.6, sel=1.60, skew=0.35),
        6:  dict(name="R07_rare_basin_boost",    geom="hairpin",    mode_kind="global", N=(24, 34), R=(2, 3), T=(50, 60), S=4, k=(19, 25), n_modes=4, n_basins=3, amp=2.4, jitter=0.036, cutoff=7.2, sel=2.40, skew=1.45),
        7:  dict(name="R08_tight_budget",        geom="helix",      mode_kind="global", N=(18, 26), R=(2, 3), T=(45, 60), S=3, k=(12, 15), n_modes=3, n_basins=2, amp=2.1, jitter=0.034, cutoff=6.5, sel=1.75, skew=0.45),
        8:  dict(name="R09_six_state_opposing",  geom="barrel",     mode_kind="global", N=(30, 42), R=(2, 3), T=(50, 65), S=6, k=(24, 30), n_modes=4, n_basins=3, amp=2.3, jitter=0.036, cutoff=7.8, sel=1.75, skew=0.50),
        9:  dict(name="R10_large_multireplica",  geom="solenoid",   mode_kind="global", N=(52, 68), R=(4, 4), T=(40, 50), S=4, k=(24, 30), n_modes=4, n_basins=3, amp=2.6, jitter=0.040, cutoff=9.2, sel=1.60, skew=0.40),
        10: dict(name="R11_small_sharp",         geom="hairpin",    mode_kind="global", N=(14, 20), R=(2, 3), T=(24, 32), S=4, k=(14, 18), n_modes=3, n_basins=3, amp=2.0, jitter=0.034, cutoff=6.4, sel=2.10, skew=0.65),
        11: dict(name="R12_anisotropic_solenoid",geom="solenoid",   mode_kind="global", N=(34, 46), R=(3, 4), T=(40, 50), S=5, k=(24, 30), n_modes=4, n_basins=4, amp=2.7, jitter=0.038, cutoff=8.6, sel=1.80, skew=0.65),
    }
    c = cfgs[regime_id]
    N = int(rng.integers(c["N"][0], c["N"][1] + 1))
    R = int(rng.integers(c["R"][0], c["R"][1] + 1))
    T = int(rng.integers(c["T"][0], c["T"][1] + 1))
    F = R * T
    S = c["S"]
    k = int(rng.integers(c["k"][0], c["k"][1] + 1))
    k = min(k, F - 1)

    builders = {
        "helix": build_helix,
        "hairpin": build_hairpin,
        "two_domain": build_two_domain,
        "bundle3": build_bundle3,
        "loop": build_loop_scaffold,
        "core_tail": build_core_tail,
        "barrel": build_barrel,
        "solenoid": build_solenoid,
    }
    ref = builders[c["geom"]](N, rng)
    ref -= ref.mean(axis=0)

    if c["mode_kind"] == "hinge":
        conf = np.ones(N)
        conf[N // 2:] = rng.uniform(0.15, 0.35, size=N - N // 2)
    elif c["mode_kind"] == "tail":
        n_core = int(round(0.65 * N))
        conf = np.ones(N)
        conf[n_core:] = rng.uniform(0.1, 0.25, size=N - n_core)
    elif regime_id == 11:
        conf = np.exp(rng.uniform(-1.5, 0.5, size=N))
    else:
        conf = rng.uniform(0.5, 1.5, size=N)

    modes = make_smooth_modes(ref, c["mode_kind"], c["n_modes"], rng)
    nb = c["n_basins"]
    centers = rng.normal(0, 1.2, size=(nb, c["n_modes"]))
    centers *= (1.65 / (np.linalg.norm(centers, axis=1, keepdims=True) + 0.3))
    if regime_id == 6:
        b_probs = np.array([0.78, 0.14, 0.08])[:nb]
        b_probs /= b_probs.sum()
    else:
        raw_p = np.exp(rng.normal(0, c["skew"], size=nb))
        b_probs = raw_p / raw_p.sum()

    z = np.empty((F, c["n_modes"]))
    basin_ids = np.empty(F, dtype=int)
    for r in range(R):
        rp = b_probs * np.exp(rng.normal(0, 0.22, size=nb))
        rp /= rp.sum()
        b_r = rng.choice(nb, size=T, p=rp)
        if r == 0 and T >= nb * 3:
            for bi in range(nb):
                b_r[bi] = bi
        basin_ids[r * T:(r + 1) * T] = b_r
        scales = rng.uniform(0.22, 0.38, size=(nb, c["n_modes"]))
        for t in range(T):
            idx = r * T + t
            bi = b_r[t]
            z[idx] = centers[bi] + rng.normal(0, scales[bi])

    mode_amps = c["amp"] * (0.56 ** np.arange(c["n_modes"]))
    coords = ref[None, :, :] + np.einsum("fm,m,mnc->fnc", z, mode_amps, modes)
    raw_jit = rng.normal(0, c["jitter"], size=coords.shape)
    smooth_jit = 0.55 * raw_jit + 0.225 * np.roll(raw_jit, 1, axis=1) + 0.225 * np.roll(raw_jit, -1, axis=1)
    coords += smooth_jit

    coords_rt = np.empty_like(coords)
    for idx in range(F):
        rot = random_rotation(rng)
        trans = rng.uniform(-15.0, 15.0, size=3)
        coords_rt[idx] = coords[idx] @ rot.T + trans[None, :]
    coordinates = coords_rt.reshape(R, T, N, 3)

    if regime_id == 6:
        target_b = np.array([0.82, 0.12, 0.06])
        base = np.empty(F)
        for bi in range(nb):
            mask = basin_ids == bi
            if mask.any():
                w = np.exp(rng.normal(0, 0.2, size=mask.sum()))
                base[mask] = target_b[bi] * w / w.sum()
        base /= base.sum()
    else:
        base = np.exp(rng.normal(0, 0.30 * c["skew"] + 0.12, size=F))
        base /= base.sum()

    ones_row = int(traj_idx % S)
    bias = np.ones((S, F), dtype=np.float64)
    z_std = (z - z.mean(axis=0)) / (z.std(axis=0) + 1e-8)
    for s in range(S):
        if s == ones_row:
            continue
        if regime_id == 6 and s != ones_row:
            target_basin = ((s if s < ones_row else s - 1) % (nb - 1)) + 1
            d2 = np.sum((z - centers[target_basin]) ** 2, axis=1)
            energy = c["sel"] * 0.72 * d2 / (np.std(d2) + 1e-8)
            energy -= np.min(energy)
            bias[s] = np.exp(-np.clip(energy, 0.0, 4.8))
        else:
            direction = rng.normal(size=c["n_modes"])
            direction /= np.linalg.norm(direction)
            proj = z_std @ direction
            if s % 2 == 0:
                energy = c["sel"] * 0.62 * proj
            else:
                target = rng.uniform(-1.1, 1.1)
                energy = c["sel"] * 0.48 * (proj - target) ** 2
            energy -= np.min(energy)
            bias[s] = np.exp(-np.clip(energy, 0.0, 4.5))
    bias = np.maximum(bias, 1e-3)
    cutoff = c["cutoff"] + rng.uniform(-0.25, 0.25)
    return c["name"], ref, conf, coordinates, cutoff, base, bias, k


def solve_prototype(X, C, base, bias, k):
    F, N, _ = X.shape
    S = bias.shape[0]
    p = bias * base[None, :]
    Z_full = p.sum(axis=1)
    p = p / Z_full[:, None]
    b_tilde = bias / Z_full[:, None]

    Mf, Af, Df, Hf = compute_observables(X, C, p)
    V = np.trace(Df, axis1=1, axis2=2)
    J = np.sum(Hf * (1.0 - Hf), axis=1)

    wM = 1.0 / (0.0216 ** 2)
    wA = 1.0 / (0.0219 ** 2)
    wD = 1.0 / (0.0364 ** 2)
    wH = 1.0 / (0.0908 ** 2)
    wZ = 0.05 * (wM + wA + wD + wH)

    K = np.zeros((F, F), dtype=np.float64)
    for s in range(S):
        bt = b_tilde[s]
        dx = X - Mf[s][None, :, :]
        dx_flat = dx.reshape(F, 3 * N)
        GM = (dx_flat @ dx_flat.T) / V[s]
        norms = np.linalg.norm(dx, axis=-1) - Af[s][None, :]
        GA = (norms @ norms.T) / V[s]
        cross = np.einsum("fnc,gnd->fgcd", dx, dx)
        G_raw = np.sum(cross * cross, axis=(2, 3))
        gD = G_raw @ p[s]
        d2 = float(p[s] @ gD)
        GD = (G_raw - gD[:, None] - gD[None, :] + d2) / (V[s] * V[s])
        dC = C - Hf[s][None, :]
        GH = (dC @ dC.T) / J[s]
        dZ = bt - 1.0
        GZ = np.outer(dZ, dZ)
        K += (bt[:, None] * bt[None, :]) * (wM * GM + wA * GA + wD * GD + wH * GH) + wZ * GZ

    K = 0.5 * (K + K.T)
    eigvals, eigvecs = np.linalg.eigh(K)
    keep = eigvals > 1e-11 * max(eigvals[-1], 1.0)
    Phi = (np.sqrt(eigvals[keep])[:, None]) * eigvecs[:, keep].T
    col_n2 = np.sum(Phi * Phi, axis=0)

    def solve_simplex_weights(sel):
        A = Phi[:, sel]
        lam = np.sqrt(np.mean(np.sum(A * A, axis=0)) + 1.0) * 50.0
        A_aug = np.vstack([A, np.full((1, len(sel)), lam)])
        b_aug = np.zeros(A.shape[0] + 1)
        b_aug[-1] = lam
        w, _ = nnls(A_aug, b_aug)
        s_w = w.sum()
        return (w / s_w) if s_w > 0 else np.full(len(sel), 1.0 / len(sel))

    selected = [int(np.argmin(col_n2))]
    u_sel = np.array([1.0])

    while len(selected) < k:
        r = Phi[:, selected] @ u_sel
        dots = r @ Phi
        r2 = float(r @ r)
        diff2 = r2 - 2.0 * dots + col_n2
        num = r2 - dots
        alpha = np.clip(num / np.maximum(diff2, 1e-18), 0.0, 1.0)
        new_err = r2 - 2.0 * alpha * num + (alpha ** 2) * diff2
        new_err[selected] = np.inf
        best_f = int(np.argmin(new_err))
        selected.append(best_f)
        u_sel = solve_simplex_weights(selected)

    sel_arr = np.array(selected, dtype=int)
    u_sel = solve_simplex_weights(sel_arr)
    cur_obj = float(np.sum((Phi[:, sel_arr] @ u_sel) ** 2))
    in_sel = np.zeros(F, dtype=bool)
    in_sel[sel_arr] = True

    for _pass in range(3):
        improved = False
        for pos in np.argsort(u_sel):
            old_f = sel_arr[pos]
            r_wo = Phi[:, sel_arr] @ u_sel - u_sel[pos] * Phi[:, old_f]
            w_p = max(u_sel[pos], 1.0 / k)
            cand_err = np.sum(r_wo ** 2) + 2.0 * w_p * (r_wo @ Phi) + (w_p ** 2) * col_n2
            cand_err[in_sel] = np.inf
            n_try = min(6, F - k)
            top_cands = np.argpartition(cand_err, max(0, n_try - 1))[:n_try]
            best_cand = -1
            best_val = cur_obj - 1e-10
            best_w = None
            for cand in top_cands:
                if in_sel[cand]:
                    continue
                trial = sel_arr.copy()
                trial[pos] = cand
                w_try = solve_simplex_weights(trial)
                val = float(np.sum((Phi[:, trial] @ w_try) ** 2))
                if val < best_val:
                    best_val = val
                    best_cand = int(cand)
                    best_w = w_try
            if best_cand >= 0:
                in_sel[old_f] = False
                in_sel[best_cand] = True
                sel_arr[pos] = best_cand
                u_sel = best_w
                cur_obj = best_val
                improved = True
        if not improved:
            break

    u_init = np.maximum(u_sel, 1e-4 / k)
    u_init /= u_init.sum()
    theta0 = np.log(u_init)
    theta0 -= theta0.mean()
    res = minimize(
        exact_loss_and_grad,
        theta0,
        args=(X[sel_arr], C[sel_arr], bias[:, sel_arr], Mf, Af, Df, Hf, V, J, (wM, wA, wD, wH)),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 80, "ftol": 1e-12},
    )
    th = res.x - np.max(res.x)
    u_final = np.exp(th)
    u_final = np.maximum(u_final, 1e-12)
    u_final /= u_final.sum()
    return sel_arr, u_final


def solve_kmedoids_base(X, C, base, bias, k):
    F = X.shape[0]
    flat = X.reshape(F, -1)
    sq = np.sum(flat * flat, axis=1)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (flat @ flat.T), 0.0)
    medoids = [int(np.argmin(D2 @ base))]
    min_d = D2[medoids[0]].copy()
    while len(medoids) < k:
        cand = int(np.argmax(min_d * base))
        if cand in medoids:
            cand = next(i for i in range(F) if i not in medoids)
        medoids.append(cand)
        min_d = np.minimum(min_d, D2[cand])
    medoids = np.array(medoids, dtype=int)
    for _ in range(10):
        assign = np.argmin(D2[medoids], axis=0)
        changed = False
        for ci in range(k):
            members = np.where(assign == ci)[0]
            if len(members) == 0:
                continue
            sub_cost = D2[np.ix_(members, members)] @ base[members]
            best = members[int(np.argmin(sub_cost))]
            if best != medoids[ci]:
                medoids[ci] = best
                changed = True
        if not changed:
            break
    assign = np.argmin(D2[medoids], axis=0)
    u = np.array([base[assign == ci].sum() for ci in range(k)], dtype=float)
    u = np.maximum(u, 1e-9)
    u /= u.sum()
    return medoids, u


def solve_strong_medoid_reweight(X, C, base, bias, k):
    F, N, _ = X.shape
    p = bias * base[None, :]
    p /= p.sum(axis=1, keepdims=True)
    p_bar = p.mean(axis=0)

    flat_x = X.reshape(F, -1)
    flat_x = (flat_x - flat_x.mean(axis=0)) / (np.sqrt(np.mean(np.sum((flat_x - flat_x.mean(axis=0))**2, axis=1))) + 1e-8)
    flat_c = (C - C.mean(axis=0)) / (np.sqrt(np.mean(np.sum((C - C.mean(axis=0))**2, axis=1))) + 1e-8)
    feat = np.hstack([flat_x, 0.5 * flat_c])
    sq = np.sum(feat * feat, axis=1)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (feat @ feat.T), 0.0)

    medoids = [int(np.argmin(D2 @ p_bar))]
    min_d = D2[medoids[0]].copy()
    while len(medoids) < k:
        cand = int(np.argmax(min_d * p_bar))
        if cand in medoids:
            cand = next(i for i in range(F) if i not in medoids)
        medoids.append(cand)
        min_d = np.minimum(min_d, D2[cand])
    medoids = np.array(medoids, dtype=int)
    for _ in range(15):
        assign = np.argmin(D2[medoids], axis=0)
        changed = False
        for ci in range(k):
            members = np.where(assign == ci)[0]
            if len(members) == 0:
                continue
            sub_cost = D2[np.ix_(members, members)] @ p_bar[members]
            best = members[int(np.argmin(sub_cost))]
            if best != medoids[ci]:
                medoids[ci] = best
                changed = True
        if not changed:
            break

    Mf, Af, Df, Hf = compute_observables(X, C, p)
    V = np.trace(Df, axis1=1, axis2=2)
    J = np.sum(Hf * (1.0 - Hf), axis=1)
    assign = np.argmin(D2[medoids], axis=0)
    u0 = np.array([base[assign == ci].sum() for ci in range(k)], dtype=float)
    u0 = np.maximum(u0, 1e-4 / k)
    u0 /= u0.sum()
    th0 = np.log(u0)
    w_obj = (1.0/0.0216**2, 1.0/0.0219**2, 1.0/0.0364**2, 1.0/0.0908**2)
    res = minimize(
        exact_loss_and_grad,
        th0,
        args=(X[medoids], C[medoids], bias[:, medoids], Mf, Af, Df, Hf, V, J, w_obj),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 80, "ftol": 1e-12},
    )
    th = res.x - np.max(res.x)
    u = np.exp(th)
    u = np.maximum(u, 1e-12)
    u /= u.sum()
    return medoids, u


def solve_single_state_coreset(X, C, base, bias, k):
    """Strong single-state coreset: solves full moment-matching on unbiased base state only."""
    return solve_prototype(X, C, base, np.ones((1, len(base))), k)


def run_benchmark(n_per_regime=8):
    solvers = {
        "prototype_oracle": solve_prototype,
        "ctrl3_kmedoids_base": solve_kmedoids_base,
        "ctrl4a_strong_medoid_reweight": solve_strong_medoid_reweight,
        "ctrl4b_single_state_coreset": solve_single_state_coreset,
    }
    limits_pool = (0.0216, 0.0219, 0.0364, 0.0908)
    limits_max = (0.0340, 0.0368, 0.0644, 0.1500)

    t0 = time.time()
    data = []
    for r in range(12):
        reg_list = []
        for j in range(n_per_regime):
            name, ref, conf, coords, cutoff, base, bias, k = generate_trajectory(r, j, seed=20000 + r * 100 + j)
            X, C = align_and_contacts(ref, conf, coords, cutoff)
            p = bias * base[None, :]
            p /= p.sum(axis=1, keepdims=True)
            _, _, Df, Hf = compute_observables(X, C, p)
            V = np.trace(Df, axis1=1, axis2=2)
            J = np.sum(Hf * (1.0 - Hf), axis=1)
            assert np.all(V > 1e-6), f"V<=0 in {name} {j}"
            assert np.all(J > 1e-6), f"J<=0 in {name} {j}: {J}"
            reg_list.append((name, X, C, base, bias, k))
        data.append(reg_list)
    print(f"Generated {12 * n_per_regime} trajectories in {time.time() - t0:.2f}s")

    for sname, fn in solvers.items():
        ts = time.time()
        reg_scores = np.zeros((12, 4))
        for r in range(12):
            errs = []
            for name, X, C, base, bias, k in data[r]:
                ids, u = fn(X, C, base, bias, k)
                errs.append(eval_errors(X, C, base, bias, ids, u))
            reg_scores[r] = np.sqrt(np.mean(errs, axis=0))
        pooled = np.sqrt(np.mean(reg_scores ** 2, axis=0))
        worst = np.max(reg_scores, axis=0)
        elapsed = time.time() - ts
        hr_p = [(1 - pooled[i] / limits_pool[i]) * 100 for i in range(4)]
        hr_w = [(1 - worst[i] / limits_max[i]) * 100 for i in range(4)]
        print(f"\n=== {sname} ({elapsed:.2f}s for {12*n_per_regime} trajs) ===")
        print(f"  Pooled: Pos={pooled[0]:.4f} ({hr_p[0]:+5.1f}%), Exc={pooled[1]:.4f} ({hr_p[1]:+5.1f}%), Cov={pooled[2]:.4f} ({hr_p[2]:+5.1f}%), Con={pooled[3]:.4f} ({hr_p[3]:+5.1f}%)")
        print(f"  Worst : Pos={worst[0]:.4f} ({hr_w[0]:+5.1f}%), Exc={worst[1]:.4f} ({hr_w[1]:+5.1f}%), Cov={worst[2]:.4f} ({hr_w[2]:+5.1f}%), Con={worst[3]:.4f} ({hr_w[3]:+5.1f}%)")
        for r in range(12):
            rname = data[r][0][0]
            print(f"    {rname:26s}: Pos={reg_scores[r,0]:.4f} Exc={reg_scores[r,1]:.4f} Cov={reg_scores[r,2]:.4f} Con={reg_scores[r,3]:.4f}")


if __name__ == "__main__":
    run_benchmark(n_per_regime=24)
