"""Independent physical mixed-array recording generator strictly per CONTRACT.md."""
import numpy as np
from scipy.fft import idct
import device


REGIMES = ("slip", "ocular", "burst", "memory")
RECORDINGS_PER_REGIME = 16


def encode_leadfield(L: np.ndarray):
    """Encode an arbitrary (C, 16) lead field into (query, gain) for device.field."""
    C, S = L.shape
    assert S == 16
    pos = np.maximum(L, 0.0)
    neg = np.maximum(-L, 0.0)
    eps = 1e-4
    gain = 1.25 * np.maximum(pos.sum(axis=1), neg.sum(axis=1)) + 16.0 * eps + 0.05
    p_pos = np.empty((C, 17), dtype=np.float64)
    p_neg = np.empty((C, 17), dtype=np.float64)
    p_pos[:, :16] = pos / gain[:, None] + eps
    p_neg[:, :16] = neg / gain[:, None] + eps
    p_pos[:, 16] = 1.0 - p_pos[:, :16].sum(axis=1)
    p_neg[:, 16] = 1.0 - p_neg[:, :16].sum(axis=1)
    query = np.empty((C, 34), dtype=np.float64)
    query[:, :17] = np.sqrt(17.0) * np.log(p_pos)
    query[:, 17:34] = np.sqrt(17.0) * np.log(p_neg)
    L_check = device.field(query, gain)
    if np.max(np.abs(L_check - L)) > 1e-12:
        raise RuntimeError(f"Lead field encoding mismatch: {np.max(np.abs(L_check - L))}")
    return L_check, query, gain


def make_physical_array(rng: np.random.Generator, row_norm_target: float = 0.96):
    """Build a 3D spherical-head mixed EEG + axial-gradiometer + magnetometer array."""
    C, S = 64, 16
    # Vary sensor counts slightly around (22, 21, 21) while summing to 64
    base_counts = [22, 21, 21]
    rng.shuffle(base_counts)
    counts = list(base_counts)
    kind = np.concatenate([np.full(n, k, dtype=np.int64) for k, n in enumerate(counts)])

    Q_rot, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(Q_rot) < 0:
        Q_rot[:, 0] *= -1.0

    # 16 cortical dipole sources inside cortical shell (r_src in [0.46, 0.62] helmet radii)
    idx_s = np.arange(S, dtype=np.float64) + 0.5
    phi_s = np.pi * (3.0 - np.sqrt(5.0)) * idx_s + rng.uniform(0.0, 2.0 * np.pi)
    z_s = np.linspace(0.06, 0.93, S) + rng.uniform(-0.04, 0.04, S)
    z_s = np.clip(z_s, -0.05, 0.97)
    r_xy = np.sqrt(np.maximum(1.0 - z_s * z_s, 0.0))
    r_src = rng.uniform(0.46, 0.62, size=S)
    src_pos = (
        np.stack([r_xy * np.cos(phi_s), r_xy * np.sin(phi_s), z_s], axis=1)
        * r_src[:, None]
    ) @ Q_rot.T

    # Mixed tangential + radial dipole orientations so both EEG and MEG observe all sources
    raw_ori = rng.standard_normal((S, 3))
    rad = src_pos / np.linalg.norm(src_pos, axis=1, keepdims=True)
    tang = raw_ori - np.sum(raw_ori * rad, axis=1, keepdims=True) * rad
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    src_ori = 0.85 * tang + 0.45 * rad * rng.choice([-1.0, 1.0], size=(S, 1))
    src_ori /= np.linalg.norm(src_ori, axis=1, keepdims=True)

    L_raw = np.zeros((C, S), dtype=np.float64)
    jac_raw = np.zeros((3, C, S), dtype=np.float64)

    def mag_field(r_c, n_c, r_s, q_s):
        u = r_c[None, :] - r_s  # (S, 3)
        r2 = np.sum(u * u, axis=1)
        r3 = r2 * np.sqrt(r2)
        r5 = r3 * r2
        nxq = np.cross(n_c[None, :], q_s)
        num = np.sum(u * nxq, axis=1)
        val = num / r3
        # Head displacement d shifts r_s -> r_s + d, so u -> u - d, df/dd = -df/du
        df_dd = -(nxq / r3[:, None] - 3.0 * (num / r5)[:, None] * u)
        return val, df_dd.T  # (S,), (3, S)

    offset = 0
    for k, n in enumerate(counts):
        idx_c = np.arange(n, dtype=np.float64) + 0.5
        phi_c = np.pi * (3.0 - np.sqrt(5.0)) * idx_c + rng.uniform(0.0, 2.0 * np.pi)
        z_c = np.linspace(-0.02, 0.96, n) + rng.uniform(-0.03, 0.03, n)
        z_c = np.clip(z_c, -0.10, 0.99)
        r_xy_c = np.sqrt(np.maximum(1.0 - z_c * z_c, 0.0))
        dirs = (
            np.stack([r_xy_c * np.cos(phi_c), r_xy_c * np.sin(phi_c), z_c], axis=1)
            @ Q_rot.T
        )
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        for j in range(n):
            c = offset + j
            dvec = dirs[j]
            if k == 0:
                # Scalp EEG at r = 0.85; moves with head -> jac == 0
                r_c = 0.85 * dvec
                u = r_c[None, :] - src_pos
                r3 = np.sum(u * u, axis=1) ** 1.5
                L_raw[c] = np.sum(u * src_ori, axis=1) / r3
                jac_raw[:, c, :] = 0.0
            elif k == 1:
                # Axial MEG gradiometer: r_inner = 1.00, r_outer = 1.25
                v1, g1 = mag_field(1.00 * dvec, dvec, src_pos, src_ori)
                v2, g2 = mag_field(1.25 * dvec, dvec, src_pos, src_ori)
                L_raw[c] = v1 - v2
                jac_raw[:, c, :] = g1 - g2
            else:
                # MEG magnetometer: r = 1.00
                v, g = mag_field(1.00 * dvec, dvec, src_pos, src_ori)
                L_raw[c] = v
                jac_raw[:, c, :] = g

        sl = slice(offset, offset + n)
        row_norms = np.linalg.norm(L_raw[sl], axis=1, keepdims=True)
        sens = rng.uniform(0.75, 1.25, size=(n, 1)) * rng.choice([-1.0, 1.0], size=(n, 1))
        scale_c = (row_norm_target * sens) / np.maximum(row_norms, 1e-12)
        L_raw[sl] *= scale_c
        jac_raw[:, sl, :] *= scale_c[None, :, :]
        # Clean within-type mean reference of the full array
        L_raw[sl] -= L_raw[sl].mean(axis=0, keepdims=True)
        if k > 0:
            jac_raw[:, sl, :] -= jac_raw[:, sl, :].mean(axis=1, keepdims=True)
        rms_rn = np.sqrt(np.mean(np.sum(L_raw[sl] ** 2, axis=1)))
        L_raw[sl] *= row_norm_target / rms_rn
        jac_raw[:, sl, :] *= row_norm_target / rms_rn
        offset += n

    perm = rng.permutation(C)
    L = L_raw[perm]
    jac = jac_raw[:, perm, :]
    kind = kind[perm]
    jac[:, kind == 0, :] = 0.0

    L_auth, query, gain = encode_leadfield(L)
    return L_auth, jac, kind, query, gain


def _select_absent_and_pairs(rng: np.random.Generator, kind: np.ndarray, L: np.ndarray):
    C = len(kind)
    abs_counts = [6, 5, 5]
    rng.shuffle(abs_counts)
    H_list = []
    for k in range(3):
        idx_k = np.where(kind == k)[0]
        chosen = rng.choice(idx_k, size=abs_counts[k], replace=False)
        H_list.extend(chosen.tolist())
    H = np.array(sorted(H_list), dtype=np.int64)

    pair_kinds = [0, 1, 2, int(np.argmax(abs_counts))]
    rng.shuffle(pair_kinds)
    pairs = []
    used = set()
    for k in pair_kinds:
        avail = [int(c) for c in H if kind[c] == k and int(c) not in used]
        rng.shuffle(avail)
        found = False
        for a_i in range(len(avail)):
            for b_i in range(a_i + 1, len(avail)):
                i, j = avail[a_i], avail[b_i]
                if np.linalg.norm(L[i] - L[j]) > 0.25:
                    pairs.append([i, j])
                    used.add(i)
                    used.add(j)
                    found = True
                    break
            if found:
                break
        if not found:
            # Fallback to any positive-norm pair
            i, j = avail[0], avail[1]
            assert np.linalg.norm(L[i] - L[j]) > 1e-6
            pairs.append([i, j])
            used.add(i)
            used.add(j)
    return H, np.array(pairs, dtype=np.int64)


def _sample_switches(rng: np.random.Generator, B: int = 32, n_sw=None, fixed_bounds=None):
    if fixed_bounds is not None:
        bounds = np.array(fixed_bounds, dtype=np.int64)
        n_int = len(bounds) - 1
    else:
        if n_sw is None:
            n_sw = int(rng.choice([2, 3]))
        n_int = n_sw + 1
        slack = B - 6 * n_int
        cuts = np.sort(rng.integers(0, slack + 1, size=n_int - 1))
        extra = np.diff(np.concatenate([[0], cuts, [slack]]))
        lengths = 6 + extra
        bounds = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    blk_int = np.empty(B, dtype=np.int64)
    for e in range(n_int):
        blk_int[bounds[e]:bounds[e + 1]] = e
    return n_int, bounds, blk_int


def _make_aux(rng: np.random.Generator, T: int = 512):
    aux = np.zeros((2, T), dtype=np.float64)
    t_idx = np.arange(T, dtype=np.float64)
    for j, (k_lo, k_hi) in enumerate([(4, 48), (4, 180)]):
        coeff = np.zeros(T, dtype=np.float64)
        coeff[k_lo:k_hi + 1] = rng.standard_normal(k_hi - k_lo + 1)
        sig = idct(coeff, type=2, norm="ortho")
        sig /= np.sqrt(np.mean(sig * sig))
        c_tr = rng.uniform(40.0, 471.0)
        s_tr = rng.uniform(8.0, 26.0)
        sgn = float(rng.choice([-1.0, 1.0]))
        sig = sig + sgn * 3.0 * np.exp(-0.5 * ((t_idx - c_tr) / s_tr) ** 2)
        sig /= np.sqrt(np.mean(sig * sig))
        aux[j] = sig
    return aux


def verify_recording_invariants(p: dict, truth: dict):
    """Assert every mathematical invariant specified in CONTRACT.md."""
    C, T = 64, 512
    B = 32
    assert p["x"].shape == (C, T) and p["x"].dtype == np.float64
    assert p["valid"].shape == (C, T) and p["valid"].dtype == np.bool_
    assert p["kind"].shape == (C,) and p["kind"].dtype == np.int64
    assert set(np.unique(p["kind"]).tolist()) == {0, 1, 2}
    assert p["query"].shape == (C, 34) and p["query"].dtype == np.float64
    assert p["gain"].shape == (C,) and p["gain"].dtype == np.float64
    assert np.all(p["gain"] > 0)
    assert p["jac"].shape == (3, C, 16) and p["jac"].dtype == np.float64
    assert np.all(p["jac"][:, p["kind"] == 0, :] == 0.0)
    assert p["aux"].shape == (2, T) and p["aux"].dtype == np.float64
    assert np.allclose(np.sqrt(np.mean(p["aux"] ** 2, axis=1)), 1.0, atol=1e-10)
    assert p["tap"].shape == (C,) and np.all((p["tap"] >= 0.0) & (p["tap"] <= 0.5))
    assert p["lag"].shape == (C,) and p["lag"].dtype == np.int64
    assert np.all((p["lag"] >= 1) & (p["lag"] <= 4))
    assert p["sigma"].shape == (C,) and np.all((p["sigma"] >= 0.025) & (p["sigma"] <= 0.098))
    assert p["psd"].shape == (16, T) and np.all(p["psd"] >= 0.0)
    assert np.allclose(p["psd"].sum(axis=1), float(T), atol=1e-9)
    assert p["pairs"].shape == (4, 2) and p["pairs"].dtype == np.int64
    assert p["start"].shape == () and p["start"].dtype == np.int64
    start = int(p["start"])
    assert 0 <= start <= 384 and start % 8 == 0
    assert p["budget"].shape == () and p["budget"].dtype == np.int64
    assert 1024 <= int(p["budget"]) <= 1536

    # Missing entries are numeric zero
    assert np.all(p["x"][~p["valid"]] == 0.0)

    # Absent set H has size 16; valid aligned to 16-sample blocks
    valid_blk = p["valid"].reshape(C, B, 16)
    assert np.all(valid_blk == valid_blk[:, :, :1])
    vb = valid_blk[:, :, 0]
    H = np.where(~vb.any(axis=1))[0]
    assert len(H) == 16 and np.array_equal(H, truth["H"])

    # >= 2 sensors of each kind deliver every block
    for b in range(B):
        for k in range(3):
            assert int(vb[p["kind"] == k, b].sum()) >= 2

    # Pairs are 8 distinct indices in H, matched by kind, positive denom
    L = device.field(p["query"], p["gain"])
    assert np.max(np.abs(L - truth["L"])) < 1e-12
    flat_pairs = p["pairs"].ravel()
    assert len(set(flat_pairs.tolist())) == 8
    H_set = set(H.tolist())
    for i, j in p["pairs"]:
        assert int(i) in H_set and int(j) in H_set
        assert p["kind"][i] == p["kind"][j]
        assert np.linalg.norm(L[i] - L[j]) > 0.0

    # Faults strictly fewer than half of delivered blocks
    n_deliv = int(vb.sum())
    n_fault = int((truth["fault_std"] > 0).sum())
    assert n_fault * 2 < n_deliv

    # g and a average 1.0 per connected kind and interval
    conn = ~np.isin(np.arange(C), H)
    n_int = truth["g"].shape[1]
    assert n_int in (3, 4)
    for e in range(n_int):
        for k in range(3):
            mk = conn & (p["kind"] == k)
            assert abs(float(truth["g"][mk, e].mean()) - 1.0) < 1e-12
            assert abs(float(truth["a"][mk, e].mean()) - 1.0) < 1e-12
            assert np.all(truth["g"][mk, e] > 0.0)
            assert np.all(truth["a"][mk, e] > 0.0)


def generate_scored_recording(regime: str, index: int):
    """Deterministically generate one scored recording for (regime, index)."""
    regime_idx = REGIMES.index(regime)
    seed = 2170000 + regime_idx * 1000 + index * 17 + 31
    rng = np.random.default_rng(seed)

    C, S, T, B = 64, 16, 512, 32
    L, jac, kind, query, gain = make_physical_array(rng, row_norm_target=1.20)
    H, pairs = _select_absent_and_pairs(rng, kind, L)
    H_mask = np.zeros(C, dtype=bool)
    H_mask[H] = True
    conn_mask = ~H_mask

    n_int, bounds, blk_int = _sample_switches(rng, B=B)

    if regime == "slip":
        rho = rng.uniform(0.50, 0.70)
        disp_scale = rng.uniform(0.048, 0.060)
        h_aux = rng.uniform(0.35, 0.58)
        tap_lo, tap_hi = 0.07, 0.29
        lag_choices = [1, 2, 3]
        lag_probs = None
        erase_rate = 0.125
        fault_rate = 0.19
        fault_lo, fault_hi = 0.62, 1.52
        sigma_lo, sigma_hi = 0.050, 0.094
        bw_max = 74.0
    elif regime == "ocular":
        rho = rng.uniform(0.76, 0.96)
        disp_scale = rng.uniform(0.034, 0.050)
        h_aux = rng.uniform(0.68, 0.80)
        tap_lo, tap_hi = 0.07, 0.29
        lag_choices = [1, 2, 3]
        lag_probs = None
        erase_rate = 0.135
        fault_rate = 0.20
        fault_lo, fault_hi = 0.68, 1.65
        sigma_lo, sigma_hi = 0.054, 0.096
        bw_max = 76.0
    elif regime == "burst":
        rho = rng.uniform(0.76, 0.95)
        disp_scale = rng.uniform(0.032, 0.048)
        h_aux = rng.uniform(0.42, 0.65)
        tap_lo, tap_hi = 0.06, 0.28
        lag_choices = [1, 2, 3]
        lag_probs = None
        erase_rate = 0.09
        fault_rate = 0.24
        fault_lo, fault_hi = 0.82, 1.98
        sigma_lo, sigma_hi = 0.040, 0.082
        bw_max = 66.0
    elif regime == "memory":
        rho = rng.uniform(0.75, 0.96)
        disp_scale = rng.uniform(0.034, 0.052)
        h_aux = rng.uniform(0.42, 0.65)
        tap_lo, tap_hi = 0.28, 0.50
        lag_choices = [1, 2, 3, 4]
        lag_probs = [0.15, 0.25, 0.30, 0.30]
        erase_rate = 0.12
        fault_rate = 0.185
        fault_lo, fault_hi = 0.62, 1.60
        sigma_lo, sigma_hi = 0.046, 0.088
        bw_max = 70.0
    else:
        raise ValueError(f"Unknown regime: {regime}")

    sigma = rng.uniform(sigma_lo, sigma_hi, size=C)
    tap = rng.uniform(tap_lo, tap_hi, size=C)
    lag = rng.choice(lag_choices, size=C, p=lag_probs).astype(np.int64)

    # Block erasures
    valid_blk = np.zeros((C, B), dtype=bool)
    valid_blk[conn_mask] = True
    if regime == "burst":
        # Interval-long outages on 2 connected channels per kind
        for k in range(3):
            ck = np.where(conn_mask & (kind == k))[0]
            drop_ch = rng.choice(ck, size=2, replace=False)
            for c in drop_ch:
                e_drop = int(rng.integers(0, n_int))
                valid_blk[c, bounds[e_drop]:bounds[e_drop + 1]] = False
    for c in np.where(conn_mask)[0]:
        b = 0
        while b < B:
            if rng.random() < erase_rate:
                blen = int(rng.integers(1, 4 if regime == "burst" else 3))
                valid_blk[c, b:min(B, b + blen)] = False
                b += blen
            else:
                b += 1
    for c in np.where(conn_mask)[0]:
        if not valid_blk[c].any():
            valid_blk[c, int(rng.integers(0, B))] = True
    for b in range(B):
        for k in range(3):
            ck = np.where(conn_mask & (kind == k))[0]
            delivered = ck[valid_blk[ck, b]]
            if len(delivered) < 2:
                missing = ck[~valid_blk[ck, b]]
                add = rng.choice(missing, size=2 - len(delivered), replace=False)
                valid_blk[add, b] = True
    valid = np.repeat(valid_blk, 16, axis=1)

    # Contact faults
    fault_std = np.zeros((C, B), dtype=np.float64)
    if regime == "burst":
        for c in np.where(conn_mask)[0]:
            b = 0
            while b < B:
                if valid_blk[c, b] and rng.random() < fault_rate * 0.50:
                    blen = int(rng.integers(2, 6))
                    for bb in range(b, min(B, b + blen)):
                        if valid_blk[c, bb]:
                            fault_std[c, bb] = rng.uniform(fault_lo, fault_hi)
                    b += blen
                else:
                    b += 1
    else:
        for c in np.where(conn_mask)[0]:
            for b in range(B):
                if valid_blk[c, b] and rng.random() < fault_rate:
                    fault_std[c, b] = rng.uniform(fault_lo, fault_hi)

    n_deliv = int(valid_blk.sum())
    fault_idx = np.argwhere(fault_std > 0)
    max_faults = (n_deliv - 1) // 2
    if len(fault_idx) > max_faults:
        keep = rng.choice(len(fault_idx), size=max_faults, replace=False)
        new_fs = np.zeros_like(fault_std)
        for idx in keep:
            c, b = fault_idx[idx]
            new_fs[c, b] = fault_std[c, b]
        fault_std = new_fs

    # Range-switched gains g and reference couplings a
    bg = rng.uniform(0.20, 0.31)
    ba = rng.uniform(0.08, 0.20)
    g = np.ones((C, n_int), dtype=np.float64)
    a = np.ones((C, n_int), dtype=np.float64)
    for e in range(n_int):
        for k in range(3):
            ck = np.where(conn_mask & (kind == k))[0]
            ug = rng.uniform(-bg, bg, size=len(ck))
            g[ck, e] = 1.0 + ug - ug.mean()
            ua = rng.uniform(-ba, ba, size=len(ck))
            a[ck, e] = 1.0 + ua - ua.mean()

    # Head displacement AR(1)
    u = np.zeros((3, B), dtype=np.float64)
    u[:, 0] = rng.standard_normal(3)
    for b in range(1, B):
        u[:, b] = rho * u[:, b - 1] + np.sqrt(1.0 - rho * rho) * rng.standard_normal(3)
    d = np.clip(disp_scale * u, -0.10, 0.10)

    # Auxiliary monitors and couplings
    aux = _make_aux(rng, T=T)
    w_aux = rng.uniform(-h_aux, h_aux, size=(C, n_int, 2))

    # Common reference r
    t_sec = np.arange(T, dtype=np.float64) / 256.0
    r = np.zeros((3, T), dtype=np.float64)
    for k in range(3):
        amp = rng.uniform(2.5, 15.0)
        freq = rng.uniform(0.3, 1.8)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        bb = rng.uniform(1.5, 9.0)
        walk = np.cumsum(rng.normal(0.0, 0.08 * amp, size=T))
        r[k] = amp * np.sin(2.0 * np.pi * freq * t_sec + phase) + walk + rng.normal(0.0, bb, size=T)

    # Source PSD and currents J
    psd = np.zeros((S, T), dtype=np.float64)
    for s in range(S):
        f_lo = rng.uniform(0.5, 12.0)
        f_hi = rng.uniform(max(f_lo + 12.0, 24.0), bw_max)
        k_lo = max(1, int(round(f_lo * 4.0)))
        k_hi = min(T - 1, int(round(f_hi * 4.0)))
        freqs = np.arange(k_lo, k_hi + 1, dtype=np.float64) / 4.0
        fp = rng.uniform(f_lo + 2.0, f_hi - 2.0)
        bw = rng.uniform(2.5, 8.5)
        prof = 1.0 / (freqs ** 0.6 + 1.0) + 1.0 * np.exp(-0.5 * ((freqs - fp) / bw) ** 2)
        psd[s, k_lo:k_hi + 1] = prof * (float(T) / prof.sum())
    J = idct(rng.standard_normal((S, T)) * np.sqrt(psd), type=2, norm="ortho", axis=-1)

    # Forward acquisition
    Y = L @ J
    V = np.empty((C, T), dtype=np.float64)
    for b in range(B):
        sl = slice(16 * b, 16 * b + 16)
        Lb = L + d[0, b] * jac[0] + d[1, b] * jac[1] + d[2, b] * jac[2]
        V[:, sl] = Lb @ J[:, sl]
    M = np.empty((C, T), dtype=np.float64)
    t_idx = np.arange(T)
    for c in range(C):
        t_lag = np.maximum(0, t_idx - lag[c])
        M[c] = (1.0 - tap[c]) * V[c] + tap[c] * V[c, t_lag]

    x = np.zeros((C, T), dtype=np.float64)
    for b in range(B):
        e = blk_int[b]
        sl = slice(16 * b, 16 * b + 16)
        for c in range(C):
            if valid_blk[c, b]:
                k = kind[c]
                ns = rng.normal(0.0, np.sqrt(sigma[c] ** 2 + fault_std[c, b] ** 2), size=16)
                x[c, sl] = (
                    g[c, e] * M[c, sl]
                    + a[c, e] * r[k, sl]
                    + w_aux[c, e, 0] * aux[0, sl]
                    + w_aux[c, e, 1] * aux[1, sl]
                    + ns
                )

    start = int(rng.integers(0, 49) * 8)
    budget = int(rng.integers(1024, 1537))

    # NOTE: do NOT include 'L' in worker input dict p (run.py computes p['L'] via device.field!)
    p = dict(
        x=x,
        valid=valid,
        kind=kind,
        query=query,
        gain=gain,
        jac=jac,
        aux=aux,
        tap=tap,
        lag=lag,
        sigma=sigma,
        psd=psd,
        pairs=pairs,
        start=np.array(start, dtype=np.int64),
        budget=np.array(budget, dtype=np.int64),
    )
    truth = dict(
        J=J,
        Y=Y,
        L=L,
        H=H,
        g=g,
        a=a,
        w_aux=w_aux,
        d=d,
        blk_int=blk_int,
        fault_std=fault_std,
    )
    verify_recording_invariants(p, truth)
    return p, truth


def generate_boundary_recordings():
    """Generate 3 adversarial boundary recordings (C=64, T=512) testing hard limits & purity."""
    out = []
    C, S, T, B = 64, 16, 512, 32

    # Boundary 1: zero-source / min-budget (1024) / start=0 / max tap=0.5 / max lag=4 / exact 6-block switches
    rng = np.random.default_rng(2179001)
    L, jac, kind, query, gain = make_physical_array(rng, row_norm_target=0.96)
    H, pairs = _select_absent_and_pairs(rng, kind, L)
    conn_mask = ~np.isin(np.arange(C), H)
    n_int, bounds, blk_int = _sample_switches(rng, B=B, fixed_bounds=[0, 6, 12, 18, 32])
    sigma = np.full(C, 0.025, dtype=np.float64)
    tap = np.full(C, 0.5, dtype=np.float64)
    lag = np.full(C, 4, dtype=np.int64)
    valid_blk = np.zeros((C, B), dtype=bool)
    valid_blk[conn_mask] = True
    # Drop all but 2 sensors per kind on blocks 0, 11, 17, 31
    for b_edge in (0, 11, 17, 31):
        for k in range(3):
            ck = np.where(conn_mask & (kind == k))[0]
            keep = rng.choice(ck, size=2, replace=False)
            valid_blk[ck, b_edge] = False
            valid_blk[keep, b_edge] = True
    valid = np.repeat(valid_blk, 16, axis=1)
    fault_std = np.zeros((C, B), dtype=np.float64)
    g = np.ones((C, n_int), dtype=np.float64)
    a = np.ones((C, n_int), dtype=np.float64)
    aux = _make_aux(rng, T=T)
    psd = np.ones((S, T), dtype=np.float64)  # uniform prior summing to 512
    x = np.zeros((C, T), dtype=np.float64)  # exact zero signal
    p1 = dict(
        x=x, valid=valid, kind=kind, query=query, gain=gain, jac=jac, aux=aux,
        tap=tap, lag=lag, sigma=sigma, psd=psd, pairs=pairs,
        start=np.array(0, dtype=np.int64), budget=np.array(1024, dtype=np.int64),
    )
    tr1 = dict(J=np.zeros((S, T)), Y=np.zeros((C, T)), L=L, H=H, g=g, a=a, fault_std=fault_std)
    verify_recording_invariants(p1, tr1)
    out.append(("boundary_zero_minbudget", p1))

    # Boundary 2: extreme amplitude / huge reference / heavy faults (~45%) / clipped disp +-0.10 / start=384 / budget=1536
    rng = np.random.default_rng(2179002)
    L, jac, kind, query, gain = make_physical_array(rng, row_norm_target=1.0)
    H, pairs = _select_absent_and_pairs(rng, kind, L)
    conn_mask = ~np.isin(np.arange(C), H)
    n_int, bounds, blk_int = _sample_switches(rng, B=B, fixed_bounds=[0, 10, 22, 32])
    sigma = np.full(C, 0.098, dtype=np.float64)
    tap = np.full(C, 0.45, dtype=np.float64)
    lag = rng.choice([1, 2, 3, 4], size=C).astype(np.int64)
    valid_blk = np.zeros((C, B), dtype=bool)
    valid_blk[conn_mask] = True
    valid = np.repeat(valid_blk, 16, axis=1)
    fault_std = np.zeros((C, B), dtype=np.float64)
    deliv_pairs = np.argwhere(valid_blk)
    n_flt = int(0.45 * len(deliv_pairs))
    chosen_flt = rng.choice(len(deliv_pairs), size=n_flt, replace=False)
    for idx in chosen_flt:
        c, b = deliv_pairs[idx]
        fault_std[c, b] = 2.0
    g = np.ones((C, n_int), dtype=np.float64)
    a = np.ones((C, n_int), dtype=np.float64)
    for e in range(n_int):
        for k in range(3):
            ck = np.where(conn_mask & (kind == k))[0]
            ug = rng.uniform(-0.31, 0.31, size=len(ck))
            g[ck, e] = 1.0 + ug - ug.mean()
            ua = rng.uniform(-0.20, 0.20, size=len(ck))
            a[ck, e] = 1.0 + ua - ua.mean()
    d = rng.choice([-0.10, 0.10], size=(3, B))
    aux = _make_aux(rng, T=T)
    w_aux = rng.uniform(-0.80, 0.80, size=(C, n_int, 2))
    t_sec = np.arange(T, dtype=np.float64) / 256.0
    r = np.zeros((3, T), dtype=np.float64)
    for k in range(3):
        r[k] = 15.0 * np.sin(2.0 * np.pi * 1.8 * t_sec) + np.cumsum(rng.normal(0.0, 1.2, size=T)) + rng.normal(0.0, 9.0, size=T)
    psd = np.zeros((S, T), dtype=np.float64)
    psd[:, 4:100] = float(T) / 96.0
    # Extreme Gaussian draw (amplified outlier tail to stress |Z| <= 10 limit)
    J = idct(rng.standard_normal((S, T)) * np.sqrt(psd), type=2, norm="ortho", axis=-1) * 3.0
    V = np.empty((C, T), dtype=np.float64)
    for b in range(B):
        sl = slice(16 * b, 16 * b + 16)
        Lb = L + d[0, b] * jac[0] + d[1, b] * jac[1] + d[2, b] * jac[2]
        V[:, sl] = Lb @ J[:, sl]
    M = np.empty((C, T), dtype=np.float64)
    t_idx = np.arange(T)
    for c in range(C):
        M[c] = (1.0 - tap[c]) * V[c] + tap[c] * V[c, np.maximum(0, t_idx - lag[c])]
    x = np.zeros((C, T), dtype=np.float64)
    for b in range(B):
        e = blk_int[b]
        sl = slice(16 * b, 16 * b + 16)
        for c in range(C):
            if valid_blk[c, b]:
                ns = rng.normal(0.0, np.sqrt(sigma[c] ** 2 + fault_std[c, b] ** 2), size=16)
                x[c, sl] = g[c, e] * M[c, sl] + a[c, e] * r[kind[c], sl] + w_aux[c, e, 0] * aux[0, sl] + w_aux[c, e, 1] * aux[1, sl] + ns
    p2 = dict(
        x=x, valid=valid, kind=kind, query=query, gain=gain, jac=jac, aux=aux,
        tap=tap, lag=lag, sigma=sigma, psd=psd, pairs=pairs,
        start=np.array(384, dtype=np.int64), budget=np.array(1536, dtype=np.int64),
    )
    tr2 = dict(J=J, Y=L @ J, L=L, H=H, g=g, a=a, fault_std=fault_std)
    verify_recording_invariants(p2, tr2)
    out.append(("boundary_extreme_maxstart", p2))

    # Boundary 3: single-block connected channels + single-bin PSD + switch-straddling start=136 + budget=1024
    rng = np.random.default_rng(2179003)
    L, jac, kind, query, gain = make_physical_array(rng, row_norm_target=0.96)
    H, pairs = _select_absent_and_pairs(rng, kind, L)
    conn_mask = ~np.isin(np.arange(C), H)
    n_int, bounds, blk_int = _sample_switches(rng, B=B, fixed_bounds=[0, 8, 16, 24, 32])
    sigma = rng.uniform(0.025, 0.098, size=C)
    tap = np.zeros(C, dtype=np.float64)
    tap[::2] = 0.35
    lag = np.ones(C, dtype=np.int64)
    valid_blk = np.zeros((C, B), dtype=bool)
    valid_blk[conn_mask] = True
    # Make 1 connected sensor of each kind deliver ONLY a single block (missing in 3 of 4 intervals!)
    for k in range(3):
        ck = np.where(conn_mask & (kind == k))[0]
        sparse_c = ck[0]
        valid_blk[sparse_c, :] = False
        valid_blk[sparse_c, k * 8 + 3] = True
    valid = np.repeat(valid_blk, 16, axis=1)
    fault_std = np.zeros((C, B), dtype=np.float64)
    g = np.ones((C, n_int), dtype=np.float64)
    a = np.ones((C, n_int), dtype=np.float64)
    for e in range(n_int):
        for k in range(3):
            ck = np.where(conn_mask & (kind == k))[0]
            ug = rng.uniform(-0.31, 0.31, size=len(ck))
            g[ck, e] = 1.0 + ug - ug.mean()
            ua = rng.uniform(-0.20, 0.20, size=len(ck))
            a[ck, e] = 1.0 + ua - ua.mean()
    d = np.zeros((3, B), dtype=np.float64)
    aux = _make_aux(rng, T=T)
    w_aux = rng.uniform(-0.80, 0.80, size=(C, n_int, 2))
    r = rng.normal(0.0, 5.0, size=(3, T))
    psd = np.zeros((S, T), dtype=np.float64)
    for s in range(S):
        if s < 4:
            # Single-bin narrowband source
            psd[s, 10 + 7 * s] = float(T)
        else:
            psd[s, 2:200] = float(T) / 198.0
    J = idct(rng.standard_normal((S, T)) * np.sqrt(psd), type=2, norm="ortho", axis=-1)
    V = L @ J
    M = np.empty((C, T), dtype=np.float64)
    t_idx = np.arange(T)
    for c in range(C):
        M[c] = (1.0 - tap[c]) * V[c] + tap[c] * V[c, np.maximum(0, t_idx - lag[c])]
    x = np.zeros((C, T), dtype=np.float64)
    for b in range(B):
        e = blk_int[b]
        sl = slice(16 * b, 16 * b + 16)
        for c in range(C):
            if valid_blk[c, b]:
                ns = rng.normal(0.0, sigma[c], size=16)
                x[c, sl] = g[c, e] * M[c, sl] + a[c, e] * r[kind[c], sl] + w_aux[c, e, 0] * aux[0, sl] + w_aux[c, e, 1] * aux[1, sl] + ns
    p3 = dict(
        x=x, valid=valid, kind=kind, query=query, gain=gain, jac=jac, aux=aux,
        tap=tap, lag=lag, sigma=sigma, psd=psd, pairs=pairs,
        start=np.array(136, dtype=np.int64), budget=np.array(1024, dtype=np.int64),
    )
    tr3 = dict(J=J, Y=L @ J, L=L, H=H, g=g, a=a, fault_std=fault_std)
    verify_recording_invariants(p3, tr3)
    out.append(("boundary_sparse_outage", p3))

    return out


def generate_smoke_fixture():
    """Public smoke shape/purity fixture (C=12, T=32)."""
    return dict(
        jac=np.zeros((3, 12, 16), dtype=np.float64),
        aux=np.zeros((2, 32), dtype=np.float64),
        x=np.zeros((12, 32), dtype=np.float64),
        valid=np.ones((12, 32), dtype=bool),
        query=np.zeros((12, 34), dtype=np.float64),
        gain=np.ones(12, dtype=np.float64),
        kind=(np.arange(12, dtype=np.int64) % 3),
        sigma=np.ones(12, dtype=np.float64),
        tap=np.zeros(12, dtype=np.float64),
        lag=np.ones(12, dtype=np.int64),
        psd=np.ones((16, 32), dtype=np.float64),
        budget=np.array(64, dtype=np.int64),
        pairs=np.array([[0, 3], [1, 4], [2, 5], [6, 9]], dtype=np.int64),
        start=np.array(0, dtype=np.int64),
    )
