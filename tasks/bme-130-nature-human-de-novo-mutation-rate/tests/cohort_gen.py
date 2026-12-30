"""Independent generative cohort simulator strictly following CONTRACT.md."""

from __future__ import annotations

import numpy as np

FACTOR_NAMES = (
    ("Separated", "Dense"),
    ("Stable", "Unstable"),
    ("Low clone", "High clone"),
    ("Paired", "Dropout"),
    ("Slow relay", "Fast relay"),
)

DELTA_STEPS = np.array([-4, -2, -1, 1, 2, 4], dtype=np.int64)
STEP_PROBS = np.array([0.06, 0.14, 0.30, 0.30, 0.14, 0.06], dtype=np.float64)
ERROR_OFFSETS = np.array([-2, -1, 0, 1, 2], dtype=np.int64)

# Private deterministic root seeds for the three independent batches.
BATCH_SEEDS = (
    20261230101,
    20261230202,
    20261230303,
)


def _sample_single_length(
    rng: np.random.Generator,
    source: np.ndarray,
    bias: np.ndarray | int,
    q: np.ndarray | float,
) -> np.ndarray:
    """Sample single repeat length in copies given source, offset, and decay q."""
    shape = source.shape
    q_arr = np.broadcast_to(np.asarray(q, dtype=np.float64), shape)
    b_arr = np.broadcast_to(np.asarray(bias, dtype=np.int64), shape)

    u_out = rng.random(shape)
    is_uniform = u_out < 0.01

    q2 = q_arr * q_arr
    denom = 1.0 + 2.0 * q_arr + 2.0 * q2
    p0 = q2 / denom
    p1 = p0 + q_arr / denom
    p2 = p1 + 1.0 / denom
    p3 = p2 + q_arr / denom

    u_err = rng.random(shape)
    err = np.full(shape, 2, dtype=np.int64)
    err = np.where(u_err < p3, 1, err)
    err = np.where(u_err < p2, 0, err)
    err = np.where(u_err < p1, -1, err)
    err = np.where(u_err < p0, -2, err)

    normal_val = source + b_arr + err
    unif_val = rng.integers(1, 65, size=shape, dtype=np.int64)
    return np.where(is_uniform, unif_val, normal_val)


def _draw_windows(
    rng: np.random.Generator, T: int, N: int, is_dense: bool
) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Draw candidate conversion windows for one chromosome."""
    focus = np.full(T, -1, dtype=np.int64)
    windows: list[tuple[int, int, int]] = []
    cur = 0 if is_dense else int(rng.integers(0, 5))
    max_gap = 3 if is_dense else 9
    while cur < T:
        wlen = int(rng.integers(3, 10))
        end = min(T, cur + wlen)
        if end - cur >= 2:
            child = int(rng.integers(0, N))
            focus[cur:end] = child
            windows.append((cur, end - 1, child))
        else:
            break
        cur = end
        if cur >= T:
            break
        cur += int(rng.integers(1, max_gap + 1))
    return focus, windows


def generate_panel(
    rng: np.random.Generator,
    factors: tuple[int, int, int, int, int],
    N: int,
    T: int,
    is_two_row_override: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Generate one autosomal pedigree panel (inputs dict, truth dict)."""
    f_dense, f_unstable, f_highclone, f_dropout, f_fastrelay = factors
    burst = (np.arange(T) % 27) <= 7

    # 1. Positions
    pos = np.cumsum(rng.integers(1, 250000, size=T, dtype=np.int64))

    # 2. Separated / Dense covariates
    focus, windows = _draw_windows(rng, T, N, bool(f_dense))
    start = np.zeros(T, dtype=np.float64)
    for w0, w1, _ in windows:
        start[w0:w1] = rng.uniform(0.13, 0.34, size=w1 - w0)
    paternal = rng.uniform(0.10, 0.90, size=T)
    extend = rng.uniform(0.22, 0.85, size=T)

    switch = np.zeros((T, 2), dtype=np.float64)
    if T > 1:
        sw_burst = 0.018 if f_dense else 0.035
        switch[1:] = rng.uniform(0.004, 0.027, size=(T - 1, 2)) + sw_burst * burst[1:, None]

    r_peer = rng.integers(0, N - 1, size=(T, N, 2), dtype=np.int64)
    peer = r_peer + (r_peer >= np.arange(N, dtype=np.int64)[None, :, None])
    p_contrast_abs = 0.24 if f_dense else 0.43

    # 3. Stable / Unstable covariates
    flip = np.zeros((T, 2), dtype=np.float64)
    flip[0] = rng.uniform(0.05, 0.50, size=2)
    if T > 1:
        fl_burst = 0.060 if f_unstable else 0.008
        flip[1:] = rng.uniform(0.001, 0.012, size=(T - 1, 2)) + fl_burst * burst[1:, None]
    p_anchor_abs = 0.71 if f_unstable else 0.56

    bridge = np.full((T, 2), -1, dtype=np.int64)
    max_span = 11 if f_unstable else 5
    for side in range(2):
        cur = 0
        while cur < T - 1:
            span = int(rng.integers(1, max_span + 1))
            end = min(T - 1, cur + span)
            bridge[end, side] = cur
            cur = end if rng.random() < 0.82 else end + 1

    phase = rng.integers(0, 2, size=(T, 2), dtype=np.int64)
    error = rng.uniform(0.012, 0.054, size=(T, N, 2)) + 0.024 * burst[:, None, None]

    # 4. Low clone / High clone covariates
    unit = rng.integers(1, 11, size=T, dtype=np.int64)
    tight_mask = rng.random(T) < (0.53 if f_highclone else 0.25)
    par_wide = rng.integers(9, 32, size=(T, 2, 2), dtype=np.int64)
    par_tight = rng.integers(12, 20, size=(T, 2, 2), dtype=np.int64)
    par_copies = np.where(tight_mask[:, None, None], par_tight, par_wide)
    par_copies = np.sort(par_copies, axis=-1)
    parents = par_copies * unit[:, None, None]

    mosaic = (
        rng.uniform(0.24, 0.76, size=T)
        if f_highclone
        else rng.uniform(0.09, 0.44, size=T)
    )
    allele = rng.uniform(0.05, 0.95, size=T)
    fraction = rng.uniform(0.46, 0.94, size=T)
    candidate = rng.integers(1, 13, size=T, dtype=np.int64)
    risk = rng.uniform(0.055, 0.18, size=T)
    father = rng.uniform(0.25, 0.83, size=T)

    u_or = rng.random((T, 2))
    orient = np.where(u_or < 0.28, 0.5, np.where(u_or < 0.64, 0.06, 0.94))

    # 5. Paired / Dropout covariates
    p_orth_avail = 0.39 if f_dropout else 0.60
    decay = rng.uniform(0.014, 0.083, size=(T, N, 2))
    decay[:, :, 1] *= 0.55
    dropout = rng.uniform(0.01, 0.09, size=(T, N, 2))
    if f_dropout:
        decay[burst] *= 2.0
        dropout[burst] *= 3.0
    slip = rng.uniform(0.01, 0.14, size=T)
    depth = rng.integers(9, 44, size=(T, N + 2), dtype=np.int64)
    reads = rng.integers(0, 21, size=(T, N), dtype=np.int64)

    # 6. Slow relay / Fast relay covariates
    tracked = rng.choice(N, size=2, replace=False).astype(np.int64)
    relay = np.zeros((T, 2), dtype=np.float64)
    if T > 1:
        relay_hi = 0.070 if f_fastrelay else 0.025
        relay[1:] = rng.uniform(0.002, relay_hi, size=(T - 1, 2))
    recur = rng.uniform(0.05, 0.62 if f_fastrelay else 0.24, size=T)
    p_desc_avail = 0.93 if f_fastrelay else 0.72

    # 7. Two-row boundary panel override
    if is_two_row_override:
        assert T == 2 and N == 2
        flip[:, :] = 0.0
        decay[:, :, :] = 0.0
        switch[0, :] = 0.0
        switch[1, 0] = 1.0
        switch[1, 1] = 0.0
        c0 = int(rng.integers(0, N))
        focus[:] = c0
        windows = [(0, 1, c0)]
        start[0] = 1.0
        start[1] = 0.0
        slip[:] = 1.0
        depth[0, :] = 9
        dropout[0, :, :] = 1.0

    valid = (depth[:, 0:1] >= 10) & (depth[:, 1:2] >= 10) & (depth[:, 2:] >= 10)

    # Window endpoint mask (after any override)
    is_endpoint = np.zeros(T, dtype=bool)
    for w0, w1, _ in windows:
        is_endpoint[w0] = True
        is_endpoint[w1] = True
    p_alt_abs = 0.12 + 0.21 * burst + 0.23 * is_endpoint

    # =========================================================================
    # Draw latent variables and observations according to Observation Model
    # =========================================================================

    # A. Backbone H[T, N, 2] and interval changes X[T, N, 2]
    H = np.zeros((T, N, 2), dtype=np.int64)
    X = np.zeros((T, N, 2), dtype=np.int64)
    H[0] = rng.integers(0, 2, size=(N, 2), dtype=np.int64)
    if T > 1:
        X[1:] = (rng.random((T - 1, N, 2)) < switch[1:, None, :]).astype(np.int64)
        H[1:] = (H[0:1] ^ np.cumsum(X[1:], axis=0)) & 1

    # Flanking contrast[T, N, 2]
    contrast = np.full((T, N, 2), -1, dtype=np.int64)
    if T > 1:
        t_idx = np.arange(1, T)[:, None, None]
        s_idx = np.arange(2)[None, None, :]
        peer_X = X[t_idx, peer[1:], s_idx]
        true_c = X[1:] ^ peer_X
        obs_c = true_c ^ (rng.random((T - 1, N, 2)) < 0.024).astype(np.int64)
        avail_c = rng.random((T - 1, N, 2)) >= p_contrast_abs
        contrast[1:] = np.where(avail_c, obs_c, -1)

    # B. Non-crossover conversion tracts & canonical donor D[T, N, 2]
    D = H.copy()
    for w0, w1, child in windows:
        for t0 in range(w0, w1):
            if rng.random() < start[t0]:
                side = 0 if rng.random() < paternal[t0] else 1
                D[t0, child, side] ^= 1
                D[t0 + 1, child, side] ^= 1
                for t2 in range(t0 + 2, w1 + 1):
                    if rng.random() < extend[t2]:
                        D[t2, child, side] ^= 1
                    else:
                        break
                break

    # C. Assembly reversal F[T, 2], anchor, parity
    F = np.zeros((T, 2), dtype=np.int64)
    F[0] = (rng.random(2) < flip[0]).astype(np.int64)
    if T > 1:
        f_tog = (rng.random((T - 1, 2)) < flip[1:]).astype(np.int64)
        F[1:] = (F[0:1] ^ np.cumsum(f_tog, axis=0)) & 1

    avail_anchor = rng.random((T, 2)) >= p_anchor_abs
    obs_anchor = F ^ (rng.random((T, 2)) < 0.045).astype(np.int64)
    anchor = np.where(avail_anchor, obs_anchor, -1)

    parity = np.full((T, 2), -1, dtype=np.int64)
    for side in range(2):
        ends = np.flatnonzero(bridge[:, side] >= 0)
        if ends.size > 0:
            starts = bridge[ends, side]
            true_par = F[starts, side] ^ F[ends, side]
            parity[ends, side] = true_par ^ (rng.random(ends.size) < 0.012).astype(np.int64)

    # D. Local inherited index L and informative marker alt[T, N, 2]
    L = D ^ F[:, None, :]
    true_alt = (L == phase[:, None, :]).astype(np.int64)
    obs_alt = true_alt ^ (rng.random((T, N, 2)) < error).astype(np.int64)
    avail_alt = rng.random((T, N, 2)) >= p_alt_abs[:, None, None]
    alt = np.where(avail_alt, obs_alt, -1)

    # E. Repeat orientation O[T, 2], inherited listed alleles A[T, N, 2]
    O = (rng.random((T, 2)) >= orient).astype(np.int64)
    A = L ^ O[:, None, :]

    # F. Parental germline mosaicism & child events E_true[T, N]
    has_clone = rng.random(T) < mosaic
    carrier_allele = (rng.random(T) >= allele).astype(np.int64)
    cand_side = (candidate > 6).astype(np.int64)

    t_rows = np.arange(T)[:, None]
    inherited_cand_allele = A[t_rows, np.arange(N)[None, :], cand_side[:, None]]
    is_carrier = has_clone[:, None] & (inherited_cand_allele == carrier_allele[:, None])
    transmits_clone = is_carrier & (rng.random((T, N)) < fraction[:, None])

    # Independent events for everyone who didn't transmit the clone
    indep_occurs = rng.random((T, N)) < risk[:, None]
    indep_side = (rng.random((T, N)) >= father[:, None]).astype(np.int64)
    u_step = rng.random((T, N))
    step_cdf = np.cumsum(STEP_PROBS)
    step_idx = np.searchsorted(step_cdf, u_step)
    step_idx = np.clip(step_idx, 0, 5)
    indep_class = np.where(indep_occurs, 1 + 6 * indep_side + step_idx, 0)

    E_true = np.where(transmits_clone, candidate[:, None], indep_class).astype(np.int64)

    # G. True post-event child repeat lengths in copies Y[T, N, 2]
    Y = np.empty((T, N, 2), dtype=np.int64)
    Y[:, :, 0] = par_copies[t_rows, 0, A[:, :, 0]]
    Y[:, :, 1] = par_copies[t_rows, 1, A[:, :, 1]]

    pat_mut = (E_true >= 1) & (E_true <= 6)
    mat_mut = E_true >= 7
    Y[:, :, 0] += np.where(pat_mut, DELTA_STEPS[np.clip(E_true - 1, 0, 5)], 0)
    Y[:, :, 1] += np.where(mat_mut, DELTA_STEPS[np.clip(E_true - 7, 0, 5)], 0)

    # H. Shared primary offset B[T]
    u_slip = rng.random(T)
    B = np.where(
        u_slip < slip * 0.5,
        -1,
        np.where(u_slip < slip, 1, 0),
    ).astype(np.int64)

    # I. Diploid assays calls[T, N, 2, 2]
    calls = np.zeros((T, N, 2, 2), dtype=np.int64)
    for m in range(2):
        bias_m = B[:, None] if m == 0 else 0
        do_drop = rng.random((T, N)) < dropout[:, :, m]
        pick = rng.integers(0, 2, size=(T, N), dtype=np.int64)
        src0 = np.where(do_drop, np.where(pick == 0, Y[:, :, 0], Y[:, :, 1]), Y[:, :, 0])
        src1 = np.where(do_drop, np.where(pick == 0, Y[:, :, 0], Y[:, :, 1]), Y[:, :, 1])
        z0 = _sample_single_length(rng, src0, bias_m, decay[:, :, m])
        z1 = _sample_single_length(rng, src1, bias_m, decay[:, :, m])
        c_lo = np.minimum(z0, z1) * unit[:, None]
        c_hi = np.maximum(z0, z1) * unit[:, None]
        if m == 0:
            calls[:, :, 0, 0] = c_lo
            calls[:, :, 0, 1] = c_hi
        else:
            avail_orth = rng.random((T, N)) < p_orth_avail
            calls[:, :, 1, 0] = np.where(avail_orth, c_lo, 0)
            calls[:, :, 1, 1] = np.where(avail_orth, c_hi, 0)

    # J. Spanning probe and support
    p0 = calls[:, :, 0, 0]
    p1 = calls[:, :, 0, 1]
    par_flat = parents.reshape(T, 4)
    d0 = np.min(np.abs(p0[:, :, None] - par_flat[:, None, :]), axis=-1)
    d1 = np.min(np.abs(p1[:, :, None] - par_flat[:, None, :]), axis=-1)
    probe = np.where(d1 > d0, p1, p0)
    probe_copies = probe // unit[:, None]
    matches = (Y[:, :, 0] == probe_copies).astype(np.int64) + (
        Y[:, :, 1] == probe_copies
    ).astype(np.int64)
    p_sup = 0.025 + 0.875 * (matches * 0.5)
    support = rng.binomial(reads, p_sup).astype(np.int64)

    # K. Offspring transmission
    link = np.full((T, N), 0.5, dtype=np.float64)
    desc = np.zeros((T, N), dtype=np.int64)
    trace = np.full((T, 2), -1, dtype=np.int64)

    R = np.zeros((T, 2), dtype=np.int64)
    R[0] = rng.integers(0, 2, size=2, dtype=np.int64)
    if T > 1:
        r_tog = (rng.random((T - 1, 2)) < relay[1:]).astype(np.int64)
        R[1:] = (R[0:1] ^ np.cumsum(r_tog, axis=0)) & 1

    for k in range(2):
        c_idx = int(tracked[k])
        r_k = R[:, k]

        # Local marker link
        avail_link = rng.random(T) >= 0.52
        e_loc = rng.uniform(0.014, 0.13, size=T)
        rep_side = r_k ^ (rng.random(T) < e_loc).astype(np.int64)
        link_val = np.where(rep_side == 0, 1.0 - e_loc, e_loc)
        link[:, c_idx] = np.where(avail_link, link_val, 0.5)

        # Trace
        avail_trace = rng.random(T) >= 0.27
        true_d_off = D[np.arange(T), c_idx, r_k]
        obs_trace = true_d_off ^ (rng.random(T) < 0.037).astype(np.int64)
        trace[:, k] = np.where(avail_trace, obs_trace, -1)

        # Offspring length desc
        avail_desc = rng.random(T) < p_desc_avail
        y_off = Y[np.arange(T), c_idx, r_k].copy()
        ev_c = E_true[:, c_idx]
        changed_tx = ((ev_c >= 1) & (ev_c <= 6) & (r_k == 0)) | (
            (ev_c >= 7) & (r_c_eq_1 := (r_k == 1))
        )
        del r_c_eq_1
        do_recur = changed_tx & (rng.random(T) < recur)
        first_delta = np.where(
            (ev_c >= 1) & (ev_c <= 6),
            DELTA_STEPS[np.clip(ev_c - 1, 0, 5)],
            np.where(ev_c >= 7, DELTA_STEPS[np.clip(ev_c - 7, 0, 5)], 0),
        )
        first_sign = np.where(first_delta < 0, -1, 1)
        same_sign = rng.random(T) < 0.82
        step2 = np.where(same_sign, first_sign, -first_sign)
        y_off = np.where(do_recur, y_off + step2, y_off)
        z_off = _sample_single_length(rng, y_off, 0, 0.04)
        desc[:, c_idx] = np.where(avail_desc, z_off * unit, 0)

    inputs = {
        "pos": pos,
        "switch": switch,
        "peer": peer,
        "contrast": contrast,
        "focus": focus,
        "start": start,
        "paternal": paternal,
        "extend": extend,
        "phase": phase,
        "alt": alt,
        "flip": flip,
        "anchor": anchor,
        "bridge": bridge,
        "parity": parity,
        "error": error,
        "unit": unit,
        "parents": parents,
        "orient": orient,
        "risk": risk,
        "father": father,
        "candidate": candidate,
        "mosaic": mosaic,
        "allele": allele,
        "fraction": fraction,
        "recur": recur,
        "depth": depth,
        "valid": valid,
        "calls": calls,
        "decay": decay,
        "dropout": dropout,
        "slip": slip,
        "probe": probe,
        "reads": reads,
        "support": support,
        "tracked": tracked,
        "relay": relay,
        "trace": trace,
        "desc": desc,
        "link": link,
    }
    truth = {
        "D": D.astype(np.int8),
        "E": E_true.astype(np.int8),
    }
    return inputs, truth


def generate_batch(batch_idx: int) -> tuple[list[dict[str, np.ndarray]], list[dict]]:
    """Generate one complete batch of 640 chromosomes (32 combos x 20 panels)."""
    rng = np.random.default_rng(BATCH_SEEDS[batch_idx])
    panels_in: list[dict[str, np.ndarray]] = []
    meta_truth: list[dict] = []

    for combo_id in range(32):
        factors = (
            (combo_id >> 4) & 1,
            (combo_id >> 3) & 1,
            (combo_id >> 2) & 1,
            (combo_id >> 1) & 1,
            combo_id & 1,
        )
        is_all_first = combo_id == 0

        # Panel schedule within each combination (20 chromosomes):
        # 1 special two-child (T=2 if all-first else T=144)
        # 13 standard two-child (T in 62..82)
        # 5 standard three-child (T in 62..82)
        # 1 large-sibship (N=5, T=3 if all-first else N=4, T=16)
        specs: list[tuple[int, int, bool, str]] = []
        if is_all_first:
            specs.append((2, 2, True, "two_row_boundary"))
        else:
            specs.append((2, 144, False, "long_144"))

        for _ in range(13):
            T_val = int(rng.integers(62, 83))
            specs.append((2, T_val, False, "std_2child"))
        for _ in range(5):
            T_val = int(rng.integers(62, 83))
            specs.append((3, T_val, False, "std_3child"))

        if is_all_first:
            specs.append((5, 3, False, "five_child_boundary"))
        else:
            specs.append((4, 16, False, "four_child"))

        for N, T, is_override, kind in specs:
            inp, tr = generate_panel(rng, factors, N, T, is_two_row_override=is_override)
            panels_in.append(inp)
            meta_truth.append(
                {
                    "batch": batch_idx,
                    "combo_id": combo_id,
                    "factors": factors,
                    "N": N,
                    "T": T,
                    "kind": kind,
                    "D": tr["D"],
                    "E": tr["E"],
                    "focus": inp["focus"].copy(),
                    "valid": inp["valid"].copy(),
                    "unit": inp["unit"].copy(),
                    "candidate": inp["candidate"].copy(),
                }
            )

    # Deterministically permute panel order within the batch so workers cannot
    # infer factor labels from ordering.
    perm = rng.permutation(len(panels_in))
    panels_shuffled = [panels_in[i] for i in perm]
    meta_shuffled = [meta_truth[i] for i in perm]
    return panels_shuffled, meta_shuffled
