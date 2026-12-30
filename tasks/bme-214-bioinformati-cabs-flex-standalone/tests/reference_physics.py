"""Independent float64 reference implementation of the archive physics and scoring."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

POOLED_LIMITS = {
    "position": 0.0533,
    "excursion": 0.0400,
    "covariance": 0.0666,
    "contact": 0.1339,
    "process": 0.001112,
}

REGIME_LIMITS = {
    "position": 0.05385,
    "excursion": 0.0408,
    "covariance": 0.0679,
    "contact": 0.1369,
    "process": 0.001130,
}

AXES = ("position", "excursion", "covariance", "contact", "process")


def ref_superimpose(reference: np.ndarray, coordinates: np.ndarray, confidence: np.ndarray) -> np.ndarray:
    """Weighted rigid Kabsch superimposition of every frame onto reference."""
    ref = np.asarray(reference, dtype=np.float64)
    w = np.asarray(confidence, dtype=np.float64)
    w_norm = w / np.sum(w)
    t_com = np.sum(w_norm[:, None] * ref, axis=0)
    t_centered = ref - t_com
    wt = w[:, None] * t_centered

    flat = np.asarray(coordinates, dtype=np.float64).reshape(-1, ref.shape[0], 3)
    aligned = np.empty_like(flat)
    for f in range(flat.shape[0]):
        q = flat[f]
        q_com = np.sum(w_norm[:, None] * q, axis=0)
        q_centered = q - q_com
        cov = wt.T @ q_centered
        u_mat, _, vt_mat = np.linalg.svd(cov)
        d_mat = np.eye(3, dtype=np.float64)
        if np.linalg.det(cov) < 0.0:
            d_mat[2, 2] = -1.0
        rot = vt_mat.T @ d_mat @ u_mat.T
        aligned[f] = q_centered @ rot + t_com
    return aligned


def ref_contacts(aligned_x: np.ndarray, cutoff: float) -> np.ndarray:
    """Binary contact matrix C of shape (F, P) with strict Euclidean distance < cutoff."""
    f_count, n_res, _ = aligned_x.shape
    pairs = np.triu_indices(n_res, 4)
    diff = aligned_x[:, pairs[0], :] - aligned_x[:, pairs[1], :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    return (dist < float(cutoff)).astype(np.float64)


def ref_fractions(weights: np.ndarray, bias: np.ndarray, contacts: np.ndarray):
    """Independent two-pass pulse labeling, competitive capture, and relaxation."""
    p = np.asarray(weights, dtype=np.float64)
    p = p / np.sum(p)
    bias_arr = np.asarray(bias, dtype=np.float64)
    c_mat = np.asarray(contacts, dtype=np.float64)
    s_steps, f_count = bias_arr.shape
    p_pairs = c_mat.shape[1]
    n_res = (7.0 + np.sqrt(1.0 + 8.0 * p_pairs)) / 2.0

    c_counts = np.sum(c_mat, axis=1)
    hamming = c_counts[:, None] + c_counts[None, :] - 2.0 * (c_mat @ c_mat.T)
    hamming = np.maximum(hamming, 0.0)
    conductance = np.exp(-hamming / (0.65 * n_res))
    protection = np.exp(-c_counts / n_res)

    m_state = np.zeros((2, f_count), dtype=np.float64)
    m_state[0] = p.copy()

    w_rows = []
    l_vals = []
    y_vals = []

    for alpha, tau in ((0.35, 0.45), (0.48, 0.90)):
        for s_idx in range(s_steps):
            b_aff = bias_arr[s_idx]
            v_probe = bias_arr[(s_idx + 1) % s_steps]
            rate = 0.8 * protection * v_probe / (1.0 + v_probe)
            transfer = m_state[0] * (-np.expm1(-rate))
            a_state = np.empty_like(m_state)
            a_state[0] = m_state[0] - transfer
            a_state[1] = m_state[1] + transfer

            eff = np.vstack([b_aff, 3.0 * np.sqrt(b_aff)])

            def balance(log_a: float) -> float:
                return float(np.sum(a_state / (1.0 + np.exp(-log_a) / eff)) - alpha)

            log_a = brentq(balance, -40.0, 40.0, xtol=1e-14)
            h_cap = 1.0 / (1.0 + np.exp(-log_a) / eff)
            one_m_h = 1.0 / (1.0 + np.exp(log_a) * eff)

            u_coll = (a_state * h_cap) / alpha
            d_free = (a_state * one_m_h) / (1.0 - alpha)

            l_vals.append(log_a)
            totals = np.sum(u_coll, axis=1)
            w_rows.append(u_coll[0] / totals[0])
            w_rows.append(u_coll[1] / totals[1])
            y_vals.append(totals[1])

            jump = tau * conductance * p[None, :]
            out_rate = np.sum(jump, axis=1)
            m_state = d_free * (1.0 - out_rate)[None, :] + d_free @ jump

    end_totals = np.sum(m_state, axis=1)
    w_rows.append(m_state[0] / end_totals[0])
    w_rows.append(m_state[1] / end_totals[1])
    y_vals.append(end_totals[1])

    return (
        np.asarray(w_rows, dtype=np.float64),
        np.asarray(l_vals, dtype=np.float64),
        np.asarray(y_vals, dtype=np.float64),
    )


def ref_profiles(aligned_x: np.ndarray, weights_w: np.ndarray):
    """Exact weighted means M, excursions A, and displacement covariances D."""
    x_arr = np.asarray(aligned_x, dtype=np.float64)
    w_arr = np.asarray(weights_w, dtype=np.float64)
    if x_arr.ndim == 4:
        x_arr = x_arr.reshape(-1, x_arr.shape[2], 3)
    m_arr = np.einsum("bf,fnd->bnd", w_arr, x_arr)
    diff = x_arr[None, :, :, :] - m_arr[:, None, :, :]
    norms = np.sqrt(np.sum(diff * diff, axis=-1))
    a_arr = np.einsum("bf,bfn->bn", w_arr, norms)
    d_arr = np.einsum("bf,bfid,bfjd->bij", w_arr, diff, diff)
    d_arr = 0.5 * (d_arr + np.swapaxes(d_arr, -1, -2))
    return m_arr, a_arr, d_arr


def expected_flat_shapes(n_res: int, s_steps: int, k_rep: int):
    b_stages = 2 * s_steps + 1
    b_rows = 2 * b_stages
    p_pairs = (n_res - 4) * (n_res - 3) // 2
    return [
        ("ids", (k_rep,)),
        ("u", (k_rep,)),
        ("M", (b_rows, n_res, 3)),
        ("A", (b_rows, n_res)),
        ("D", (b_rows, n_res, n_res)),
        ("H", (b_rows, p_pairs)),
        ("L", (b_stages - 1,)),
        ("Y", (b_stages,)),
    ]


def unpack_flat_output(flat_out: np.ndarray, n_res: int, s_steps: int, k_rep: int):
    arr = np.asarray(flat_out)
    if arr.ndim != 1:
        raise ValueError(f"expected 1D flat output, got shape {arr.shape}")
    if not np.isrealobj(arr) or not np.all(np.isfinite(arr)):
        raise ValueError("output contains non-real or non-finite values")
    arr = arr.astype(np.float64, copy=False)
    specs = expected_flat_shapes(n_res, s_steps, k_rep)
    total_len = sum(int(np.prod(sh)) for _, sh in specs)
    if arr.size != total_len:
        raise ValueError(f"expected flat length {total_len}, got {arr.size}")
    parsed = {}
    pos = 0
    for name, shape in specs:
        sz = int(np.prod(shape))
        parsed[name] = arr[pos : pos + sz].reshape(shape)
        pos += sz
    return parsed


def verify_and_reconstruct(
    flat_out: np.ndarray,
    reference: np.ndarray,
    confidence: np.ndarray,
    coordinates: np.ndarray,
    cutoff: float,
    base: np.ndarray,
    bias: np.ndarray,
    k_rep: int,
    precomputed_full=None,
):
    """Validate archive invariants, replica conservation, and 1e-7 reconstruction."""
    r_count, t_count, n_res, _ = coordinates.shape
    f_count = r_count * t_count
    s_steps = bias.shape[0]

    parsed = unpack_flat_output(flat_out, n_res, s_steps, k_rep)
    ids_f = parsed["ids"]
    if not np.all(np.floor(ids_f) == ids_f):
        raise ValueError("archive ids are not exact integer values")
    ids = ids_f.astype(np.int64)
    if np.any(ids < 0) or np.any(ids >= f_count):
        raise ValueError("archive ids out of range [0, F)")
    if len(np.unique(ids)) != k_rep:
        raise ValueError("archive ids are not distinct")

    u_vec = parsed["u"]
    if not np.all(u_vec > 0.0):
        raise ValueError("archive weights must be strictly positive")
    if abs(float(np.sum(u_vec)) - 1.0) > 1e-9:
        raise ValueError(f"archive weights sum {np.sum(u_vec)} deviates from 1 by > 1e-9")

    # Replica inventory conservation
    reps = ids // t_count
    for r_idx in range(r_count):
        target_mass = float(np.sum(base[r_idx * t_count : (r_idx + 1) * t_count]))
        got_mass = float(np.sum(u_vec[reps == r_idx]))
        if abs(got_mass - target_mass) > 1e-9:
            raise ValueError(
                f"replica {r_idx} inventory violation: got {got_mass:.12g}, expected {target_mass:.12g}"
            )

    if precomputed_full is None:
        x_full = ref_superimpose(reference, coordinates, confidence)
        c_full = ref_contacts(x_full, cutoff)
    else:
        x_full, c_full = precomputed_full["X"], precomputed_full["C"]

    w_arch, l_arch, y_arch = ref_fractions(u_vec, bias[:, ids], c_full[ids])
    m_arch, a_arch, d_arch = ref_profiles(x_full[ids], w_arch)
    h_arch = w_arch @ c_full[ids]

    reconstructed = {
        "M": m_arch,
        "A": a_arch,
        "D": d_arch,
        "H": h_arch,
        "L": l_arch,
        "Y": y_arch,
    }
    max_recon_err = 0.0
    for key, ref_val in reconstructed.items():
        err = float(np.max(np.abs(parsed[key] - ref_val)))
        if err > max_recon_err:
            max_recon_err = err
        if err > 1e-7:
            raise ValueError(f"reconstruction mismatch on {key}: max abs err {err:.3e} > 1e-7")

    return ids, u_vec, reconstructed, max_recon_err


def compute_full_reference(reference, confidence, coordinates, cutoff, base, bias):
    x_full = ref_superimpose(reference, coordinates, confidence)
    c_full = ref_contacts(x_full, cutoff)
    w_full, l_full, y_full = ref_fractions(base, bias, c_full)
    m_full, a_full, d_full = ref_profiles(x_full, w_full)
    h_full = w_full @ c_full
    v_trace = np.einsum("bii->b", d_full)
    j_var = np.sum(h_full * (1.0 - h_full), axis=1)
    return {
        "X": x_full,
        "C": c_full,
        "W": w_full,
        "M": m_full,
        "A": a_full,
        "D": d_full,
        "H": h_full,
        "L": l_full,
        "Y": y_full,
        "V": v_trace,
        "J": j_var,
    }


def compute_trajectory_errors(full_ref: dict, arch_rec: dict) -> dict[str, float]:
    v_trace = full_ref["V"]
    j_var = full_ref["J"]
    dm = arch_rec["M"] - full_ref["M"]
    da = arch_rec["A"] - full_ref["A"]
    dd = arch_rec["D"] - full_ref["D"]
    dh = arch_rec["H"] - full_ref["H"]
    dl = arch_rec["L"] - full_ref["L"]
    dy = arch_rec["Y"] - full_ref["Y"]

    return {
        "position": float(np.mean(np.sum(dm * dm, axis=(1, 2)) / v_trace)),
        "excursion": float(np.mean(np.sum(da * da, axis=1) / v_trace)),
        "covariance": float(np.mean(np.sum(dd * dd, axis=(1, 2)) / (v_trace * v_trace))),
        "contact": float(np.mean(np.sum(dh * dh, axis=1) / j_var)),
        "process": float(np.mean(dl * dl) + 16.0 * np.mean(dy * dy)),
    }
