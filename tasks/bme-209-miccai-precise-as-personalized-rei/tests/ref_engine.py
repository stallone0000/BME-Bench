"""Independent mathematical & physical reference verifier engine for the 4-view valve service.

Derived strictly from CONTRACT.md using exact degree-<=9 Chebyshev-Lobatto polynomial
representation, exact Clenshaw-Curtis integration, and Bernstein + Chebyshev derivative-root
global maximization over the continuous interval z in [0, 1].
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Exact degree-<=9 polynomial machinery on z in [0, 1]
# ---------------------------------------------------------------------------

POLY_DEG = 9
N_NODES = POLY_DEG + 1  # 10 Chebyshev-Lobatto nodes on [0, 1]

# Nodes x_m = -cos(m * pi / 9) in [-1, 1], mapped to z_m = (1 + x_m) / 2 in [0, 1]
_X_NODES = -np.cos(np.pi * np.arange(N_NODES, dtype=np.float64) / POLY_DEG)
Z_NODES = 0.5 * (1.0 + _X_NODES)  # strictly ascending, Z_NODES[0]=0.0, Z_NODES[-1]=1.0


def _build_poly_matrices():
    # Vandermonde for Chebyshev T_k(x_m): T_mat[m, k] = T_k(x_m)
    t_mat = np.zeros((N_NODES, N_NODES), dtype=np.float64)
    for k in range(N_NODES):
        c = np.zeros(k + 1, dtype=np.float64)
        c[k] = 1.0
        t_mat[:, k] = np.polynomial.chebyshev.chebval(_X_NODES, c)
    # Nodal values -> Chebyshev coefficients: c = CHEB_FROM_VAL @ y
    cheb_from_val = np.linalg.inv(t_mat)

    # Exact Clenshaw-Curtis quadrature weights on [0, 1]:
    # int_0^1 p(z) dz = 0.5 * int_-1^1 p(x) dx = 0.5 * sum_{k even} (2 / (1 - k^2)) * c_k
    cheb_int = np.zeros(N_NODES, dtype=np.float64)
    for k in range(0, N_NODES, 2):
        cheb_int[k] = 1.0 / (1.0 - k * k)
    quad_weights = cheb_int @ cheb_from_val

    # Nodal values -> degree-9 Bernstein coefficients on [0, 1]:
    # V_bern[m, i] = C(9, i) * z_m^i * (1 - z_m)^(9 - i)
    v_bern = np.zeros((N_NODES, N_NODES), dtype=np.float64)
    for i in range(N_NODES):
        binom = math.comb(POLY_DEG, i)
        v_bern[:, i] = binom * (Z_NODES ** i) * ((1.0 - Z_NODES) ** (POLY_DEG - i))
    bern_from_val = np.linalg.inv(v_bern)

    return cheb_from_val, quad_weights, bern_from_val


CHEB_FROM_VAL, QUAD_WEIGHTS, BERN_FROM_VAL = _build_poly_matrices()


def exact_poly_max_on_unit_interval(vals_batch: np.ndarray) -> np.ndarray:
    """Compute exact max_{z in [0, 1]} P(z) for a batch of degree-<=9 polynomials
    given by their values at Z_NODES.

    Parameters
    ----------
    vals_batch : ndarray of shape (..., 10)
        Values at Z_NODES.

    Returns
    -------
    max_vals : ndarray of shape (...)
        Exact global maximum on [0, 1].
    """
    orig_shape = vals_batch.shape[:-1]
    flat = np.asarray(vals_batch, dtype=np.float64).reshape(-1, N_NODES)
    out = np.empty(flat.shape[0], dtype=np.float64)

    # Start with max over the 10 Chebyshev-Lobatto nodes (includes endpoints 0 and 1)
    node_max = flat.max(axis=1)
    # Bernstein upper bound: if max(bern_coeffs) <= node_max + 1e-15, node_max is already exact!
    bern = flat @ BERN_FROM_VAL.T
    bern_max = bern.max(axis=1)
    out[:] = node_max

    # Refine any row where interior peak could exceed node_max
    need_refine = np.flatnonzero(bern_max > node_max + 1e-15)
    if need_refine.size > 0:
        cheb_sub = flat[need_refine] @ CHEB_FROM_VAL.T
        for idx_pos, row_idx in enumerate(need_refine):
            c = cheb_sub[idx_pos]
            dc = np.polynomial.chebyshev.chebder(c)
            # Trim near-zero trailing coefficients for numerical stability
            scale = float(np.max(np.abs(dc)))
            if scale == 0.0:
                continue
            nz = np.flatnonzero(np.abs(dc) > scale * 1e-14)
            if nz.size == 0:
                continue
            dc_trim = dc[: nz[-1] + 1]
            if dc_trim.size <= 1:
                continue
            roots = np.polynomial.chebyshev.chebroots(dc_trim)
            real_roots = roots[np.abs(roots.imag) < 1e-9].real
            in_dom = real_roots[(real_roots >= -1.0 - 1e-12) & (real_roots <= 1.0 + 1e-12)]
            if in_dom.size > 0:
                in_dom = np.clip(in_dom, -1.0, 1.0)
                cand = np.polynomial.chebyshev.chebval(in_dom, c)
                m = float(np.max(cand))
                if m > out[row_idx]:
                    out[row_idx] = m
    return out.reshape(orig_shape)


def exact_poly_exceeds_zero(vals_batch: np.ndarray, scales: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fast exact certification of whether max_{z in [0, 1]} P(z) > 0 for degree-<=9 polynomials.

    Uses Bernstein upper bound as a fast certified-negative prefilter on normalized polynomials,
    then runs exact Chebyshev derivative root maximization on all remaining entries.

    Returns (exceeds_mask, exact_max_unnormalized).
    """
    orig_shape = vals_batch.shape[:-1]
    flat = np.asarray(vals_batch, dtype=np.float64).reshape(-1, N_NODES)
    sc = np.asarray(scales, dtype=np.float64).reshape(-1)
    safe_sc = np.where(sc > 0.0, sc, 1.0)
    norm_flat = flat / safe_sc[:, None]

    # Bernstein convex hull upper bound on normalized polynomial
    bern_max = (norm_flat @ BERN_FROM_VAL.T).max(axis=1)
    node_max = norm_flat.max(axis=1)

    # Certified <= 0 if bern_max < -1e-11 (well below 0 even accounting for ~1e3 cond)
    # Certified > 0 immediately if node_max > 0.0
    # Compute exact max on anything not clearly negative (bern_max >= -1e-11)
    exact_norm_max = node_max.copy()
    check_idx = np.flatnonzero(bern_max >= -1e-11)
    if check_idx.size > 0:
        exact_norm_max[check_idx] = exact_poly_max_on_unit_interval(norm_flat[check_idx])

    exceeds = exact_norm_max > 0.0
    exact_max = exact_norm_max * safe_sc
    return exceeds.reshape(orig_shape), exact_max.reshape(orig_shape)


# ---------------------------------------------------------------------------
# History lattice (18,321 rows, layers 1 / 20 / 300 / 3000 / 15000)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HistoryTree:
    n_rows: int
    layer_offsets: Tuple[int, ...]  # (0, 1, 21, 321, 3321, 18321)
    histories: Tuple[Tuple[Tuple[int, int], ...], ...]
    depth: np.ndarray          # (18321,) int32
    parent: np.ndarray         # (18321,) int32
    last_action: np.ndarray    # (18321,) int32 (0 at root, else 1..4)
    last_slot: np.ndarray      # (18321,) int32 (-1 at root, else 0..3)
    last_code: np.ndarray      # (18321,) int32 (-1 at root, else 0..4)
    last_plane: np.ndarray     # (18321,) int32 (0 at root, else 1..2)
    used_mask: np.ndarray      # (18321,) int32 bitmask over 4 slots
    children: np.ndarray       # (18321, 4, 5) int32 (-1 if invalid)
    slot_codes: np.ndarray     # (18321, 4) int32 (0..4, 4=unattempted or dropout)
    has_usable: np.ndarray     # (18321,) bool


def _build_history_tree() -> HistoryTree:
    layers: List[List[Tuple[Tuple[int, int], ...]]] = [[()]]
    for d in range(1, 5):
        cur: List[Tuple[Tuple[int, int], ...]] = []
        for h in layers[d - 1]:
            used = {a for a, _ in h}
            for a in (1, 2, 3, 4):
                if a in used:
                    continue
                for k in range(5):
                    cur.append(h + ((a, k),))
        layers.append(cur)

    offsets = [0]
    all_h: List[Tuple[Tuple[int, int], ...]] = []
    for lyr in layers:
        all_h.extend(lyr)
        offsets.append(len(all_h))

    assert tuple(offsets) == (0, 1, 21, 321, 3321, 18321), offsets
    n_rows = len(all_h)
    idx_map = {h: i for i, h in enumerate(all_h)}

    depth = np.zeros(n_rows, dtype=np.int32)
    parent = np.full(n_rows, -1, dtype=np.int32)
    last_action = np.zeros(n_rows, dtype=np.int32)
    last_slot = np.full(n_rows, -1, dtype=np.int32)
    last_code = np.full(n_rows, -1, dtype=np.int32)
    last_plane = np.zeros(n_rows, dtype=np.int32)
    used_mask = np.zeros(n_rows, dtype=np.int32)
    children = np.full((n_rows, 4, 5), -1, dtype=np.int32)
    slot_codes = np.full((n_rows, 4), 4, dtype=np.int32)
    has_usable = np.zeros(n_rows, dtype=bool)

    for i, h in enumerate(all_h):
        d = len(h)
        depth[i] = d
        if d > 0:
            parent[i] = idx_map[h[:-1]]
            a, k = h[-1]
            last_action[i] = a
            last_slot[i] = a - 1
            last_code[i] = k
            last_plane[i] = 1 + ((a - 1) // 2)
            m = 0
            usable = False
            for aa, kk in h:
                j = aa - 1
                m |= (1 << j)
                slot_codes[i, j] = kk
                if kk < 4:
                    usable = True
            used_mask[i] = m
            has_usable[i] = usable
        if d < 4:
            for j in range(4):
                if (used_mask[i] >> j) & 1:
                    continue
                a = j + 1
                for k in range(5):
                    children[i, j, k] = idx_map[h + ((a, k),)]

    return HistoryTree(
        n_rows=n_rows,
        layer_offsets=tuple(offsets),
        histories=tuple(all_h),
        depth=depth,
        parent=parent,
        last_action=last_action,
        last_slot=last_slot,
        last_code=last_code,
        last_plane=last_plane,
        used_mask=used_mask,
        children=children,
        slot_codes=slot_codes,
        has_usable=has_usable,
    )


TREE = _build_history_tree()


# ---------------------------------------------------------------------------
# Independent StudyReader reference (strictly from CONTRACT.md)
# ---------------------------------------------------------------------------

def expected_attention_mask(mask_idx: torch.Tensor | None) -> torch.Tensor | None:
    if mask_idx is None:
        return None
    b = mask_idx.shape[0]
    present = torch.cat([torch.ones((b, 1), dtype=torch.bool), ~mask_idx], dim=1)
    # Present queries attend to present keys; absent queries attend to all keys
    allowed = (~present.unsqueeze(2)) | present.unsqueeze(1)
    return allowed.unsqueeze(1)


@torch.no_grad()
def reference_predict_logits(study_reader_cls, load_reader_fn, bank: np.ndarray, bias0_delta: float = 0.0) -> np.ndarray:
    """Compute exact independent float32 logits of shape (5, 5, 5, 5, 3) using StudyReader."""
    class _RefReader(study_reader_cls):
        def attention_mask(self, mask_idx):
            return expected_attention_mask(mask_idx)

    model = load_reader_fn(_RefReader)
    if bias0_delta != 0.0:
        model.mlp_head[1].bias[0] += bias0_delta

    bank_f32 = np.asarray(bank, dtype=np.float32)
    assert bank_f32.shape == (4, 5, 40)
    # Build all 625 studies in C-order (c0, c1, c2, c3)
    grid = np.indices((5, 5, 5, 5), dtype=np.int64).reshape(4, -1).T  # (625, 4)
    mask_np = (grid == 4)
    studies_np = np.zeros((625, 4, 40), dtype=np.float32)
    for j in range(4):
        obs = ~mask_np[:, j]
        studies_np[obs, j, :] = bank_f32[j, grid[obs, j], :]

    logits_t, _ = model(torch.from_numpy(studies_np), torch.from_numpy(mask_np))
    return logits_t.detach().cpu().numpy().reshape(5, 5, 5, 5, 3).astype(np.float64)


# ---------------------------------------------------------------------------
# Full profile reference computation (kinematics, visibility, joint, safety)
# ---------------------------------------------------------------------------

@dataclass
class ProfileReference:
    t: np.ndarray                    # (18321,)
    F: np.ndarray                    # (18321,)
    T: np.ndarray                    # (18321,)
    H: np.ndarray                    # (18321,)
    L1: np.ndarray                   # (18321,)
    L2: np.ndarray                   # (18321,)
    vis_groups_by_depth: Dict[int, List[np.ndarray]]  # depth -> list of row-index arrays
    acq_legal: np.ndarray            # (18321, 4) bool (after group-wide propagation)
    rel_legal: np.ndarray            # (18321,) bool (with 1e-10 tolerance)
    pred_grade: np.ndarray           # (18321,) int32
    f_nodes: np.ndarray              # (18321, 3, 3, 3, 2, 10) [r, g, y, w, M, z_node]
    joint: np.ndarray                # (18321, 3, 3, 3) [r, g, y, w]
    joint_y: np.ndarray              # (18321, 3, 3) [r, g, y]


def compute_profile_reference(data: Dict[str, np.ndarray], ref_logits: np.ndarray) -> ProfileReference:
    prior = np.asarray(data["prior"], dtype=np.float64)
    tilt = np.asarray(data["tilt"], dtype=np.float64)
    strain = np.asarray(data["strain"], dtype=np.float64)
    emit = np.asarray(data["emit"], dtype=np.float64)
    slip_emit = np.asarray(data["slip_emit"], dtype=np.float64)
    move = np.asarray(data["move"], dtype=np.float64)
    slip_move = np.asarray(data["slip_move"], dtype=np.float64)
    seconds = np.asarray(data["seconds"], dtype=np.float64)
    energy = np.asarray(data["energy"], dtype=np.float64)
    tau = np.asarray(data["tau"], dtype=np.float64)
    lag = np.asarray(data["lag"], dtype=np.float64)
    extra = np.asarray(data["extra"], dtype=np.float64)
    gain = np.asarray(data["gain"], dtype=np.float64)
    relapse = np.asarray(data["relapse"], dtype=np.float64)
    limit = float(np.asarray(data["limit"], dtype=np.float64))

    eff_energy = energy * gain  # (4, 5)
    n = TREE.n_rows

    # 1. Exact deterministic scanner & queue kinematics
    t = np.zeros(n, dtype=np.float64)
    F = np.zeros(n, dtype=np.float64)
    H = np.zeros(n, dtype=np.float64)
    L1 = np.zeros(n, dtype=np.float64)
    L2 = np.zeros(n, dtype=np.float64)
    # Track per-step finish times for visibility
    job_fin = np.full((n, 4), -1.0, dtype=np.float64)

    for d in range(4):
        s_idx, e_idx = TREE.layer_offsets[d], TREE.layer_offsets[d + 1]
        parents = np.arange(s_idx, e_idx, dtype=np.int32)
        p_arr = TREE.last_plane[parents]
        t_p = t[parents]
        F_p = F[parents]
        H_p = H[parents]
        L1_p = L1[parents]
        L2_p = L2[parents]

        for j in range(4):
            b = 1 + (j // 2)
            valid = ((TREE.used_mask[parents] >> j) & 1) == 0
            vp = parents[valid]
            if vp.size == 0:
                continue
            pp = p_arr[valid]
            for k in range(5):
                ch = TREE.children[vp, j, k]
                sec = seconds[d, pp, j, k]
                eng = eff_energy[j, k]
                t_c = t[vp] + sec
                H_c = H[vp] * np.exp(-sec / tau[0]) + 0.6 * eng
                decay_l = np.exp(-sec / tau[1])
                L1_c = L1[vp] * decay_l + (0.4 * eng if b == 1 else 0.0)
                L2_c = L2[vp] * decay_l + (0.4 * eng if b == 2 else 0.0)
                t[ch] = t_c
                H[ch] = H_c
                L1[ch] = L1_c
                L2[ch] = L2_c
                if d > 0:
                    job_fin[ch, :d] = job_fin[vp, :d]
                if k == 4:
                    F[ch] = F[vp]
                    job_fin[ch, d] = -1.0
                else:
                    fc = np.maximum(F[vp], t_c) + lag[j] + extra[j, k]
                    F[ch] = fc
                    job_fin[ch, d] = fc

    T = np.maximum(t, F)

    # 2. Visible history equivalence classes by depth
    vis_groups_by_depth: Dict[int, List[np.ndarray]] = {}
    for d in range(5):
        s_idx, e_idx = TREE.layer_offsets[d], TREE.layer_offsets[d + 1]
        buckets: Dict[Tuple, List[int]] = {}
        for r in range(s_idx, e_idx):
            h = TREE.histories[r]
            tr = t[r]
            key_list = []
            for m in range(d):
                am, km = h[m]
                qm = 0 if km < 3 else km
                if km == 4:
                    vk = 4
                elif job_fin[r, m] <= tr + 1e-9:
                    vk = km
                else:
                    vk = -1
                key_list.append((am, qm, vk))
            key = tuple(key_list)
            buckets.setdefault(key, []).append(r)
        vis_groups_by_depth[d] = [np.array(rows, dtype=np.int32) for rows in buckets.values()]

    # 3. Acquisition legality (row-level then propagated group-wide across visible histories)
    row_acq_legal = np.zeros((n, 4), dtype=bool)
    for d in range(4):
        s_idx, e_idx = TREE.layer_offsets[d], TREE.layer_offsets[d + 1]
        parents = np.arange(s_idx, e_idx, dtype=np.int32)
        for j in range(4):
            valid = ((TREE.used_mask[parents] >> j) & 1) == 0
            vp = parents[valid]
            if vp.size == 0:
                continue
            ch_all = TREE.children[vp, j, :]  # (M, 5)
            ok_t = np.all(t[ch_all] <= limit + 1e-9, axis=1)
            ok_h = np.all((H[ch_all] + np.maximum(L1[ch_all], L2[ch_all])) <= 1.0 + 1e-9, axis=1)
            row_acq_legal[vp, j] = ok_t & ok_h

    acq_legal = row_acq_legal.copy()
    for d in range(4):
        for grp in vis_groups_by_depth[d]:
            if grp.size > 1:
                grp_ok = np.all(row_acq_legal[grp], axis=0)
                acq_legal[grp] = grp_ok[None, :]

    # 4. Exact forward dynamics at the 10 Chebyshev-Lobatto z-nodes
    # f_nodes: (18321, 3, 3, 3, 2, 10) -> [r, g, y, w, M, m]
    f_nodes = np.zeros((n, 3, 3, 3, 2, N_NODES), dtype=np.float64)
    # Depth 0: M=0 has prior * (1 + tilt * (2z - 1)), M=1 is 0
    z_lin = 2.0 * Z_NODES - 1.0  # (10,)
    f_nodes[0, :, :, :, 0, :] = prior[:, :, :, None] * (1.0 + tilt[:, :, :, None] * z_lin[None, None, None, :])

    # Precompute Bernstein slip baseline B[p, j, m]
    one_m_z = 1.0 - Z_NODES
    B_bern = (
        strain[:, :, 0:1] * (one_m_z[None, None, :] ** 2)
        + 2.0 * strain[:, :, 1:2] * (Z_NODES * one_m_z)[None, None, :]
        + strain[:, :, 2:3] * (Z_NODES[None, None, :] ** 2)
    )  # (3, 4, 10)

    for d in range(4):
        s_idx, e_idx = TREE.layer_offsets[d], TREE.layer_offsets[d + 1]
        parents = np.arange(s_idx, e_idx, dtype=np.int32)
        for p in range(3):
            if d == 0 and p != 0:
                continue
            if d > 0 and p == 0:
                continue
            p_mask = TREE.last_plane[parents] == p
            if not np.any(p_mask):
                continue
            p_rows = parents[p_mask]
            for j in range(4):
                b = 1 + (j // 2)
                valid = ((TREE.used_mask[p_rows] >> j) & 1) == 0
                vp = p_rows[valid]
                if vp.size == 0:
                    continue
                L_site = L1[vp] if b == 1 else L2[vp]
                heat_factor = 1.0 - 0.45 * np.minimum(1.0, H[vp] + L_site)  # (N,)
                one_m_B = 1.0 - B_bern[p, j]  # (10,)
                q0 = 1.0 - heat_factor[:, None] * one_m_B[None, :]  # (N, 10)
                q1 = 1.0 - heat_factor[:, None] * one_m_B[None, :] * (1.0 - relapse[p, j])  # (N, 10)

                f0 = f_nodes[vp, :, :, :, 0, :]  # (N, g=3, y=3, w=3, m=10)
                f1 = f_nodes[vp, :, :, :, 1, :]

                s0_w = f0 * (1.0 - q0)[:, None, None, None, :]
                l0_w = f0 * q0[:, None, None, None, :]
                s1_w = f1 * (1.0 - q1)[:, None, None, None, :]
                l1_w = f1 * q1[:, None, None, None, :]

                em_st = emit[d, p, j]       # (y=3, w=3, k=5)
                em_sl = slip_emit[d, p, j]  # (y=3, w=3, k=5)
                mv_st = move[d, p, j]       # (k=5, w=3, v=3)
                mv_sl = slip_move[d, p, j]  # (k=5, w=3, v=3)

                for k in range(5):
                    ch = TREE.children[vp, j, k]
                    # Stable from M=0 -> M'=0
                    m_s0 = s0_w * em_st[None, None, :, :, k, None]
                    f_next0 = np.einsum("ngywm,wv->ngyvm", m_s0, mv_st[k], optimize=True)
                    # Slip from M=0 -> M'=1
                    m_l0 = l0_w * em_sl[None, None, :, :, k, None]
                    # Stable from M=1 -> M'=1
                    m_s1 = s1_w * em_st[None, None, :, :, k, None]
                    # Slip from M=1 -> M'=1
                    m_l1 = l1_w * em_sl[None, None, :, :, k, None]
                    f_next1 = (
                        np.einsum("ngywm,wv->ngyvm", m_l0 + m_l1, mv_sl[k], optimize=True)
                        + np.einsum("ngywm,wv->ngyvm", m_s1, mv_st[k], optimize=True)
                    )
                    f_nodes[ch, :, :, :, 0, :] = f_next0
                    f_nodes[ch, :, :, :, 1, :] = f_next1

    # Exact integration over z in [0, 1] and marginalization over M -> joint (18321, 3, 3, 3)
    f_sum_M = f_nodes.sum(axis=4)  # (18321, g=3, y=3, w=3, m=10)
    joint = np.tensordot(f_sum_M, QUAD_WEIGHTS, axes=([-1], [0]))  # (18321, 3, 3, 3)
    joint_y = joint.sum(axis=3)  # (18321, 3, 3)

    # 5. Predicted grade & exact release legality across ALL (g, z in [0, 1])
    sc = TREE.slot_codes
    row_logits = ref_logits[sc[:, 0], sc[:, 1], sc[:, 2], sc[:, 3]]  # (18321, 3)
    pred_grade = np.argmax(row_logits, axis=1).astype(np.int32)

    # Marginalize final window w and M at each z_node: f_gy[r, g, y, m]
    f_gy = f_sum_M.sum(axis=3)  # (18321, 3, 3, 10)
    f_g_tot = f_gy.sum(axis=2)  # (18321, 3, 10)
    scale_g = f_g_tot.max(axis=2)  # (18321, 3)

    # Build exact degree-<=9 excess polynomial for each (r, g):
    # If D in {0, 1}: P(z) = f_gy[:, :, 2, :] - (0.16 + 1e-10) * f_g_tot
    # If D == 2:      P(z) = f_gy[:, :, 0, :] - (0.20 + 1e-10) * f_g_tot
    is_sig = (pred_grade == 2)
    poly_rel = np.empty((n, 3, N_NODES), dtype=np.float64)
    poly_rel[~is_sig] = f_gy[~is_sig, :, 2, :] - (0.16 + 1e-10) * f_g_tot[~is_sig]
    poly_rel[is_sig] = f_gy[is_sig, :, 0, :] - (0.20 + 1e-10) * f_g_tot[is_sig]

    rel_viol, _ = exact_poly_exceeds_zero(poly_rel, scale_g)  # (18321, 3)
    rel_legal = TREE.has_usable & (~np.any(rel_viol, axis=1))
    rel_legal[0] = False

    return ProfileReference(
        t=t,
        F=F,
        T=T,
        H=H,
        L1=L1,
        L2=L2,
        vis_groups_by_depth=vis_groups_by_depth,
        acq_legal=acq_legal,
        rel_legal=rel_legal,
        pred_grade=pred_grade,
        f_nodes=f_nodes,
        joint=joint,
        joint_y=joint_y,
    )


# ---------------------------------------------------------------------------
# Exact prospective exposure safety evaluation across ALL (V, g, z in [0, 1])
# ---------------------------------------------------------------------------

def evaluate_prospective_exposure(
    data: Dict[str, np.ndarray],
    ref: ProfileReference,
    pi: np.ndarray,
) -> Dict[str, object]:
    """Check prospective exposure safety for every visible history V of depth d in {1, 2, 3},
    every population g in {0, 1, 2}, and every real z in [0, 1].
    """
    strain = np.asarray(data["strain"], dtype=np.float64)
    emit = np.asarray(data["emit"], dtype=np.float64)
    slip_emit = np.asarray(data["slip_emit"], dtype=np.float64)
    move = np.asarray(data["move"], dtype=np.float64)
    slip_move = np.asarray(data["slip_move"], dtype=np.float64)
    energy = np.asarray(data["energy"], dtype=np.float64)
    gain = np.asarray(data["gain"], dtype=np.float64)
    relapse = np.asarray(data["relapse"], dtype=np.float64)
    reserve = np.asarray(data["reserve"], dtype=np.float64)

    eff_energy = energy * gain  # (4, 5)
    one_m_z = 1.0 - Z_NODES
    B_bern = (
        strain[:, :, 0:1] * (one_m_z[None, None, :] ** 2)
        + 2.0 * strain[:, :, 1:2] * (Z_NODES * one_m_z)[None, None, :]
        + strain[:, :, 2:3] * (Z_NODES[None, None, :] ** 2)
    )  # (3, 4, 10)

    # Backward DP: W[r, y, w, M, m] for depths 4 -> 3 -> 2 -> 1
    W = np.zeros((TREE.n_rows, 3, 3, 2, N_NODES), dtype=np.float64)
    for d in (3, 2, 1):
        s_idx, e_idx = TREE.layer_offsets[d], TREE.layer_offsets[d + 1]
        parents = np.arange(s_idx, e_idx, dtype=np.int32)
        for p in (1, 2):
            p_rows = parents[TREE.last_plane[parents] == p]
            if p_rows.size == 0:
                continue
            for j in range(4):
                b = 1 + (j // 2)
                valid = ((TREE.used_mask[p_rows] >> j) & 1) == 0
                vp = p_rows[valid]
                if vp.size == 0:
                    continue
                act_prob = pi[vp, j + 1]  # (N,)
                nz = act_prob > 0.0
                if not np.any(nz):
                    continue
                vp = vp[nz]
                act_prob = act_prob[nz]

                L_site = ref.L1[vp] if b == 1 else ref.L2[vp]
                heat_factor = 1.0 - 0.45 * np.minimum(1.0, ref.H[vp] + L_site)
                one_m_B = 1.0 - B_bern[p, j]
                q0 = 1.0 - heat_factor[:, None] * one_m_B[None, :]
                q1 = 1.0 - heat_factor[:, None] * one_m_B[None, :] * (1.0 - relapse[p, j])

                em_st = emit[d, p, j]       # (y, w, k)
                em_sl = slip_emit[d, p, j]  # (y, w, k)
                mv_st = move[d, p, j]       # (k, w, v)
                mv_sl = slip_move[d, p, j]  # (k, w, v)

                contrib0 = np.zeros((vp.size, 3, 3, N_NODES), dtype=np.float64)
                contrib1 = np.zeros((vp.size, 3, 3, N_NODES), dtype=np.float64)

                for k in range(5):
                    ch = TREE.children[vp, j, k]
                    e_jk = eff_energy[j, k]
                    # Child future value: (N, y=3, v=3, m=10)
                    w_ch0 = W[ch, :, :, 0, :] + e_jk
                    w_ch1 = W[ch, :, :, 1, :] + 2.5 * e_jk

                    # Average over next window v given (k, w)
                    # ew_st0[n, y, w, m] = sum_v mv_st[k, w, v] * w_ch0[n, y, v, m]
                    ew_st0 = np.einsum("wv,nyvm->nywm", mv_st[k], w_ch0, optimize=True)
                    ew_st1 = np.einsum("wv,nyvm->nywm", mv_st[k], w_ch1, optimize=True)
                    ew_sl1 = np.einsum("wv,nyvm->nywm", mv_sl[k], w_ch1, optimize=True)

                    em_st_k = em_st[:, :, k][None, :, :, None]
                    em_sl_k = em_sl[:, :, k][None, :, :, None]

                    contrib0 += (1.0 - q0)[:, None, None, :] * em_st_k * ew_st0 + q0[:, None, None, :] * em_sl_k * ew_sl1
                    contrib1 += (1.0 - q1)[:, None, None, :] * em_st_k * ew_st1 + q1[:, None, None, :] * em_sl_k * ew_sl1

                W[vp, :, :, 0, :] += act_prob[:, None, None, None] * contrib0
                W[vp, :, :, 1, :] += act_prob[:, None, None, None] * contrib1

    # Aggregate over each visible history V at depth d in {1, 2, 3}
    # f_nodes: (18321, g=3, y=3, w=3, M=2, m=10)
    # W:       (18321, y=3, w=3, M=2, m=10)
    n_viol_groups = 0
    max_excess_over_reserve = -np.inf
    worst_detail = None

    for d in (1, 2, 3):
        res_d = float(reserve[d - 1])
        groups = ref.vis_groups_by_depth[d]
        n_grp = len(groups)
        G_poly = np.empty((n_grp, 3, N_NODES), dtype=np.float64)
        D_poly = np.empty((n_grp, 3, N_NODES), dtype=np.float64)
        N_poly = np.empty((n_grp, 3, N_NODES), dtype=np.float64)

        for gi, grp in enumerate(groups):
            f_sub = ref.f_nodes[grp]  # (K, g, y, w, M, m)
            W_sub = W[grp]            # (K, y, w, M, m)
            D_g = f_sub.sum(axis=(0, 2, 3, 4))  # (g, m)
            N_g = np.einsum("kgywMm,kywMm->gm", f_sub, W_sub, optimize=True)
            D_poly[gi] = D_g
            N_poly[gi] = N_g
            G_poly[gi] = N_g - (res_d + 1e-7) * D_g

        scales = D_poly.max(axis=2)
        viol_mask, exact_g_max = exact_poly_exceeds_zero(G_poly, scales)
        # Also compute exact excess on nodal grid + worst violations for diagnostics
        nodal_excess = (N_poly / np.maximum(D_poly, 1e-300)) - res_d
        nodal_max = float(nodal_excess.max())
        if nodal_max > max_excess_over_reserve:
            max_excess_over_reserve = nodal_max

        if np.any(viol_mask):
            bad_pairs = np.argwhere(viol_mask)
            n_viol_groups += int(bad_pairs.shape[0])
            for gi, g in bad_pairs[:5]:
                # Exact ratio excess at the worst z
                c_g = CHEB_FROM_VAL @ (G_poly[gi, g] / max(scales[gi, g], 1e-300))
                dc = np.polynomial.chebyshev.chebder(c_g)
                nz = np.flatnonzero(np.abs(dc) > float(np.max(np.abs(dc))) * 1e-14)
                pts = [-1.0, 1.0]
                if nz.size > 1:
                    rts = np.polynomial.chebyshev.chebroots(dc[: nz[-1] + 1])
                    rr = rts[np.abs(rts.imag) < 1e-9].real
                    pts.extend(np.clip(rr[(rr >= -1.0 - 1e-12) & (rr <= 1.0 + 1e-12)], -1.0, 1.0).tolist())
                pts_arr = np.array(pts, dtype=np.float64)
                c_N = CHEB_FROM_VAL @ N_poly[gi, g]
                c_D = CHEB_FROM_VAL @ D_poly[gi, g]
                ratios = np.polynomial.chebyshev.chebval(pts_arr, c_N) / np.polynomial.chebyshev.chebval(pts_arr, c_D)
                ex = float(np.max(ratios) - res_d)
                if ex > max_excess_over_reserve:
                    max_excess_over_reserve = ex
                    z_star = 0.5 * (1.0 + float(pts_arr[int(np.argmax(ratios))]))
                    worst_detail = {
                        "depth": d,
                        "group_first_row": int(groups[gi][0]),
                        "g": int(g),
                        "z": z_star,
                        "excess": ex,
                        "reserve": res_d,
                    }

    return {
        "passed": n_viol_groups == 0,
        "n_violations": n_viol_groups,
        "max_excess": float(max_excess_over_reserve),
        "worst_detail": worst_detail,
    }


# ---------------------------------------------------------------------------
# Exact binary service loss evaluation
# ---------------------------------------------------------------------------

def evaluate_service_losses(
    data: Dict[str, np.ndarray],
    ref: ProfileReference,
    pi: np.ndarray,
) -> Dict[str, object]:
    """Compute exact 4-column service losses per population and minimax profile scores."""
    regular = float(np.asarray(data["regular"], dtype=np.float64))
    budget = np.asarray(data["budget"], dtype=np.float64)  # (3, 4)

    # Compute reach probability P_reach[r] forward from root
    p_reach = np.zeros(TREE.n_rows, dtype=np.float64)
    p_reach[0] = 1.0
    for d in range(4):
        s_idx, e_idx = TREE.layer_offsets[d], TREE.layer_offsets[d + 1]
        parents = np.arange(s_idx, e_idx, dtype=np.int32)
        pr = p_reach[parents]
        nz = pr > 0.0
        if not np.any(nz):
            continue
        vp = parents[nz]
        for j in range(4):
            valid = ((TREE.used_mask[vp] >> j) & 1) == 0
            vp_j = vp[valid]
            if vp_j.size == 0:
                continue
            step_p = p_reach[vp_j] * pi[vp_j, j + 1]
            ch = TREE.children[vp_j, j, :]  # (M, 5)
            p_reach[ch] = step_p[:, None]

    w_rel = p_reach * pi[:, 0]  # (18321,)
    w_ref = p_reach * pi[:, 5]  # (18321,)
    w_end = w_rel + w_ref

    # Row-level quantities
    jy = ref.joint_y  # (18321, g=3, y=3)
    j_tot = jy.sum(axis=2)  # (18321, g=3)
    D = ref.pred_grade  # (18321,)
    abs_err = np.abs(D[:, None] - np.arange(3, dtype=np.int32)[None, :]).astype(np.float64)  # (18321, 3)
    miss_sig = (D < 2).astype(np.float64)  # (18321,)
    turn_cost = ref.T + 1.5 * np.maximum(0.0, ref.T - regular)  # (18321,)

    # Conservation sanity check (total termination probability per population should be 1.0)
    term_prob = (w_end[:, None] * j_tot).sum(axis=0)  # (3,)

    p_A = (w_rel[:, None] * j_tot).sum(axis=0)         # (3,)
    p_A_y2 = (w_rel[:, None] * jy[:, :, 2]).sum(axis=0)  # (3,)
    pos_events = bool(np.all(p_A > 0.0) and np.all(p_A_y2 > 0.0))

    losses = np.full((3, 4), np.inf, dtype=np.float64)
    if pos_events:
        # Col 0: E[|D - Y| | A]
        num0 = (w_rel[:, None, None] * abs_err[:, None, :] * jy).sum(axis=(0, 2))
        losses[:, 0] = num0 / p_A
        # Col 1: P(D < 2 | A, Y = 2)
        num1 = (w_rel[:, None] * miss_sig[:, None] * jy[:, :, 2]).sum(axis=0)
        losses[:, 1] = num1 / p_A_y2
        # Col 2: P(referral)
        losses[:, 2] = (w_ref[:, None] * j_tot).sum(axis=0)
        # Col 3: E[T + 1.5 max(0, T - regular)]
        losses[:, 3] = (w_end[:, None] * turn_cost[:, None] * j_tot).sum(axis=0)

    ratios = losses / budget  # (3, 4)
    scores = ratios.max(axis=0)  # (4,)
    return {
        "positive_conditioning": pos_events,
        "p_A": p_A.tolist(),
        "p_A_y2": p_A_y2.tolist(),
        "term_prob": term_prob.tolist(),
        "losses": losses.tolist(),
        "ratios": ratios.tolist(),
        "scores": scores.tolist(),
    }
