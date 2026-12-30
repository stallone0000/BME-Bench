"""Independent reference physics, frozen reader, exact audit and policy grader."""
import sys
import numpy as np
import torch
from numpy.polynomial import chebyshev as C

sys.path.insert(0, "/workspace")
from afa.reader import StudyReader, load_reader


class ReferenceReader(StudyReader):
    def attention_mask(self, mask_idx):
        if mask_idx is None:
            return None
        present = ~mask_idx.bool()
        bsz = present.shape[0]
        p = torch.cat([torch.ones(bsz, 1, dtype=torch.bool), present], dim=1)
        mask = torch.where(p[:, :, None], p[:, None, :], torch.ones(bsz, 5, 5, dtype=torch.bool))
        return mask[:, None, :, :]

    @torch.no_grad()
    def predict(self, bank):
        bank = np.asarray(bank, dtype=np.float32)
        codes = np.stack(
            np.meshgrid(np.arange(5), np.arange(5), np.arange(5), np.arange(5), indexing="ij"),
            axis=-1,
        ).reshape(-1, 4)
        studies = np.zeros((625, 4, 40), dtype=np.float32)
        mask_idx = codes == 4
        for j in range(4):
            present = ~mask_idx[:, j]
            studies[present, j, :] = bank[j, codes[present, j], :]
        logits, _ = self.forward(torch.from_numpy(studies), torch.from_numpy(mask_idx))
        return logits.numpy().reshape(5, 5, 5, 5, 3)


def expected_attention_mask(mask_idx):
    if mask_idx is None:
        return torch.ones(1, 8, 5, 5, dtype=torch.bool)
    present = ~mask_idx.bool()
    bsz = present.shape[0]
    p = torch.cat([torch.ones(bsz, 1, dtype=torch.bool), present], dim=1)
    mask = torch.where(p[:, :, None], p[:, None, :], torch.ones(bsz, 5, 5, dtype=torch.bool))
    return mask[:, None, :, :].expand(bsz, 8, 5, 5)


def build_tree():
    histories = [()]
    layer_ranges = [(0, 1)]
    parents = [-1]
    last_action = [0]
    last_code = [-1]
    depth_arr = [0]
    used_mask = [0]
    slot_codes = [[-1, -1, -1, -1]]

    for d in range(1, 5):
        start = len(histories)
        prev_start, prev_end = layer_ranges[d - 1]
        for pid in range(prev_start, prev_end):
            h = histories[pid]
            um = used_mask[pid]
            sc = slot_codes[pid]
            for a in range(1, 5):
                j = a - 1
                if um & (1 << j):
                    continue
                for k in range(5):
                    nh = h + ((a, k),)
                    histories.append(nh)
                    parents.append(pid)
                    last_action.append(a)
                    last_code.append(k)
                    depth_arr.append(d)
                    used_mask.append(um | (1 << j))
                    nsc = list(sc)
                    nsc[j] = k
                    slot_codes.append(nsc)
        layer_ranges.append((start, len(histories)))

    slot_codes_arr = np.array(slot_codes, dtype=np.int32)
    readout_codes = np.where(slot_codes_arr == -1, 4, slot_codes_arr)
    has_usable = np.any((slot_codes_arr >= 0) & (slot_codes_arr <= 3), axis=1)
    return {
        "layer_ranges": layer_ranges,
        "parents": np.array(parents, dtype=np.int32),
        "last_action": np.array(last_action, dtype=np.int32),
        "last_code": np.array(last_code, dtype=np.int32),
        "depth": np.array(depth_arr, dtype=np.int32),
        "used_mask": np.array(used_mask, dtype=np.int32),
        "readout_codes": readout_codes,
        "has_usable": has_usable,
    }


TREE = build_tree()

# 8-point Gauss-Legendre on [0, 1] is exact for polynomials up to degree 15 (path degree <= 9).
_GL_X, _GL_W = np.polynomial.legendre.leggauss(8)
Z_GL = 0.5 * (_GL_X + 1.0)
W_GL = 0.5 * _GL_W

# 10-point Chebyshev-Lobatto on [-1, 1] <-> z in [0, 1] recovers exact degree-9 Chebyshev expansion.
CHEB_N = 10
U_CHEB = -np.cos(np.pi * np.arange(CHEB_N) / (CHEB_N - 1))
Z_CHEB = 0.5 * (U_CHEB + 1.0)
T_CHEB_INV = np.linalg.inv(C.chebvander(U_CHEB, CHEB_N - 1))
U_GRID = np.linspace(-1.0, 1.0, 65)
T_GRID_MAT = C.chebvander(U_GRID, CHEB_N - 1)


def load_reference_reader():
    return load_reader(ReferenceReader)


def compute_reference(data, ref_logits):
    n_rows = 18321
    parents = TREE["parents"]
    last_action = TREE["last_action"]
    last_code = TREE["last_code"]
    used_mask = TREE["used_mask"]
    layer_ranges = TREE["layer_ranges"]

    seconds = data["seconds"]
    energy = data["energy"]
    tau = data["tau"]
    lag = data["lag"]
    limit = float(data["limit"])
    regular = float(data["regular"])
    prior = data["prior"]
    tilt = data["tilt"]
    strain = data["strain"]
    emit = data["emit"]
    slip_emit = data["slip_emit"]
    move = data["move"]
    slip_move = data["slip_move"]

    t_arr = np.zeros(n_rows, dtype=np.float64)
    F_arr = np.zeros(n_rows, dtype=np.float64)
    H_arr = np.zeros(n_rows, dtype=np.float64)
    L1_arr = np.zeros(n_rows, dtype=np.float64)
    L2_arr = np.zeros(n_rows, dtype=np.float64)
    p_arr = np.zeros(n_rows, dtype=np.int32)
    step_finish = np.full((n_rows, 4), np.inf, dtype=np.float64)
    step_action = np.zeros((n_rows, 4), dtype=np.int32)
    step_code = np.full((n_rows, 4), -1, dtype=np.int32)
    step_flag = np.full((n_rows, 4), -1, dtype=np.int32)

    for d in range(1, 5):
        s_i, e_i = layer_ranges[d]
        idx = np.arange(s_i, e_i)
        par = parents[idx]
        act = last_action[idx]
        j = act - 1
        b = 1 + (j // 2)
        k = last_code[idx]
        p_prev = p_arr[par]

        dt = seconds[d - 1, p_prev, j, k]
        en = energy[j, k]
        t_new = t_arr[par] + dt
        H_new = H_arr[par] * np.exp(-dt / tau[0]) + 0.6 * en
        L1_new = L1_arr[par] * np.exp(-dt / tau[1]) + 0.4 * en * (b == 1)
        L2_new = L2_arr[par] * np.exp(-dt / tau[1]) + 0.4 * en * (b == 2)
        F_prev = F_arr[par]
        F_job = np.where(k != 4, np.maximum(F_prev, t_new) + lag[j], F_prev)

        t_arr[idx] = t_new
        F_arr[idx] = F_job
        H_arr[idx] = H_new
        L1_arr[idx] = L1_new
        L2_arr[idx] = L2_new
        p_arr[idx] = b

        if d > 1:
            step_finish[idx, : d - 1] = step_finish[par, : d - 1]
            step_action[idx, : d - 1] = step_action[par, : d - 1]
            step_code[idx, : d - 1] = step_code[par, : d - 1]
            step_flag[idx, : d - 1] = step_flag[par, : d - 1]
        step_finish[idx, d - 1] = np.where(k != 4, F_job, -1.0)
        step_action[idx, d - 1] = act
        step_code[idx, d - 1] = k
        step_flag[idx, d - 1] = np.where(k <= 2, 0, k)

    legal_acq = np.zeros((n_rows, 4), dtype=bool)
    for d in range(0, 4):
        s_i, e_i = layer_ranges[d]
        idx = np.arange(s_i, e_i)
        p_cur = p_arr[idx]
        um = used_mask[idx]
        t_cur = t_arr[idx]
        H_cur = H_arr[idx]
        L1_cur = L1_arr[idx]
        L2_cur = L2_arr[idx]
        for j in range(4):
            b = 1 + (j // 2)
            unused = (um & (1 << j)) == 0
            dt_all = seconds[d, p_cur, j, :]
            en_all = energy[j, :][None, :]
            t_next = t_cur[:, None] + dt_all
            H_next = H_cur[:, None] * np.exp(-dt_all / tau[0]) + 0.6 * en_all
            L1_next = L1_cur[:, None] * np.exp(-dt_all / tau[1]) + (0.4 * en_all if b == 1 else 0.0)
            L2_next = L2_cur[:, None] * np.exp(-dt_all / tau[1]) + (0.4 * en_all if b == 2 else 0.0)
            ok_t = np.all(t_next <= limit + 1e-9, axis=1)
            ok_h = np.all(H_next + np.maximum(L1_next, L2_next) <= 1.0 + 1e-9, axis=1)
            legal_acq[idx, j] = unused & ok_t & ok_h

    vis_map = {(): [0]}
    for d in range(1, 5):
        s_i, e_i = layer_ranges[d]
        for h in range(s_i, e_i):
            t_cur = t_arr[h]
            sig = tuple(
                (
                    int(step_action[h, r]),
                    int(step_flag[h, r]),
                    int(step_code[h, r])
                    if (int(step_code[h, r]) == 4 or step_finish[h, r] <= t_cur + 1e-9)
                    else -1,
                )
                for r in range(d)
            )
            vis_map.setdefault(sig, []).append(h)
    vis_groups = [np.array(rows, dtype=np.int32) for rows in vis_map.values() if len(rows) > 1]

    Z_ALL = np.concatenate([Z_GL, Z_CHEB])
    nZ = len(Z_ALL)
    z = Z_ALL[None, None, :]
    B_pjz = (
        strain[:, :, 0:1] * (1.0 - z) ** 2
        + 2.0 * strain[:, :, 1:2] * z * (1.0 - z)
        + strain[:, :, 2:3] * z ** 2
    )
    K_norm = np.einsum("dpjywk,dpjkwv->dpjykwv", emit, move)
    K_slip = np.einsum("dpjywk,dpjkwv->dpjykwv", slip_emit, slip_move)
    K_diff = K_slip - K_norm

    P_z = np.empty((n_rows, 3, 3, 3, nZ), dtype=np.float64)
    P_z[0] = prior[:, :, :, None] * (
        1.0 + tilt[:, :, :, None] * (2.0 * Z_ALL - 1.0)[None, None, None, :]
    )
    for d in range(1, 5):
        s_i, e_i = layer_ranges[d]
        idx = np.arange(s_i, e_i)
        par = parents[idx]
        j = last_action[idx] - 1
        b = 1 + (j // 2)
        k = last_code[idx]
        p_prev = p_arr[par]
        H_prev = H_arr[par]
        Lb_prev = np.where(b == 1, L1_arr[par], L2_arr[par])
        load_factor = 0.45 * np.minimum(1.0, H_prev + Lb_prev)
        B_step = B_pjz[p_prev, j, :]
        q_step = 1.0 - (1.0 - B_step) * (1.0 - load_factor[:, None])
        kn = K_norm[d - 1, p_prev, j, :, k, :, :]
        kd = K_diff[d - 1, p_prev, j, :, k, :, :]
        P_par = P_z[par]
        t_norm = np.einsum("mgywz,mywv->mgyvz", P_par, kn)
        t_diff = np.einsum("mgywz,mywv->mgyvz", P_par, kd)
        P_z[idx] = t_norm + q_step[:, None, None, None, :] * t_diff

    joint_ref = np.tensordot(P_z[:, :, :, :, :8], W_GL, axes=([-1], [0]))

    rc = TREE["readout_codes"]
    row_logits = ref_logits[rc[:, 0], rc[:, 1], rc[:, 2], rc[:, 3]]
    D_arr = np.argmax(row_logits, axis=1)

    P_gy_cheb = P_z[:, :, :, :, 8:].sum(axis=3)
    cheb_gy = np.tensordot(P_gy_cheb, T_CHEB_INV.T, axes=([-1], [0]))
    vals_gy_grid = np.tensordot(cheb_gy, T_GRID_MAT.T, axes=([-1], [0]))
    denom_grid = vals_gy_grid.sum(axis=2)

    y_bad = np.where(D_arr == 2, 0, 2)
    bound = np.where(D_arr == 2, 0.20, 0.16)
    num_grid = vals_gy_grid[np.arange(n_rows), :, y_bad, :]
    max_ratio_grid = (num_grid / denom_grid).max(axis=2)

    safe_rel = TREE["has_usable"].copy()
    safe_rel[0] = False
    safe_rel[np.any(max_ratio_grid > bound[:, None] + 1e-10, axis=1)] = False

    near_rows = np.where(safe_rel & np.any(max_ratio_grid > bound[:, None] - 0.03, axis=1))[0]
    cheb_denom = cheb_gy.sum(axis=2)
    for h in near_rows:
        yb = y_bad[h]
        tau_b = bound[h] + 1e-10
        for g in range(3):
            c = cheb_gy[h, g, yb] - tau_b * cheb_denom[h, g]
            dc = C.chebder(c)
            pts = [-1.0, 1.0]
            if np.max(np.abs(dc)) > 1e-18:
                roots = C.chebroots(dc)
                rr = roots[np.abs(roots.imag) < 1e-9].real
                rr = rr[(rr > -1.0) & (rr < 1.0)]
                pts.extend(rr.tolist())
            pts = np.array(pts, dtype=np.float64)
            num_p = C.chebval(pts, cheb_gy[h, g, yb])
            den_p = C.chebval(pts, cheb_denom[h, g])
            if np.max(num_p / den_p) > tau_b:
                safe_rel[h] = False
                break

    T_arr = np.maximum(t_arr, F_arr)
    T_cost = T_arr + 1.5 * np.maximum(0.0, T_arr - regular)

    return {
        "joint_ref": joint_ref,
        "J_gy": joint_ref.sum(axis=3),
        "J_g": joint_ref.sum(axis=(2, 3)),
        "D": D_arr,
        "legal_acq": legal_acq,
        "safe_rel": safe_rel,
        "vis_groups": vis_groups,
        "T_cost": T_cost,
    }


def grade_profile_outputs(data, ref_logits, ref, cand_logits, cand_joint, cand_policy):
    checks = {}

    # 1. Logits check
    if (
        not isinstance(cand_logits, np.ndarray)
        or cand_logits.dtype.kind != "f"
        or cand_logits.shape != (5, 5, 5, 5, 3)
        or not np.isfinite(cand_logits).all()
    ):
        checks["logits"] = {"pass": False, "detail": "invalid shape/dtype/finite"}
    else:
        max_err = float(np.max(np.abs(cand_logits.astype(np.float64) - ref_logits.astype(np.float64))))
        checks["logits"] = {
            "pass": max_err <= 5e-5,
            "max_abs_err": max_err,
            "tol": 5e-5,
        }

    # 2. Joint audit check
    if (
        not isinstance(cand_joint, np.ndarray)
        or cand_joint.dtype.kind != "f"
        or cand_joint.shape != (18321, 3, 3, 3)
        or not np.isfinite(cand_joint).all()
    ):
        checks["joint"] = {"pass": False, "detail": "invalid shape/dtype/finite"}
    else:
        cj = cand_joint.astype(np.float64)
        rj = ref["joint_ref"]
        diff = np.abs(cj - rj)
        tol = 1e-13 + 1e-7 * np.abs(rj)
        n_bad = int(np.sum(diff > tol))
        checks["joint"] = {
            "pass": n_bad == 0,
            "n_violations": n_bad,
            "max_abs_err": float(diff.max()),
            "max_ratio_to_tol": float((diff / tol).max()),
        }

    # 3. Policy structural, forbidden-action, causality, positivity & loss checks
    if (
        not isinstance(cand_policy, np.ndarray)
        or cand_policy.dtype.kind != "f"
        or cand_policy.shape != (18321, 6)
        or not np.isfinite(cand_policy).all()
    ):
        checks["policy_valid"] = {"pass": False, "detail": "invalid shape/dtype/finite"}
        return checks, np.full((3, 4), np.inf), np.full(4, np.inf)

    cp = cand_policy.astype(np.float64)
    in_bounds = bool(np.all((cp >= 0.0) & (cp <= 1.0)))
    row_sums = cp.sum(axis=1)
    max_row_sum_err = float(np.max(np.abs(row_sums - 1.0)))
    row_sums_ok = bool(max_row_sum_err <= 1e-9 and np.all(row_sums > 0.0))

    # Forbidden actions must be EXACTLY 0.0 on every row including hypothetical rows
    forbid_root = int((cp[0, 0] != 0.0) + (cp[0, 5] != 0.0))
    forbid_acq = int(np.sum(cp[:, 1:5][~ref["legal_acq"]] != 0.0))
    forbid_rel = int(np.sum(cp[:, 0][~ref["safe_rel"]] != 0.0))
    exact_zero_ok = (forbid_root == 0) and (forbid_acq == 0) and (forbid_rel == 0)

    if not row_sums_ok:
        checks["policy_valid"] = {
            "pass": False,
            "in_bounds": in_bounds,
            "max_row_sum_err": max_row_sum_err,
            "forbid_root": forbid_root,
            "forbid_acq": forbid_acq,
            "forbid_rel": forbid_rel,
        }
        return checks, np.full((3, 4), np.inf), np.full(4, np.inf)

    pi = cp / row_sums[:, None]

    # Causal measurability across all identical visible-history equivalence classes
    max_causal_gap = 0.0
    for rows in ref["vis_groups"]:
        sub = pi[rows, 1:5]
        gap = float(np.max(sub.max(axis=0) - sub.min(axis=0)))
        if gap > max_causal_gap:
            max_causal_gap = gap
    causal_ok = bool(max_causal_gap <= 1e-12)

    checks["policy_valid"] = {
        "pass": bool(in_bounds and row_sums_ok and exact_zero_ok and causal_ok),
        "in_bounds": in_bounds,
        "max_row_sum_err": max_row_sum_err,
        "forbid_root": forbid_root,
        "forbid_acq": forbid_acq,
        "forbid_rel": forbid_rel,
        "max_causal_gap": max_causal_gap,
    }

    # Exact realization probabilities and service losses
    parents = TREE["parents"]
    last_action = TREE["last_action"]
    layer_ranges = TREE["layer_ranges"]
    R = np.zeros(18321, dtype=np.float64)
    R[0] = 1.0
    for d in range(1, 5):
        s_i, e_i = layer_ranges[d]
        idx = np.arange(s_i, e_i)
        R[idx] = R[parents[idx]] * pi[parents[idx], last_action[idx]]

    u_rel = R * pi[:, 0]
    u_ref = R * pi[:, 5]
    u_stop = u_rel + u_ref
    J_gy = ref["J_gy"]
    J_g = ref["J_g"]
    D = ref["D"]
    T_cost = ref["T_cost"]
    abs_err = np.abs(D[:, None] - np.arange(3)[None, :])
    miss_ind = (D < 2).astype(np.float64)

    losses = np.zeros((3, 4), dtype=np.float64)
    pA_list = []
    pAY2_list = []
    pos_ok = True
    for g in range(3):
        pA = float(np.dot(u_rel, J_g[:, g]))
        pAY2 = float(np.dot(u_rel, J_gy[:, g, 2]))
        pA_list.append(pA)
        pAY2_list.append(pAY2)
        if pA <= 0.0 or pAY2 <= 0.0:
            pos_ok = False
            losses[g, :] = np.inf
        else:
            losses[g, 0] = float(np.sum(u_rel[:, None] * J_gy[:, g, :] * abs_err)) / pA
            losses[g, 1] = float(np.dot(u_rel, J_gy[:, g, 2] * miss_ind)) / pAY2
            losses[g, 2] = float(np.dot(u_ref, J_g[:, g]))
            losses[g, 3] = float(np.dot(u_stop, J_g[:, g] * T_cost))

    checks["positivity"] = {
        "pass": pos_ok,
        "min_pA": float(min(pA_list)),
        "min_pAY2": float(min(pAY2_list)),
    }

    scores = (losses / data["budget"]).max(axis=0) if pos_ok else np.full(4, np.inf)
    return checks, losses, scores
