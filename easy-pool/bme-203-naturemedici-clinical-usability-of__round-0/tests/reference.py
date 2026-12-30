"""Independent reference implementation of audit quantities and balance metrics."""
from itertools import permutations
import numpy as np
import torch

DIMS = [11, 128, 768, 4]
BLOCK_NAMES = [
    "endpoint_calibration",
    "survival_score",
    "cross_modal_error",
    "optional_test_dependence",
]
POOLED_LIMITS = np.array([0.0145, 0.01595, 0.0152, 0.0144], dtype=np.float64)
SAFETY_LIMITS = np.array([0.0178, 0.0190, 0.0178, 0.0170], dtype=np.float64)
AUDIT_ATOL = 1e-8
AUDIT_RTOL = 1e-8


def reference_audit(model, x, mask, months, death, dcr):
    """Compute exact (N, 4, 12) float64 audit tensor on CPU under inference_mode."""
    N = mask.shape[0]
    with torch.inference_mode():
        mus, _ = model.encode_all(x)
        stacked = torch.stack(mus, dim=1)  # (N, 4, z_dim)

        def eval_subset(sub_mask):
            attn = model._masked_attention_scores(stacked, sub_mask, apply_softmax=True)
            pooled = (attn * stacked).sum(dim=1)
            logits = model.head(pooled)
            F = torch.empty_like(logits)
            F[:, :3] = torch.sigmoid(logits[:, :3])
            F[:, 3] = logits[:, 3]
            return pooled, F

        pooled_obs, F_obs = eval_subset(mask)
        z = pooled_obs[:, :3]
        h = F_obs[:, 3]

        out = torch.zeros((N, 4, 12), dtype=torch.float64)

        # Block 0: Endpoint calibration (DCR, 6-month survival, 24-month survival) x (1, z0, z1, z2)
        basis = torch.cat([torch.ones((N, 1), dtype=torch.float64), z], dim=1)
        out[:, 0, 0:4] = (F_obs[:, 0] - dcr).unsqueeze(1) * basis

        death_bool = death > 0.5
        for idx_l, landmark in enumerate((6.0, 24.0), start=1):
            survived = months >= landmark
            died_before = (months < landmark) & death_bool
            observed = survived | died_before
            y_obs = survived.to(torch.float64)
            res = torch.where(observed, F_obs[:, idx_l] - y_obs, torch.zeros_like(y_obs))
            out[:, 0, 4 * idx_l : 4 * idx_l + 4] = res.unsqueeze(1) * basis

        # Block 1: Survival score across (0,6], (6,12], (12,24], (24, inf)
        death_times = torch.unique(months[death_bool])
        for t in death_times:
            tv = float(t.item())
            if tv <= 6.0:
                band = 0
            elif tv <= 12.0:
                band = 1
            elif tv <= 24.0:
                band = 2
            else:
                band = 3
            at_risk = months >= t
            died_at_t = death_bool & (months == t)
            d_t = float(died_at_t.sum().item())
            h_risk = h[at_risk]
            h_max = h_risk.max()
            w_risk = torch.exp(h_risk - h_max)
            p_risk = w_risk / w_risk.sum()
            p = torch.zeros(N, dtype=torch.float64)
            p[at_risk] = p_risk
            m_t = (p.unsqueeze(1) * z).sum(dim=0)
            coeff = d_t * p - died_at_t.to(torch.float64)
            out[:, 1, 3 * band : 3 * band + 3] += coeff.unsqueeze(1) * (z - m_t.unsqueeze(0))

        # Block 2: Cross-modal reconstruction MSE for ordered (source, target), source != target
        recons = model.decode_all(mus)
        col = 0
        for src in range(4):
            for tgt in range(4):
                if src == tgt:
                    continue
                pred_tgt = recons[tgt][:, src, :]
                mse = ((pred_tgt - x[tgt]) ** 2).mean(dim=1)
                present = mask[:, src] & mask[:, tgt]
                out[:, 2, col] = torch.where(present, mse, torch.zeros_like(mse))
                col += 1

        # Block 3: Exact Shapley dependence on optional modalities {1, 2, 3}
        F_table = torch.empty((8, N, 4), dtype=torch.float64)
        for bits in range(8):
            sm = torch.zeros((N, 4), dtype=torch.bool)
            sm[:, 0] = True
            if bits & 1:
                sm[:, 1] = True
            if bits & 2:
                sm[:, 2] = True
            if bits & 4:
                sm[:, 3] = True
            _, F_sub = eval_subset(sm)
            F_table[bits] = F_sub

        rec_bits = (
            mask[:, 1].to(torch.int64)
            + 2 * mask[:, 2].to(torch.int64)
            + 4 * mask[:, 3].to(torch.int64)
        )
        rows = torch.arange(N, dtype=torch.int64)
        all_orders = list(permutations((1, 2, 3)))
        for m_idx, m in enumerate((1, 2, 3)):
            m_bit = 1 << (m - 1)
            acc = torch.zeros((N, 4), dtype=torch.float64)
            for order in all_orders:
                before = 0
                for q in order:
                    if q == m:
                        break
                    before |= 1 << (q - 1)
                after = before | m_bit
                eff_before = rec_bits & before
                eff_after = rec_bits & after
                acc += F_table[eff_after, rows] - F_table[eff_before, rows]
            out[:, 3, 4 * m_idx : 4 * m_idx + 4] = acc / 6.0

    return out


def check_audit_close(cand_t, ref_t):
    """Verify shape, dtype, device, finiteness, and elementwise tolerance."""
    if not isinstance(cand_t, torch.Tensor):
        return False, "audit did not return a torch.Tensor", float("inf")
    if cand_t.device.type != "cpu":
        return False, f"audit returned tensor on {cand_t.device}, expected cpu", float("inf")
    if cand_t.dtype != torch.float64:
        return False, f"audit dtype {cand_t.dtype}, expected torch.float64", float("inf")
    if tuple(cand_t.shape) != tuple(ref_t.shape):
        return False, f"audit shape {tuple(cand_t.shape)}, expected {tuple(ref_t.shape)}", float("inf")
    if not torch.isfinite(cand_t).all():
        return False, "audit contains non-finite values", float("inf")

    diff = (cand_t - ref_t).abs()
    tol = AUDIT_ATOL + AUDIT_RTOL * ref_t.abs()
    excess = diff - tol
    max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
    max_rel = float((diff / (1.0 + ref_t.abs())).max().item()) if diff.numel() > 0 else 0.0
    if bool((excess > 0.0).any().item()):
        worst_idx = int(torch.argmax(excess).item())
        c_val = float(cand_t.reshape(-1)[worst_idx].item())
        r_val = float(ref_t.reshape(-1)[worst_idx].item())
        return (
            False,
            f"audit tolerance exceeded: max_abs={max_abs:.3e}, max_rel={max_rel:.3e}, worst cand={c_val:.8e} vs ref={r_val:.8e}",
            max_abs,
        )
    return True, "ok", max_abs


def compute_scales(audit_np, mask_np, pairs_np):
    """Compute final scale matrix E_final (4, 12) strictly per CONTRACT.md."""
    P = pairs_np.shape[0]
    left = pairs_np[:, 0]
    right = pairs_np[:, 1]
    A = audit_np.reshape(audit_np.shape[0], 48)
    D = A[left] - A[right]  # (P, 48)

    code = (
        mask_np[:, 1].astype(np.int64)
        + 2 * mask_np[:, 2].astype(np.int64)
        + 4 * mask_np[:, 3].astype(np.int64)
    )
    B = np.zeros((P, 8), dtype=np.float64)
    B[np.arange(P), code[left]] += 1.0
    B[np.arange(P), code[right]] -= 1.0

    U, s, _ = np.linalg.svd(B, full_matrices=False)
    if len(s) > 0 and s[0] > 0.0:
        rank = int(np.sum(s > 1e-12 * s[0]))
    else:
        rank = 0
    if rank > 0:
        Ur = U[:, :rank]
        R = D - Ur @ (Ur.T @ D)
    else:
        R = D.copy()

    E_orig = np.sum(R * R, axis=0).reshape(4, 12)
    E_final = E_orig.copy()
    # Survival-only floor: 0.4 * arithmetic mean across 4 bands for same z coordinate
    for r in range(3):
        vals = E_orig[1, [r, 3 + r, 6 + r, 9 + r]]
        floor_r = 0.4 * float(np.mean(vals))
        for band in range(4):
            E_final[1, 3 * band + r] = max(E_final[1, 3 * band + r], floor_r)

    E_final = np.maximum(E_final, 1e-16)
    return E_final


def evaluate_allocation(b_t, audit_ref_np, mask_np, pairs_np, E_final=None):
    """Validate candidate allocation tensor and compute 4 block imbalance scores."""
    P = pairs_np.shape[0]
    if not isinstance(b_t, torch.Tensor):
        return False, False, "allocate did not return a torch.Tensor", None
    if b_t.device.type != "cpu":
        return False, False, f"allocate returned tensor on {b_t.device}, expected cpu", None
    if b_t.dtype != torch.int64:
        return False, False, f"allocate dtype {b_t.dtype}, expected torch.int64", None
    if tuple(b_t.shape) != (P,):
        return False, False, f"allocate shape {tuple(b_t.shape)}, expected ({P},)", None

    b_np = b_t.numpy()
    if not bool(np.all((b_np == 0) | (b_np == 1))):
        return False, False, "allocate entries must be strictly 0 or 1", None

    left = pairs_np[:, 0]
    right = pairs_np[:, 1]
    arm_a = np.where(b_np == 0, left, right)
    arm_b = np.where(b_np == 0, right, left)

    code = (
        mask_np[:, 1].astype(np.int64)
        + 2 * mask_np[:, 2].astype(np.int64)
        + 4 * mask_np[:, 3].astype(np.int64)
    )
    cnt_a = np.bincount(code[arm_a], minlength=8)
    cnt_b = np.bincount(code[arm_b], minlength=8)
    if not bool(np.array_equal(cnt_a, cnt_b)):
        diff_counts = (cnt_a - cnt_b).tolist()
        return True, False, f"exact mask balance violated: armA-armB={diff_counts}", None

    if E_final is None:
        E_final = compute_scales(audit_ref_np, mask_np, pairs_np)

    diff = audit_ref_np[arm_a].sum(axis=0) - audit_ref_np[arm_b].sum(axis=0)  # (4, 12)
    imb = (diff * diff) / E_final
    block_scores = imb.mean(axis=1)
    return True, True, "ok", block_scores


def compute_safety_scores(pop_means):
    """Given (12, 4) population block means, compute (12, 4) coupled safety scores."""
    row_sums = pop_means.sum(axis=1, keepdims=True)
    # (3 * S_j + sum_{k!=j} S_k) / 6 == (2 * S_j + sum_k S_k) / 6
    return (2.0 * pop_means + row_sums) / 6.0
