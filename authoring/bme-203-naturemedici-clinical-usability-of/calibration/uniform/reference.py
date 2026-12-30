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
POOLED_LIMITS = np.array([0.0685, 0.0705, 0.074, 0.076], dtype=np.float64)
SAFETY_LIMITS = np.array([0.080, 0.080, 0.0805, 0.081], dtype=np.float64)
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
        risk = months[:,None] >= death_times
        events = (months[:,None] == death_times) & death_bool[:,None]
        weight = torch.softmax(h[:,None].expand_as(risk).masked_fill(~risk,-torch.inf),0)
        mean = weight.T @ z
        residual = weight*events.sum(0)-events.double()
        band = torch.bucketize(death_times, months.new_tensor([6,12,24]))
        for j in range(4):
            r = residual[:,band==j]
            out[:,1,3*j:3*j+3] = z*r.sum(1,keepdim=True) - r @ mean[band==j]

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


def paths(mask, early):
    return (mask[:,1:].astype(int) + early[:,1:]) @ np.array([1,3,9])


def evaluate_allocation(b, mask, early, pairs):
    if not isinstance(b,torch.Tensor) or b.device.type!='cpu' or b.dtype!=torch.int64:
        return False,False,"expected CPU int64 tensor"
    if b.shape != (len(pairs),) or not torch.all((b==0)|(b==1)):
        return False,False,"expected one binary decision per pair"
    votes = b.numpy()
    a = pairs[np.arange(len(pairs)), votes]
    z = pairs[np.arange(len(pairs)), 1-votes]
    def matched(k):
        return np.array_equal(np.bincount(k[a],minlength=27),np.bincount(k[z],minlength=27))
    final_ok = matched(mask[:,1:] @ np.array([1,2,4]))
    both = matched(paths(mask,early))
    return both, final_ok, "ok" if both else "release pattern counts differ"


def update(full, preview, mask, early, pairs, b, carry):
    matrix = np.stack((full, full-preview),axis=1)
    left,right = pairs.T
    delta = matrix[left]-matrix[right]
    key = np.eye(27)[paths(mask,early)]
    incidence = key[left]-key[right]
    design = delta.reshape(len(left),96)
    fitted = incidence @ np.linalg.lstsq(incidence, design, rcond=1e-12)[0]
    energy = ((design-fitted)**2).sum(axis=0).reshape(2,4,12)
    for view in range(2):
        for j in range(3):
            vals = energy[view,1,j::3]
            vals[:] = np.maximum(vals,0.4*vals.mean())
    local = np.einsum('i,ijkl->jkl',1-2*b.numpy(),delta)/np.sqrt(np.maximum(energy,1e-16))
    after = carry + local
    cost = (0.85*after**2 + 0.15*local**2).mean(axis=2)
    return after, cost.max(axis=0), cost
