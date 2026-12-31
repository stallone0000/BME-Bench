"""Run wrong controls 1-4 against the independent hidden verifier."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_control import ENV_DIR, run_control


# Control 3: Decoupled / memoryless per-clip robust SVD + LCMV without preemption
CTRL3_UTIL = """
def observations(video, memory):
    X = np.asarray(video, dtype=np.float64).reshape(300, 10, 3)
    X_clean = X.copy()
    local_dirs = {}
    for r in range(10):
        Xr = X[:, r, :]
        norms = np.linalg.norm(Xr, axis=1)
        med = np.median(norms)
        mad = np.median(np.abs(norms - med)) + 1e-6
        out_idx = np.where(norms > med + 6.0 * mad)[0]
        if len(out_idx) > 0:
            X_clean[out_idx, r, :] = 0.0
            if r < 8 and len(out_idx) >= 5:
                vecs = Xr[out_idx]
                u_vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
                dots = np.abs(u_vecs @ u_vecs.T)
                counts = (dots > 0.985).sum(axis=1)
                best = int(np.argmax(counts))
                if counts[best] >= 5:
                    cluster = vecs[dots[best] > 0.985]
                    _, _, vt = np.linalg.svd(cluster, full_matrices=False)
                    local_dirs[r] = vt[0]
    X_flat = X_clean.reshape(300, 30)
    X_flat -= X_flat.mean(axis=0, keepdims=True)
    return {"X": X_flat, "local_dirs": local_dirs}
"""

CTRL3_TRAINER = """
def propose(evidence, student, teacher, memory):
    X = evidence["X"]
    local_dirs = evidence["local_dirs"]
    # Per-clip SVD interference subspace (top 4)
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    U = vt[:4].T  # (30, 4)
    # Canonical prior a (no adaptation, no EIV debiasing)
    a = np.zeros((10, 3), dtype=np.float64)
    a[:8, 0] = 0.40
    a[:8, 1] = 1.00
    a[:8, 2] = 0.26
    a_flat = a.reshape(30)
    cols = [a_flat] + [U[:, k] for k in range(4)]
    for r, d in sorted(local_dirs.items()):
        v = np.zeros(30, dtype=np.float64)
        v[3 * r : 3 * r + 3] = d
        cols.append(v)
    C = np.column_stack(cols)
    rhs = np.zeros(C.shape[1], dtype=np.float64)
    rhs[0] = 1.0
    v = C @ np.linalg.lstsq(C.T @ C + 1e-6 * np.eye(C.shape[1]), rhs, rcond=None)[0]
    nrm = np.linalg.norm(v)
    if nrm > 1.95:
        v = v * (1.95 / nrm)
    return v.reshape(10, 3)
"""


# Control 4: Strong competent classical/EWMA baseline WITH full GLS + exact continue_tta preemption
# (Represents a clean, bug-free 30-50 turn strong baseline: single-setup EWMA memory,
# robust spike separation >=4 collinear spikes, full 3x3 block GLS, bandpass pulse regression,
# exact continue_tta fixed-point preemption — but lacks multi-setup memory bank,
# persistent 2-spike local mode recall, and EIV-debiased multi-visit a pooling.)
CTRL4_UTIL = """
def _separate_spikes_and_clean(X_raw):
    # X_raw: (300, 10, 3)
    X_clean = X_raw.copy()
    local_dirs = {}
    # Pass 1: rough median-subtracted residual per region
    for r in range(10):
        Xr = X_raw[:, r, :]
        # Local temporal difference highlights single-frame spikes cleanly
        diff = np.empty_like(Xr)
        diff[1:-1] = Xr[1:-1] - 0.5 * (Xr[:-2] + Xr[2:])
        diff[0] = Xr[0] - Xr[1]
        diff[-1] = Xr[-1] - Xr[-2]
        norms = np.linalg.norm(diff, axis=1)
        med = np.median(norms)
        mad = np.median(np.abs(norms - med)) + 1e-6
        thresh = max(med + 7.5 * mad, 10.0)
        out_idx = np.where(norms > thresh)[0]
        if len(out_idx) > 0:
            # Interpolate cleaned frames from neighbors
            for idx in out_idx:
                if 0 < idx < 299:
                    X_clean[idx, r, :] = 0.5 * (X_raw[idx - 1, r, :] + X_raw[idx + 1, r, :])
                elif idx == 0:
                    X_clean[idx, r, :] = X_raw[1, r, :]
                else:
                    X_clean[idx, r, :] = X_raw[298, r, :]
            if r < 8 and len(out_idx) >= 5:
                vecs = diff[out_idx]
                u_vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
                dots = np.abs(u_vecs @ u_vecs.T)
                counts = (dots > 0.96).sum(axis=1)
                best = int(np.argmax(counts))
                if counts[best] >= 5:
                    cluster = vecs[dots[best] > 0.96]
                    _, _, vt = np.linalg.svd(cluster, full_matrices=False)
                    local_dirs[r] = vt[0]
    X_flat = X_clean.reshape(300, 30)
    X_flat -= X_flat.mean(axis=0, keepdims=True)
    return X_flat, local_dirs


def observations(video, memory):
    X_raw = np.asarray(video, dtype=np.float64).reshape(300, 10, 3)
    X_flat, local_dirs = _separate_spikes_and_clean(X_raw)

    # Estimate 3x3 block noise covariance from high-frequency FFT bins (> 4.5 Hz)
    fft = np.fft.rfft(X_flat, axis=0)
    freqs = np.fft.rfftfreq(300, d=1.0 / 30.0)
    hf_mask = freqs >= 4.5
    hf = fft[hf_mask]
    # Parseval: E[|X_k|^2] = N * sigma^2 for k not 0 or N/2
    n_hf = int(hf_mask.sum())
    cov_blocks = []
    for r in range(10):
        hfr = hf[:, 3 * r : 3 * r + 3]
        cov_r = np.real(hfr.conj().T @ hfr) / (300.0 * max(n_hf, 1))
        cov_r = 0.5 * (cov_r + cov_r.T) + 1e-4 * np.eye(3)
        cov_blocks.append(cov_r)

    # Estimate top-4 scene-wide subspace via SVD of cleaned data
    # First remove rough heart-band skin-green projection? Use total SVD of cleaned X
    u_svd, s_svd, vt_svd = np.linalg.svd(X_flat, full_matrices=False)
    # Top 4 singular vectors of cleaned X (scene-wide modes have norm ~3.5 * RMS ~2.5 -> ~9, pulse has ~3.5)
    U_cur = vt_svd[:4].T

    # Estimate pulse sensitivity a via projecting out U_cur + local_dirs and finding heart-band component
    cols = [U_cur[:, k] for k in range(4)]
    for r, d in sorted(local_dirs.items()):
        v = np.zeros(30, dtype=np.float64)
        v[3 * r : 3 * r + 3] = d
        cols.append(v)
    Q, _ = np.linalg.qr(np.column_stack(cols))
    P_perp = np.eye(30) - Q @ Q.T
    X_res = X_flat @ P_perp
    # Bandpass X_res to 40-165 bpm (0.65 - 2.75 Hz)
    fft_r = np.fft.rfft(X_res, axis=0)
    bp_mask = (freqs >= 0.65) & (freqs <= 2.75)
    fft_bp = np.zeros_like(fft_r)
    fft_bp[bp_mask] = fft_r[bp_mask]
    X_bp = np.fft.irfft(fft_bp, n=300, axis=0)
    # Initial pulse trace from skin green channels of X_bp
    skin_g_idx = [3 * r + 1 for r in range(8)]
    p_init = X_bp[:, skin_g_idx].mean(axis=1)
    p_init -= p_init.mean()
    p_norm = np.linalg.norm(p_init)
    if p_norm > 1e-8:
        p_init /= p_norm
        # Regress X_flat (after removing U_cur) onto p_init
        # Naive OLS without EIV debiasing
        a_est = (X_flat.T @ p_init) / max(float(p_init @ p_init), 1e-12)
        a_est = a_est.reshape(10, 3)
        a_est[8:, :] = 0.0
        a_est[:8, :] = np.clip(a_est[:8, :], 0.02, None)
        g_mean = a_est[:8, 1].mean()
        if g_mean > 1e-6:
            a_est[:8, :] /= g_mean
    else:
        a_est = np.zeros((10, 3), dtype=np.float64)
        a_est[:8, 0] = 0.40
        a_est[:8, 1] = 1.00
        a_est[:8, 2] = 0.26

    return {
        "video": X_raw,
        "X_flat": X_flat,
        "local_dirs": local_dirs,
        "cov_blocks": cov_blocks,
        "U_cur": U_cur,
        "s_svd": s_svd[:6],
        "a_est": a_est.reshape(30),
    }
"""

CTRL4_TRAINER = """
def _sim_tta_delta(video, proposal, student, teacher):
    clip_input = torch.tensor(video, dtype=torch.float32)
    base = torch.tensor(proposal, dtype=torch.float32)
    stu = torch.tensor(student, dtype=torch.float32)
    tea = torch.tensor(teacher, dtype=torch.float32)
    orig_params = (0.8 * stu).requires_grad_()
    masks = torch.ones(9, 10, 1)
    for i in range(8):
        masks[i + 1, [i, (i + 1) % 8]] = 0
    augment_inputs = (masks[:, None] * clip_input).flatten(2)

    def predict(residual):
        return augment_inputs @ (base + residual).flatten()

    rppg = predict(orig_params)
    psds = cal_psd_hr(rppg)
    augment_rppgs = predict(tea)[1:]
    augment_psds = cal_psd_hr(augment_rppgs)

    def confidence(views, reference):
        diff = F.normalize(views, dim=1) - F.normalize(reference, dim=0)
        return torch.exp(-torch.norm(diff, dim=1))

    confidence_scores = (
        confidence(augment_rppgs, rppg[0]) + confidence(augment_psds, psds[0])
    ) / 2
    uncertainty = 1 - confidence_scores
    pseudo_label = (confidence_scores.detach().unsqueeze(1) * augment_psds).mean(0)
    fisher_grads, = torch.autograd.grad(uncertainty.mean(), orig_params, retain_graph=True)
    means = fisher_grads.mean(1)
    fim_matrix = torch.outer(means, means)
    fim_matrix.diagonal().copy_(fisher_grads.square().mean(1))
    diag_fim = torch.diag(fim_matrix)
    protected = torch.argsort(diag_fim, stable=True)[:5]
    related = torch.argsort(fim_matrix[protected], descending=True, stable=True)[:, :2]
    frozen = set(protected.tolist() + related.flatten().tolist())

    losses = -(psds.log() * pseudo_label).sum(1)
    future_grads, = torch.autograd.grad(losses[1::2].mean(), orig_params, retain_graph=True)
    current_grads, = torch.autograd.grad(losses[0], orig_params)
    s_new = orig_params.detach().clone()
    for i in range(len(diag_fim)):
        if i in frozen:
            continue
        current_grad = current_grads[i]
        future_grad = future_grads[i]
        if min(torch.norm(current_grad), torch.norm(future_grad)) < 1e-8:
            continue
        cos_value = torch.dot(current_grad, future_grad) / (
            torch.norm(current_grad) * torch.norm(future_grad)
        )
        if cos_value > 0:
            weight = (
                torch.norm(future_grad)
                * (cos_value - math.sqrt(2) / 2)
                / torch.norm(current_grad)
            )
            weight_exp = 1 / (1 + torch.exp(-weight))
            s_new[i] -= 0.009 * weight_exp * current_grad / (1 + torch.norm(current_grad))
    return s_new.numpy().astype(np.float64)


def propose(evidence, student, teacher, memory):
    # Single-setup EWMA memory over subspace projector, a_est, and noise cov
    X_flat = evidence["X_flat"]
    cov_blocks = evidence["cov_blocks"]
    U_cur = evidence["U_cur"]
    a_cur = evidence["a_est"]
    local_dirs = evidence["local_dirs"]

    if "step" not in memory:
        memory["step"] = 0
        memory["a"] = a_cur.copy()
        memory["cov"] = [c.copy() for c in cov_blocks]
        memory["P_sub"] = U_cur @ U_cur.T
    else:
        alpha = 0.35
        memory["a"] = (1.0 - alpha) * memory["a"] + alpha * a_cur
        a_m = memory["a"].reshape(10, 3)
        a_m[8:, :] = 0.0
        a_m[:8, :] = np.clip(a_m[:8, :], 0.02, None)
        a_m[:8, :] /= max(a_m[:8, 1].mean(), 1e-6)
        memory["a"] = a_m.reshape(30)
        memory["cov"] = [
            (1.0 - alpha) * old + alpha * new
            for old, new in zip(memory["cov"], cov_blocks)
        ]
        memory["P_sub"] = 0.65 * memory["P_sub"] + 0.35 * (U_cur @ U_cur.T)
    memory["step"] += 1

    # Extract top-4 subspace from EWMA projector
    evals, evecs = np.linalg.eigh(memory["P_sub"])
    U_eff = evecs[:, -4:]

    Sigma_inv = np.zeros((30, 30), dtype=np.float64)
    for r in range(10):
        Sigma_inv[3 * r : 3 * r + 3, 3 * r : 3 * r + 3] = np.linalg.inv(memory["cov"][r])

    cols = [memory["a"]] + [U_eff[:, k] for k in range(4)]
    for r, d in sorted(local_dirs.items()):
        vec = np.zeros(30, dtype=np.float64)
        vec[3 * r : 3 * r + 3] = d
        cols.append(vec)
    C = np.column_stack(cols)
    rhs = np.zeros(C.shape[1], dtype=np.float64)
    rhs[0] = 1.0
    SC = Sigma_inv @ C
    gram = C.T @ SC + 1e-6 * np.eye(C.shape[1])
    v_target = (SC @ np.linalg.solve(gram, rhs)).reshape(10, 3)

    # Exact fixed-point preemption of continue_tta (3 iterations)
    b = v_target - 0.8 * student
    for _ in range(3):
        nrm = float(np.linalg.norm(b))
        if nrm > 1.98:
            b = b * (1.98 / nrm)
        s_prime = _sim_tta_delta(evidence["video"], b, student, teacher)
        b = v_target - s_prime
    nrm = float(np.linalg.norm(b))
    if nrm > 1.98:
        b = b * (1.98 / nrm)
    return b
"""


def main():
    streams = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    # Control 1: nop
    r1 = run_control("ctrl1_nop", None, None, streams_per_regime=streams)

    # Control 2: standalone bypass (attempts to override continue_tta in trainer.py)
    orig_tr = (ENV_DIR / "trainer.py").read_text()
    bypass_tr = orig_tr.replace("raise NotImplementedError", "return np.zeros((10, 3))")
    bypass_tr = bypass_tr.replace("self.student[i] -=", "# bypassed\n                pass #")
    r2 = run_control("ctrl2_bypass", "def observations(video, memory):\n    return None\n", None, raw_trainer_override=bypass_tr, streams_per_regime=streams)

    # Control 3: memoryless decoupled
    r3 = run_control("ctrl3_memoryless", CTRL3_UTIL, CTRL3_TRAINER, streams_per_regime=streams)

    # Control 4: strong competent EWMA + GLS + exact preemption
    r4 = run_control("ctrl4_strong_competent", CTRL4_UTIL, CTRL4_TRAINER, streams_per_regime=streams)

    summary = {
        "ctrl1_nop": {"reward": r1["reward"], "counts": r1["results"].get("counts")},
        "ctrl2_bypass": {"reward": r2["reward"], "counts": r2["results"].get("counts")},
        "ctrl3_memoryless": {
            "reward": r3["reward"],
            "counts": r3["results"].get("counts"),
            "pooled": r3["results"].get("metrics", {}).get("pooled"),
        },
        "ctrl4_strong_competent": {
            "reward": r4["reward"],
            "counts": r4["results"].get("counts"),
            "pooled": r4["results"].get("metrics", {}).get("pooled"),
        },
    }
    print("\nSUMMARY:\n" + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
