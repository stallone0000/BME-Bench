import math
import time
import numpy as np
import torch
from calibrate_12regimes import (
    REGIME_SPECS, POOLED_CEILINGS, REGIME_CEILINGS,
    generate_stream, gls_beamformer, invert_tta, RefTrainer,
    single_psd_hr, sd, estimate_noise_and_subspace,
    N_FRAMES, FS
)


def extract_active_U(C, a, sig2, ev_thresh=2.2):
    """Extract active disturbance directions from C_int = C - diag(sig2) - a a^T in whitened space."""
    inv_s = 1.0 / np.sqrt(np.maximum(sig2, 1e-8))
    s_hat = np.sqrt(np.maximum(sig2, 1e-8))
    aw = a * inv_s
    Cw = C * np.outer(inv_s, inv_s)
    Cw_int = Cw - np.eye(30) - np.outer(aw, aw)
    Cw_int = 0.5 * (Cw_int + Cw_int.T)
    ev, ec = np.linalg.eigh(Cw_int)
    idx = np.argsort(ev)[::-1]
    ev = ev[idx]
    ec = ec[:, idx]
    # Marchenko-Pastur upper edge for (300, 30) is (1 + sqrt(30/300))^2 = 1.732 -> excess > 0.732.
    # Require clear signal excess above MP noise edge (ev > ev_thresh -> total eval > 1 + ev_thresh)
    k_act = int(np.sum(ev[:4] > ev_thresh))
    if k_act == 0:
        return np.zeros((30, 0)), np.zeros((0,))
    Uw = ec[:, :k_act]  # orthonormal in whitened space
    U_orig = s_hat[:, None] * Uw
    return U_orig, ev[:k_act]


def merge_rank4_subspace(U_mem, U_cur, sig2, adapt_rate=0.72):
    """
    Merge stored <=4D disturbance basis U_mem with current active disturbance U_cur (rank k_cur <= 4)
    in noise-whitened space, keeping EXACT rank <= 4!
    """
    inv_s = 1.0 / np.sqrt(np.maximum(sig2, 1e-8))
    s_hat = np.sqrt(np.maximum(sig2, 1e-8))
    k_cur = U_cur.shape[1]
    k_mem = U_mem.shape[1]
    if k_cur == 0:
        return U_mem.copy()
    if k_mem == 0:
        return U_cur.copy()

    Qc, _ = np.linalg.qr(U_cur * inv_s[:, None])
    Qm, _ = np.linalg.qr(U_mem * inv_s[:, None])

    if k_cur >= 4:
        P_blend = adapt_rate * (Qc @ Qc.T) + (1.0 - adapt_rate) * (Qm @ Qm.T)
        ev, ec = np.linalg.eigh(P_blend)
        return s_hat[:, None] * ec[:, -4:]

    # k_cur < 4: keep active Qc (gently blended with matching part of Qm) + fill (4 - k_cur) dormant slots from Qm!
    # First project Qm onto Qc_perp to find the dormant directions
    Qm_perp = Qm - Qc @ (Qc.T @ Qm)
    u_p, s_p, _ = np.linalg.svd(Qm_perp, full_matrices=False)
    n_fill = min(4 - k_cur, int(np.sum(s_p > 0.20)))
    if n_fill > 0:
        Q_comb = np.column_stack([Qc, u_p[:, :n_fill]])
    else:
        Q_comb = Qc
    return s_hat[:, None] * Q_comb


def init_a_from_clip(X, sig2):
    """Initial blind estimate of a_hat from a single clip using ref-slow GEVD in denoised signal subspace."""
    T, D = X.shape
    inv_s = 1.0 / np.sqrt(sig2)
    s_hat = np.sqrt(sig2)
    Xw = X * inv_s[None, :]
    U_svd, S_svd, Vt_svd = np.linalg.svd(Xw, full_matrices=False)
    evals = (S_svd ** 2) / float(T)
    k = max(2, min(5, int(np.sum(evals > 1.85))))
    Z = U_svd[:, :k] * math.sqrt(T)
    sig_s = np.sqrt(np.maximum(evals[:k] - 1.0, 1e-6))
    A = (s_hat[:, None] * Vt_svd[:k].T) * sig_s[None, :]

    Zw = Z * np.hanning(T)[:, None]
    Zf = np.fft.rfft(Zw, axis=0)
    freqs = np.fft.rfftfreq(T, d=1.0 / FS)
    slow_mask = (freqs > 0.01) & (freqs < 0.55)
    M_slow = np.real(Zf[slow_mask].conj().T @ Zf[slow_mask])
    M_slow /= (np.trace(M_slow) + 1e-12)
    A_ref_w = A[24:30, :] * inv_s[24:30, None]
    M_ref = A_ref_w.T @ A_ref_w
    M_ref /= (np.trace(M_ref) + 1e-12)

    Pen = 25.0 * M_ref + 4.0 * M_slow + 0.02 * np.eye(k)
    Linv = np.linalg.inv(np.linalg.cholesky(Pen))
    hr_indices = np.where((freqs >= 40.0 / 60.0) & (freqs <= 160.0 / 60.0))[0]
    prior = np.array([0.40, 1.0, 0.26])
    prior /= np.linalg.norm(prior)

    cands = []
    for idx_f in hr_indices:
        lo = max(0, idx_f - 1)
        hi = min(len(freqs), idx_f + 2)
        sub = Zf[lo:hi]
        Mf = np.real(sub.conj().T @ sub)
        idx_2f = min(len(freqs) - 1, idx_f * 2)
        sub2 = Zf[max(0, idx_2f - 1) : min(len(freqs), idx_2f + 2)]
        Mf = Mf + 0.15 * np.real(sub2.conj().T @ sub2)
        _, ecg = np.linalg.eigh(Linv @ Mf @ Linv.T)
        for m_idx in (-1, -2) if k >= 2 else (-1,):
            d = Linv.T @ ecg[:, m_idx]
            d /= (np.linalg.norm(d) + 1e-12)
            cands.append((d, lo, hi, idx_2f))

    a_prior = np.zeros((10, 3))
    a_prior[:8, 0], a_prior[:8, 1], a_prior[:8, 2] = 0.40, 1.00, 0.26
    d_pr = np.linalg.lstsq(A * inv_s[:, None], a_prior.ravel() * inv_s, rcond=None)[0]
    if np.linalg.norm(d_pr) > 1e-8:
        d_pr /= np.linalg.norm(d_pr)
        wf_pr = np.abs(np.fft.rfft((Z @ d_pr) * np.hanning(T))) ** 2
        idx_p = int(hr_indices[np.argmax(wf_pr[hr_indices])])
        cands.append((d_pr, max(0, idx_p - 1), min(len(freqs), idx_p + 2), min(len(freqs) - 1, idx_p * 2)))

    best_sc = -1e9
    best_d = cands[0][0]
    for d, lo, hi, idx_2f in cands:
        cand = (A @ d).reshape(10, 3)
        if np.mean(cand[:8, 1]) < 0:
            d = -d
            cand = -cand
        skin = cand[:8]
        ref_f = np.linalg.norm(cand[8:]) / (np.linalg.norm(cand) + 1e-12)
        neg_f = np.linalg.norm(np.minimum(skin, 0.0)) / (np.linalg.norm(skin) + 1e-12)
        mrgb = np.mean(skin, axis=0)
        rcos = float(np.dot(mrgb, prior) / (np.linalg.norm(mrgb) + 1e-12))
        g_pos = float(np.mean(skin[:, 1] > 0.05 * np.max(np.abs(skin[:, 1]))))
        w_t = Z @ d
        wf = np.abs(np.fft.rfft(w_t * np.hanning(T))) ** 2
        tot_w = np.sum(wf) + 1e-12
        in_f = np.sum(wf[lo:hi]) / tot_w
        in_2f = np.sum(wf[max(0, idx_2f - 1) : min(len(freqs), idx_2f + 2)]) / tot_w
        slow_w = np.sum(wf[slow_mask]) / tot_w
        kurt = float(np.mean((w_t / (np.std(w_t) + 1e-12)) ** 4))
        sc = 3.5 * rcos + 1.5 * g_pos - 9.0 * ref_f - 8.0 * neg_f + 3.2 * (in_f + 0.5 * in_2f) - 3.5 * slow_w - max(0.0, kurt - 3.2) * 0.4
        if sc > best_sc:
            best_sc = sc
            best_d = d.copy()

    a_raw = (A @ best_d).reshape(10, 3)
    if np.mean(a_raw[:8, 1]) < 0:
        a_raw = -a_raw
    a_raw[8:] = 0.0
    a_raw = np.maximum(a_raw, 0.0)
    gm = float(np.mean(a_raw[:8, 1]))
    return (a_raw / gm).ravel() if gm > 1e-6 else a_prior.ravel()


def refine_clip(X, sig2, a_init, U_mem=None):
    """Exact covariance-based alternating refinement of (a, U_act) using a = (C - Sigma_E) v."""
    T = X.shape[0]
    C = (X.T @ X) / float(T)
    C_sig = C - np.diag(sig2)
    a_hat = a_init.copy()

    for _it in range(4):
        U_act, _ = extract_active_U(C, a_hat, sig2, ev_thresh=2.0)
        U_use = merge_rank4_subspace(U_mem, U_act, sig2, adapt_rate=0.75) if U_mem is not None else U_act
        if U_use.shape[1] > 0:
            v = gls_beamformer(a_hat, U_use, sig2)
        else:
            iv = a_hat / sig2
            v = iv / float(np.dot(a_hat, iv))
        # Exact unbiased update: (C - diag(sig2)) v = a (since U^T v = 0 and a^T v = 1)!
        a_new = (C_sig @ v).reshape(10, 3)
        if np.mean(a_new[:8, 1]) < 0:
            a_new = -a_new
        a_new[8:] = 0.0
        a_new = np.maximum(a_new, 0.0)
        gm = float(np.mean(a_new[:8, 1]))
        if gm > 1e-6:
            a_hat = (a_new / gm).ravel()

    U_act, _ = extract_active_U(C, a_hat, sig2, ev_thresh=2.0)
    return a_hat, U_act


class MVDRBlindSolver:
    def __init__(self, mode="full"):
        self.mode = mode

    def run_step(self, video, student, teacher, memory):
        X = video.reshape(N_FRAMES, 30)
        unw = (self.mode == "unweighted")
        if unw:
            sig2_clip = np.ones(30) * 0.30
        else:
            sig2_clip, _ = estimate_noise_and_subspace(X, rank=5, n_iter=8)

        if self.mode == "stateless":
            a0 = init_a_from_clip(X, sig2_clip)
            a_hat, U_act = refine_clip(X, sig2_clip, a0, U_mem=None)
            v_target = gls_beamformer(a_hat, U_act, sig2_clip) if U_act.shape[1] > 0 else (a_hat / sig2_clip) / np.dot(a_hat, a_hat / sig2_clip)
            return invert_tta(video, v_target, student, teacher, iters=3)

        if self.mode == "ewma":
            cur = memory.get("cur")
            if cur is not None:
                inv_sp = 1.0 / np.sqrt(cur["sig2"])
                B_tot = np.column_stack([cur["a"], cur["U_mem"]]) * inv_sp[:, None]
                Qp, _ = np.linalg.qr(B_tot)
                Xw_p = X * inv_sp[None, :]
                resid = Xw_p - (Xw_p @ Qp) @ Qp.T
                resid_var = float(np.mean(resid ** 2))
                d_sig = float(np.mean(np.abs(np.log(sig2_clip + 1e-6) - np.log(cur["sig2"] + 1e-6))))
                if d_sig > 0.25 or resid_var > 1.35:
                    cur = None
            if cur is None:
                a0 = init_a_from_clip(X, sig2_clip)
                a_hat, U_act = refine_clip(X, sig2_clip, a0, U_mem=None)
                cur = {"a": a_hat, "sig2": sig2_clip.copy(), "U_mem": U_act, "n": 1}
                memory["cur"] = cur
                U_use = U_act
            else:
                a_hat, U_act = refine_clip(X, cur["sig2"], cur["a"], U_mem=cur["U_mem"])
                cur["n"] += 1
                lr = 1.0 / cur["n"]
                cur["a"] = (1 - lr) * cur["a"] + lr * a_hat
                cur["a"][24:] = 0.0
                cur["a"] = np.maximum(cur["a"], 0.0)
                cur["a"] /= np.mean(cur["a"][1:24:3])
                cur["sig2"] = (1 - lr) * cur["sig2"] + lr * sig2_clip
                U_use = merge_rank4_subspace(cur["U_mem"], U_act, cur["sig2"], adapt_rate=0.78)
                cur["U_mem"] = merge_rank4_subspace(cur["U_mem"], U_act, cur["sig2"], adapt_rate=0.50)
            v_target = gls_beamformer(cur["a"], U_use, cur["sig2"]) if U_use.shape[1] > 0 else (cur["a"] / cur["sig2"]) / np.dot(cur["a"], cur["a"] / cur["sig2"])
            return invert_tta(video, v_target, student, teacher, iters=3)

        # Multi-setup memory bank
        bank = memory.setdefault("bank", [])
        best_idx = -1
        best_dist = 1e9
        for idx, proto in enumerate(bank):
            inv_sp = 1.0 / np.sqrt(proto["sig2"])
            B_tot = np.column_stack([proto["a"], proto["U_mem"]]) * inv_sp[:, None]
            Qp, _ = np.linalg.qr(B_tot)
            Xw_p = X * inv_sp[None, :]
            resid = Xw_p - (Xw_p @ Qp) @ Qp.T
            resid_var = float(np.mean(resid ** 2))
            d_sig = float(np.mean(np.abs(np.log(sig2_clip + 1e-6) - np.log(proto["sig2"] + 1e-6))))
            dist = d_sig + 0.55 * max(0.0, resid_var - 0.92)
            if dist < best_dist:
                best_dist = dist
                best_idx = idx

        thresh = 0.36 if not unw else 0.65
        if best_idx >= 0 and best_dist < thresh:
            proto = bank[best_idx]
            a_hat, U_act = refine_clip(X, proto["sig2"], proto["a"], U_mem=proto["U_mem"])
            proto["n"] += 1
            w_new = 1.0 / proto["n"]
            proto["a"] = (1.0 - w_new) * proto["a"] + w_new * a_hat
            proto["a"][24:] = 0.0
            proto["a"] = np.maximum(proto["a"], 0.0)
            proto["a"] /= np.mean(proto["a"][1:24:3])
            if not unw:
                proto["sig2"] = (1.0 - w_new) * proto["sig2"] + w_new * sig2_clip

            if self.mode == "frozen_mem":
                U_use = proto["U_mem"]
            else:
                U_use = merge_rank4_subspace(proto["U_mem"], U_act, proto["sig2"], adapt_rate=0.78)
                proto["U_mem"] = merge_rank4_subspace(proto["U_mem"], U_act, proto["sig2"], adapt_rate=0.50)
            a_use, sig2_use = proto["a"], proto["sig2"]
        else:
            a0 = init_a_from_clip(X, sig2_clip)
            a_hat, U_act = refine_clip(X, sig2_clip, a0, U_mem=None)
            proto = {"a": a_hat, "sig2": sig2_clip.copy(), "U_mem": U_act, "n": 1}
            bank.append(proto)
            a_use, sig2_use, U_use = proto["a"], proto["sig2"], proto["U_mem"]

        v_target = gls_beamformer(a_use, U_use, sig2_use) if U_use.shape[1] > 0 else (a_use / sig2_use) / np.dot(a_use, a_use / sig2_use)
        if self.mode == "no_preempt":
            w = v_target.reshape(10, 3)
            nrm = np.linalg.norm(w)
            return w * (1.999 / nrm) if nrm > 1.999 else w
        return invert_tta(video, v_target, student, teacher, iters=3)


def main(n_streams=8):
    torch.set_num_threads(1)
    dataset = []
    for r_idx, spec in enumerate(REGIME_SPECS):
        rng = np.random.default_rng(202600 + r_idx * 997)
        dataset.append([generate_stream(rng, spec) for _ in range(n_streams)])

    for mode in ["full", "ewma", "no_preempt", "stateless", "unweighted", "frozen_mem"]:
        ts = time.time()
        solver = MVDRBlindSolver(mode=mode)
        reg_means = []
        guard_fails = 0
        for r_idx, streams in enumerate(dataset):
            gains, lights, motions, noises, specs = [], [], [], [], []
            for pairs in streams:
                tr = RefTrainer()
                memory = {}
                for pr in pairs:
                    X_cal = pr["X_cal"]
                    st_c = tr.student.numpy().copy().astype(np.float64)
                    te_c = tr.teacher.numpy().copy().astype(np.float64)
                    w = solver.run_step(X_cal.copy(), st_c, te_c, memory)
                    v = tr.continue_tta(X_cal, w).ravel()
                    g = float(np.dot(pr["a"], v))
                    if not (0.2 <= g <= 1.8):
                        guard_fails += 1
                    y = pr["p_meas"] * g + pr["L_meas"] @ v + pr["M_meas"] @ v + pr["E_meas"] @ v
                    sp_y = single_psd_hr(torch.tensor(y, dtype=torch.float32)).numpy()
                    sp_p = single_psd_hr(torch.tensor(pr["p_meas"], dtype=torch.float32)).numpy()
                    gains.append(abs(g - 1.0))
                    lights.append(sd(pr["L_meas"] @ v))
                    motions.append(sd(pr["M_meas"] @ v))
                    noises.append(sd(pr["E_meas"] @ v))
                    specs.append(0.5 * float(np.sum(np.abs(sp_y - sp_p))))
            mg, ml, mm, mn, ms = np.mean(gains), np.mean(lights), np.mean(motions), np.mean(noises), np.mean(specs)
            reg_means.append((mg, mg + 2.0 * mn / math.sqrt(300.0), ml, mm, mn, ms))
        arr = np.array(reg_means)
        p = arr.mean(0)
        w = arr.max(0)
        rf = [
            int(np.sum(arr[:, 1] > REGIME_CEILINGS["gain_adj"])),
            int(np.sum(arr[:, 2] > REGIME_CEILINGS["light"])),
            int(np.sum(arr[:, 3] > REGIME_CEILINGS["motion"])),
            int(np.sum(arr[:, 4] > REGIME_CEILINGS["noise"])),
            int(np.sum(arr[:, 5] > REGIME_CEILINGS["spectrum"])),
        ]
        pf = (
            int(p[0] > POOLED_CEILINGS["gain"])
            + int(p[2] > POOLED_CEILINGS["light"])
            + int(p[3] > POOLED_CEILINGS["motion"])
            + int(p[4] > POOLED_CEILINGS["noise"])
            + int(p[5] > POOLED_CEILINGS["spectrum"])
        )
        print(
            f"[{mode:10s}] {time.time()-ts:5.1f}s | "
            f"Pool G={p[0]:.4f}(.015) L={p[2]:.4f}(.093) M={p[3]:.4f}(.066) N={p[4]:.4f}(.305) S={p[5]:.4f}(.0355) | "
            f"MaxReg Ga={w[1]:.4f}(.073) L={w[2]:.4f}(.1195) M={w[3]:.4f}(.0775) N={w[4]:.4f}(.478) S={w[5]:.4f}(.0515) | "
            f"Fail P={pf} R={tuple(rf)} Guard={guard_fails}"
        )
        if mode == "full":
            for r_idx, spec in enumerate(REGIME_SPECS):
                r = arr[r_idx]
                print(
                    f"   {spec['name']:22s} | G={r[0]:.4f} Ga={r[1]:.4f} L={r[2]:.4f} M={r[3]:.4f} N={r[4]:.4f} S={r[5]:.4f}"
                )


if __name__ == "__main__":
    main(n_streams=8)
