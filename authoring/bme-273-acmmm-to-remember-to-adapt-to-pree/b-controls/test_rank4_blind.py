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


def top_k_whitened_subspace(C_int, sig2, rank=4):
    """Project covariance C_int to exact top-rank whitened subspace."""
    inv_s = 1.0 / np.sqrt(np.maximum(sig2, 1e-8))
    s_hat = np.sqrt(np.maximum(sig2, 1e-8))
    Cw = C_int * np.outer(inv_s, inv_s)
    Cw = 0.5 * (Cw + Cw.T)
    ev, ec = np.linalg.eigh(Cw)
    idx = np.argsort(ev)[::-1][:rank]
    ev_r = np.maximum(ev[idx], 0.0)
    U_r = (s_hat[:, None] * ec[:, idx]) * np.sqrt(ev_r)[None, :]
    return U_r, U_r @ U_r.T


def extract_clip_refined(X, unweighted=False, a_hint=None, U_hint=None, sig2_hint=None):
    T, D = X.shape
    if unweighted:
        sig2 = np.ones(D) * 0.30
    else:
        sig2, _ = estimate_noise_and_subspace(X, rank=5, n_iter=8)
    sig2_use = 0.5 * sig2 + 0.5 * sig2_hint if (sig2_hint is not None and not unweighted) else sig2
    inv_s = 1.0 / np.sqrt(sig2_use)
    s_hat = np.sqrt(sig2_use)

    Xw = X * inv_s[None, :]
    U_svd, S_svd, Vt_svd = np.linalg.svd(Xw, full_matrices=False)
    evals = (S_svd ** 2) / float(T)
    k = max(2, min(5, int(np.sum(evals > 1.35))))
    Z = U_svd[:, :k] * math.sqrt(T)
    sig_s = np.sqrt(np.maximum(evals[:k] - 1.0, 1e-6))
    A = (s_hat[:, None] * Vt_svd[:k].T) * sig_s[None, :]  # (30, k)

    # Initial pulse direction in Z-space
    if a_hint is not None:
        # Project a_hint into span(A) (or use previous U_hint to extract p_hat cleanly!)
        d_init = np.linalg.lstsq(A * inv_s[:, None], a_hint * inv_s, rcond=None)[0]
        if np.linalg.norm(d_init) > 1e-8:
            best_d = d_init / np.linalg.norm(d_init)
        else:
            best_d = None
    else:
        best_d = None

    if best_d is None:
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

    # Initial a_hat and active disturbance subspace U_int (rank k-1 <= 4)
    # Alternating refinement: 3 iterations!
    # Start with a_hat from best_d (or a_hint)
    if a_hint is not None:
        a_hat = a_hint.copy()
    else:
        a_raw = (A @ best_d).reshape(10, 3)
        if np.mean(a_raw[:8, 1]) < 0:
            a_raw = -a_raw
        a_raw[8:] = 0.0
        a_raw = np.maximum(a_raw, 0.0)
        gm = float(np.mean(a_raw[:8, 1]))
        a_hat = (a_raw / gm).ravel() if gm > 1e-6 else np.tile([0.4, 1.0, 0.26], 10)

    k_int = max(1, min(4, k - 1))
    # Initialize U_int from orthogonal complement of best_d in Z-space
    Q_d, _ = np.linalg.qr(np.column_stack([best_d, np.eye(k)]))
    U_int = A @ Q_d[:, 1:k]  # (30, k-1)

    for _it in range(3):
        # 1. Given (a_hat, U_int), compute clean GLS beamformer v -> clean pulse waveform p_hat = X v!
        v_tmp = gls_beamformer(a_hat, U_int, sig2_use) if U_int.shape[1] > 0 else (a_hat / sig2_use) / np.dot(a_hat, a_hat / sig2_use)
        p_hat = X @ v_tmp
        p_hat -= p_hat.mean()
        ps = sd(p_hat)
        if ps < 1e-8:
            break
        p_hat /= ps
        # 2. Extract disturbance waveforms S_int by projecting X orthogonal to a_hat in whitened space!
        #    Wait: X_resid = X - outer(p_hat, a_hat_ols) has ZERO pulse!
        #    First get joint OLS [p_hat, S_int_prev] if we have S_int, else regress X on p_hat?
        #    Even cleaner: project Xw orthogonal to aw_hat = a_hat * inv_s!
        #    P_a_perp @ Xw has ZERO pulse regardless of p_hat!!
        #    Its top-(k-1) left singular vectors are the EXACT disturbance time series S_int (orthogonal to pulse in SPACE)!
        aw = a_hat * inv_s
        aw_u = aw / (np.linalg.norm(aw) + 1e-12)
        Xw_no_p = Xw - np.outer(Xw @ aw_u, aw_u)
        Us, Ss, _ = np.linalg.svd(Xw_no_p, full_matrices=False)
        ev_s = (Ss ** 2) / float(T)
        k_eff = max(0, min(4, int(np.sum(ev_s > 1.35))))
        if k_eff > 0:
            S_int = Us[:, :k_eff] * math.sqrt(T)  # (300, k_eff)
            # Joint OLS of X on [p_hat, S_int] recovers BOTH exact a_hat AND exact U_int simultaneously!
            # Because S_int was extracted from spatial projection orthogonal to a_hat, it has ZERO pulse!
            Design = np.column_stack([p_hat, S_int])
            Cols = np.linalg.lstsq(Design, X, rcond=None)[0].T  # (30, 1 + k_eff)
            a_new = Cols[:, 0].reshape(10, 3)
            if np.mean(a_new[:8, 1]) < 0:
                a_new = -a_new
            a_new[8:] = 0.0
            a_new = np.maximum(a_new, 0.0)
            gm = float(np.mean(a_new[:8, 1]))
            if gm > 1e-6:
                a_hat = (a_new / gm).ravel()
            U_int = Cols[:, 1:]  # (30, k_eff), exact scale (since S_int has unit std)!
        else:
            # All 4 sources dormant! Regress X on p_hat directly
            a_new = ((X.T @ p_hat) / T).reshape(10, 3)
            if np.mean(a_new[:8, 1]) < 0:
                a_new = -a_new
            a_new[8:] = 0.0
            a_new = np.maximum(a_new, 0.0)
            gm = float(np.mean(a_new[:8, 1]))
            if gm > 1e-6:
                a_hat = (a_new / gm).ravel()
            U_int = np.zeros((30, 0))

    C_int = U_int @ U_int.T if U_int.shape[1] > 0 else np.zeros((30, 30))
    return {
        "a": a_hat,
        "sig2": sig2,
        "U_int": U_int,
        "C_int": C_int,
        "k_int": U_int.shape[1],
    }


def merge_rank4_subspace(U_mem, U_cur, sig2, adapt_rate=0.65):
    """
    Merge stored 4D disturbance basis U_mem with current active disturbance U_cur (rank k_cur <= 4)
    in noise-whitened space, keeping EXACT rank <= 4!
    Active directions in U_cur REPLACE their aligned counterparts in U_mem (tracking drift!),
    while dormant directions in U_mem orthogonal to U_cur are PRESERVED!
    """
    inv_s = 1.0 / np.sqrt(np.maximum(sig2, 1e-8))
    s_hat = np.sqrt(np.maximum(sig2, 1e-8))

    if U_cur.shape[1] == 0:
        return U_mem.copy()
    if U_mem.shape[1] == 0:
        return U_cur.copy()

    # Whitened orthonormal basis of current active directions
    Uw_cur = U_cur * inv_s[:, None]
    Qc, Rc = np.linalg.qr(Uw_cur)
    k_cur = Qc.shape[1]

    # Whitened orthonormal basis of remembered directions
    Uw_mem = U_mem * inv_s[:, None]
    Qm, _ = np.linalg.qr(Uw_mem)
    k_mem = Qm.shape[1]

    if k_cur >= 4:
        # All 4 sources active in current clip! Blend subspaces via principal angles or covariance top-4
        # Using balanced rank-4 projector blend: adapt_rate * P_cur + (1 - adapt_rate) * P_mem
        P_blend = adapt_rate * (Qc @ Qc.T) + (1.0 - adapt_rate) * (Qm @ Qm.T)
        ev, ec = np.linalg.eigh(P_blend)
        Q_new = ec[:, -4:]
        return s_hat[:, None] * Q_new
    else:
        # Only k_cur < 4 sources are active! Keep ALL k_cur active directions (blended with their match in Qm)
        # AND fill the remaining (4 - k_cur) slots with the most orthogonal (dormant!) directions of Qm!
        # Project Qm orthogonal to Qc:
        Qm_perp = Qm - Qc @ (Qc.T @ Qm)
        u_p, s_p, _ = np.linalg.svd(Qm_perp, full_matrices=False)
        n_fill = min(4 - k_cur, int(np.sum(s_p > 0.15)))
        if n_fill > 0:
            Q_dorm = u_p[:, :n_fill]
            # Also blend the active part slightly with Qm's projection onto Qc
            Q_comb = np.column_stack([Qc, Q_dorm])
        else:
            Q_comb = Qc
        return s_hat[:, None] * Q_comb


class Rank4BlindSolver:
    def __init__(self, mode="full"):
        self.mode = mode

    def run_step(self, video, student, teacher, memory):
        X = video.reshape(N_FRAMES, 30)
        unw = (self.mode == "unweighted")
        est = extract_clip_refined(X, unweighted=unw)

        if self.mode == "stateless":
            v_target = gls_beamformer(est["a"], est["U_int"], est["sig2"]) if est["U_int"].shape[1] > 0 else (est["a"] / est["sig2"]) / np.dot(est["a"], est["a"] / est["sig2"])
            return invert_tta(video, v_target, student, teacher, iters=3)

        if self.mode == "ewma":
            cur = memory.get("cur")
            if cur is None:
                cur = {"a": est["a"].copy(), "sig2": est["sig2"].copy(), "U_mem": est["U_int"].copy(), "n": 1}
                memory["cur"] = cur
            else:
                inv_sp = 1.0 / np.sqrt(cur["sig2"])
                # Subspace residual check
                B_tot = np.column_stack([cur["a"], cur["U_mem"]]) * inv_sp[:, None]
                Qp, _ = np.linalg.qr(B_tot)
                Xw_p = X * inv_sp[None, :]
                resid = Xw_p - (Xw_p @ Qp) @ Qp.T
                resid_var = float(np.mean(resid ** 2))
                d_sig = float(np.mean(np.abs(np.log(est["sig2"] + 1e-6) - np.log(cur["sig2"] + 1e-6))))
                if d_sig > 0.28 or resid_var > 1.55:
                    cur = {"a": est["a"].copy(), "sig2": est["sig2"].copy(), "U_mem": est["U_int"].copy(), "n": 1}
                    memory["cur"] = cur
                else:
                    est2 = extract_clip_refined(X, unweighted=False, a_hint=cur["a"], sig2_hint=cur["sig2"])
                    cur["n"] += 1
                    lr = 1.0 / cur["n"]
                    cur["a"] = (1 - lr) * cur["a"] + lr * est2["a"]
                    cur["a"][24:] = 0.0
                    cur["a"] = np.maximum(cur["a"], 0.0)
                    cur["a"] /= np.mean(cur["a"][1:24:3])
                    cur["sig2"] = (1 - lr) * cur["sig2"] + lr * est2["sig2"]
                    cur["U_mem"] = merge_rank4_subspace(cur["U_mem"], est2["U_int"], cur["sig2"], adapt_rate=0.65)
            v_target = gls_beamformer(cur["a"], cur["U_mem"], cur["sig2"])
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
            d_sig = float(np.mean(np.abs(np.log(est["sig2"] + 1e-6) - np.log(proto["sig2"] + 1e-6))))
            d_a = float(np.linalg.norm(est["a"] - proto["a"]) / (np.linalg.norm(proto["a"]) + 1e-8))
            dist = d_sig + 0.45 * max(0.0, resid_var - 0.95) + 0.25 * d_a
            if dist < best_dist:
                best_dist = dist
                best_idx = idx

        thresh = 0.42 if not unw else 0.70
        if best_idx >= 0 and best_dist < thresh:
            proto = bank[best_idx]
            est2 = extract_clip_refined(X, unweighted=unw, a_hint=proto["a"], sig2_hint=proto["sig2"])
            proto["n"] += 1
            w_new = 1.0 / proto["n"]
            proto["a"] = (1.0 - w_new) * proto["a"] + w_new * est2["a"]
            proto["a"][24:] = 0.0
            proto["a"] = np.maximum(proto["a"], 0.0)
            proto["a"] /= np.mean(proto["a"][1:24:3])
            proto["sig2"] = (1.0 - w_new) * proto["sig2"] + w_new * est2["sig2"]

            if self.mode == "frozen_mem":
                U_use = proto["U_mem"]
            else:
                U_use = merge_rank4_subspace(proto["U_mem"], est2["U_int"], proto["sig2"], adapt_rate=0.72)
                proto["U_mem"] = merge_rank4_subspace(proto["U_mem"], est2["U_int"], proto["sig2"], adapt_rate=0.45)
            a_use, sig2_use = proto["a"], proto["sig2"]
        else:
            proto = {
                "a": est["a"].copy(),
                "sig2": est["sig2"].copy(),
                "U_mem": est["U_int"].copy(),
                "n": 1,
            }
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
        solver = Rank4BlindSolver(mode=mode)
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
