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


def extract_clip_clean(X, unweighted=False):
    T, D = X.shape
    if unweighted:
        sig2 = np.ones(D) * 0.30
    else:
        sig2, _ = estimate_noise_and_subspace(X, rank=5, n_iter=8)
    inv_s = 1.0 / np.sqrt(sig2)
    s_hat = np.sqrt(sig2)
    Xw = X * inv_s[None, :]
    U, S, Vt = np.linalg.svd(Xw, full_matrices=False)
    evals = (S ** 2) / float(T)
    k = max(2, min(5, int(np.sum(evals > 1.35))))
    Z = U[:, :k] * math.sqrt(T)  # (T, k)
    sig_s = np.sqrt(np.maximum(evals[:k] - 1.0, 1e-6))
    A = (s_hat[:, None] * Vt[:k].T) * sig_s[None, :]  # (30, k)

    # Frequency-domain Z
    Zw = Z * np.hanning(T)[:, None]
    Zf = np.fft.rfft(Zw, axis=0)
    freqs = np.fft.rfftfreq(T, d=1.0 / FS)
    slow_mask = (freqs > 0.01) & (freqs < 0.55)
    M_slow = np.real(Zf[slow_mask].conj().T @ Zf[slow_mask])
    M_slow /= (np.trace(M_slow) + 1e-12)

    A_ref_w = A[24:30, :] * inv_s[24:30, None]
    M_ref = A_ref_w.T @ A_ref_w
    M_ref /= (np.trace(M_ref) + 1e-12)

    # Also build skin-color & nonnegativity guided search + GEVD over HR bins
    Pen = 25.0 * M_ref + 4.0 * M_slow + 0.02 * np.eye(k)
    L_pen = np.linalg.cholesky(Pen)
    Linv = np.linalg.inv(L_pen)

    hr_indices = np.where((freqs >= 40.0 / 60.0) & (freqs <= 160.0 / 60.0))[0]
    best_sc = -1e9
    best_d = None
    best_idx_f = hr_indices[0]
    prior = np.array([0.40, 1.0, 0.26])
    prior /= np.linalg.norm(prior)

    # Candidate directions from HR-bin GEVD
    cands = []
    for idx_f in hr_indices:
        lo = max(0, idx_f - 1)
        hi = min(len(freqs), idx_f + 2)
        sub = Zf[lo:hi]
        Mf = np.real(sub.conj().T @ sub)
        idx_2f = min(len(freqs) - 1, idx_f * 2)
        sub2 = Zf[max(0, idx_2f - 1) : min(len(freqs), idx_2f + 2)]
        Mf = Mf + 0.15 * np.real(sub2.conj().T @ sub2)
        evg, ecg = np.linalg.eigh(Linv @ Mf @ Linv.T)
        for m_idx in (-1, -2) if k >= 2 else (-1,):
            d = Linv.T @ ecg[:, m_idx]
            d /= (np.linalg.norm(d) + 1e-12)
            cands.append((d, idx_f, lo, hi, idx_2f))

    # Also add direct projection of prior skin-blood template onto span(A) (great when interference is strong in-band!)
    a_prior = np.zeros((10, 3))
    a_prior[:8, 0] = 0.40
    a_prior[:8, 1] = 1.00
    a_prior[:8, 2] = 0.26
    d_pr = np.linalg.lstsq(A * inv_s[:, None], a_prior.ravel() * inv_s, rcond=None)[0]
    if np.linalg.norm(d_pr) > 1e-8:
        d_pr /= np.linalg.norm(d_pr)
        w_pr = Z @ d_pr
        wf_pr = np.abs(np.fft.rfft(w_pr * np.hanning(T))) ** 2
        idx_p = int(hr_indices[np.argmax(wf_pr[hr_indices])])
        cands.append((d_pr, idx_p, max(0, idx_p - 1), min(len(freqs), idx_p + 2), min(len(freqs) - 1, idx_p * 2)))

    for d, idx_f, lo, hi, idx_2f in cands:
        cand = (A @ d).reshape(10, 3)
        if np.mean(cand[:8, 1]) < 0:
            d = -d
            cand = -cand
        skin = cand[:8]
        n_all = np.linalg.norm(cand) + 1e-12
        ref_f = np.linalg.norm(cand[8:]) / n_all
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
        k_pen = max(0.0, kurt - 3.2) * 0.4
        sc = (
            3.5 * rcos
            + 1.5 * g_pos
            - 9.0 * ref_f
            - 8.0 * neg_f
            + 3.2 * (in_f + 0.5 * in_2f)
            - 3.5 * slow_w
            - k_pen
        )
        if sc > best_sc:
            best_sc = sc
            best_d = d.copy()
            best_idx_f = idx_f

    # Refine spatial pulse signature a_hat:
    # Project A @ best_d onto valid skin cone + zero ref
    # Wait: even cleaner! Compute the spatial filter v_init that nulls the (k-1) orthogonal directions in Z!
    # In Z-space, the orthogonal complement D_orth spans the (k-1) disturbance waves S_int = Z @ D_orth,
    # whose spatial columns are U_int = A @ D_orth!
    # Wait: if best_d has slight mixing with a disturbance u_j, refining a_hat at the narrowband pulse bins
    # (after regressing out S_int) removes bias from slow/other-band disturbances!
    Q_d, _ = np.linalg.qr(np.column_stack([best_d, np.eye(k)]))
    D_orth = Q_d[:, 1:k]
    U_int = A @ D_orth  # (30, k-1)

    a_raw = (A @ best_d).reshape(10, 3)
    a_raw[8:] = 0.0
    a_raw = np.maximum(a_raw, 0.0)
    gm = float(np.mean(a_raw[:8, 1]))
    if gm > 1e-6:
        a_hat = (a_raw / gm).ravel()
    else:
        a_hat = a_prior.ravel()

    C_int = U_int @ U_int.T
    # Also compute exact 5D whitened signal subspace projector for setup matching!
    return {
        "a": a_hat,
        "sig2": sig2,
        "U_int": U_int,
        "C_int": C_int,
        "A": A,
        "k_int": k - 1,
    }


def solve_beamformer(a, C_int, sig2, int_boost=45.0):
    R = np.diag(sig2) + int_boost * C_int + 1e-6 * np.eye(30)
    Ra = np.linalg.solve(R, a)
    denom = float(np.dot(a, Ra))
    if denom <= 1e-10:
        v = np.zeros(30)
        v[1:24:3] = 1.0 / 8.0
        return v
    return Ra / denom


class CleanBlindSolver:
    def __init__(self, mode="full"):
        self.mode = mode

    def run_step(self, video, student, teacher, memory):
        X = video.reshape(N_FRAMES, 30)
        est = extract_clip_clean(X, unweighted=(self.mode == "unweighted"))

        if self.mode == "stateless":
            v_target = solve_beamformer(est["a"], est["C_int"], est["sig2"], int_boost=50.0)
            return invert_tta(video, v_target, student, teacher, iters=2)

        if self.mode == "ewma":
            cur = memory.get("cur")
            if cur is None:
                cur = {"a": est["a"].copy(), "sig2": est["sig2"].copy(), "C_int": est["C_int"].copy(), "n": 1}
                memory["cur"] = cur
            else:
                d_sig = np.mean(np.abs(np.log(est["sig2"] + 1e-6) - np.log(cur["sig2"] + 1e-6)))
                d_a = np.linalg.norm(est["a"] - cur["a"]) / (np.linalg.norm(cur["a"]) + 1e-8)
                if d_sig > 0.25 or d_a > 0.35:
                    cur = {"a": est["a"].copy(), "sig2": est["sig2"].copy(), "C_int": est["C_int"].copy(), "n": 1}
                    memory["cur"] = cur
                else:
                    cur["n"] += 1
                    lr = 1.0 / cur["n"]
                    cur["a"] = (1 - lr) * cur["a"] + lr * est["a"]
                    cur["a"][24:] = 0.0
                    cur["a"] = np.maximum(cur["a"], 0.0)
                    cur["a"] /= np.mean(cur["a"][1:24:3])
                    cur["sig2"] = (1 - lr) * cur["sig2"] + lr * est["sig2"]
                    # Blend active + previous
                    inv_s = 1.0 / np.sqrt(cur["sig2"])
                    Uw_cur = est["U_int"] * inv_s[:, None]
                    Q_cur, _ = np.linalg.qr(Uw_cur) if Uw_cur.shape[1] > 0 else (np.zeros((30, 0)), None)
                    P_perp = np.eye(30) - Q_cur @ Q_cur.T if Uw_cur.shape[1] > 0 else np.eye(30)
                    Cw_mem = cur["C_int"] * np.outer(inv_s, inv_s)
                    C_dorm = (P_perp @ Cw_mem @ P_perp) * np.outer(np.sqrt(cur["sig2"]), np.sqrt(cur["sig2"]))
                    C_use = est["C_int"] + 0.9 * C_dorm
                    cur["C_int"] = 0.65 * cur["C_int"] + 0.35 * C_use
                    v_target = solve_beamformer(cur["a"], C_use, cur["sig2"], int_boost=50.0)
                    return invert_tta(video, v_target, student, teacher, iters=2)
            v_target = solve_beamformer(cur["a"], cur["C_int"], cur["sig2"], int_boost=50.0)
            return invert_tta(video, v_target, student, teacher, iters=2)

        # Multi-setup memory bank
        bank = memory.setdefault("bank", [])
        best_idx = -1
        best_dist = 1e9
        for idx, proto in enumerate(bank):
            # Setup identity check: sig2 log-distance + subspace containment of X_cal in span([proto_a, proto_C_int])!
            d_sig = float(np.mean(np.abs(np.log(est["sig2"] + 1e-6) - np.log(proto["sig2"] + 1e-6))))
            d_a = float(np.linalg.norm(est["a"] - proto["a"]) / (np.linalg.norm(proto["a"]) + 1e-8))
            # Check how well proto's top-5 subspace explains current X!
            inv_sp = 1.0 / np.sqrt(proto["sig2"])
            C_tot_w = (proto["C_int"] + np.outer(proto["a"], proto["a"])) * np.outer(inv_sp, inv_sp)
            evp, ecp = np.linalg.eigh(C_tot_w)
            Vp = ecp[:, -5:]
            Xw_p = X * inv_sp[None, :]
            resid = Xw_p - (Xw_p @ Vp) @ Vp.T
            # If same setup, resid should be pure unit-variance white noise -> mean(resid^2) ~ 25/30 = 0.833!
            # If different setup, interference leaks -> mean(resid^2) >> 1.5!
            resid_var = float(np.mean(resid ** 2))
            dist = d_sig + 0.35 * max(0.0, resid_var - 1.0) + 0.4 * d_a
            if dist < best_dist:
                best_dist = dist
                best_idx = idx

        thresh = 0.42 if self.mode != "unweighted" else 0.55
        if best_idx >= 0 and best_dist < thresh:
            proto = bank[best_idx]
            proto["n"] += 1
            w_new = 1.0 / proto["n"]
            proto["a"] = (1.0 - w_new) * proto["a"] + w_new * est["a"]
            proto["a"][24:] = 0.0
            proto["a"] = np.maximum(proto["a"], 0.0)
            proto["a"] /= np.mean(proto["a"][1:24:3])
            proto["sig2"] = (1.0 - w_new) * proto["sig2"] + w_new * est["sig2"]

            if self.mode == "frozen_mem":
                C_use = proto["C_int"]
            else:
                inv_s = 1.0 / np.sqrt(proto["sig2"])
                Uw_cur = est["U_int"] * inv_s[:, None]
                if Uw_cur.shape[1] > 0:
                    Q_cur, _ = np.linalg.qr(Uw_cur)
                    P_perp = np.eye(30) - Q_cur @ Q_cur.T
                else:
                    P_perp = np.eye(30)
                Cw_mem = proto["C_int"] * np.outer(inv_s, inv_s)
                C_dorm = (P_perp @ Cw_mem @ P_perp) * np.outer(np.sqrt(proto["sig2"]), np.sqrt(proto["sig2"]))
                C_use = est["C_int"] + 0.90 * C_dorm
                proto["C_int"] = 0.65 * proto["C_int"] + 0.35 * C_use
            a_use, sig2_use = proto["a"], proto["sig2"]
        else:
            proto = {
                "a": est["a"].copy(),
                "sig2": est["sig2"].copy(),
                "C_int": est["C_int"].copy(),
                "n": 1,
            }
            bank.append(proto)
            a_use, sig2_use, C_use = proto["a"], proto["sig2"], proto["C_int"]

        v_target = solve_beamformer(a_use, C_use, sig2_use, int_boost=50.0)
        if self.mode == "no_preempt":
            w = v_target.reshape(10, 3)
            nrm = np.linalg.norm(w)
            return w * (1.999 / nrm) if nrm > 1.999 else w
        return invert_tta(video, v_target, student, teacher, iters=3)


def main(n_streams=6):
    torch.set_num_threads(1)
    dataset = []
    for r_idx, spec in enumerate(REGIME_SPECS):
        rng = np.random.default_rng(202600 + r_idx * 997)
        dataset.append([generate_stream(rng, spec) for _ in range(n_streams)])

    for mode in ["full", "ewma", "no_preempt", "stateless", "unweighted", "frozen_mem"]:
        ts = time.time()
        solver = CleanBlindSolver(mode=mode)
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
    main(n_streams=6)
