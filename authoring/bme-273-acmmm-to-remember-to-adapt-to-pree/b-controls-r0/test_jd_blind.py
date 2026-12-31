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


def jacobi_joint_diag(Ms, max_sweeps=40, tol=1e-6):
    """Cardoso-Souloumiac real orthogonal joint diagonalization of symmetric (k, k) matrices."""
    k = Ms[0].shape[0]
    Mats = [M.copy() for M in Ms]
    Q = np.eye(k)
    for _ in range(max_sweeps):
        max_s = 0.0
        for p in range(k):
            for q in range(p + 1, k):
                # Minimize sum_m (M_m[p, q]')^2  <=> maximize sum_m (M_m[p,p]' - M_m[q,q]')^2
                g11 = g12 = g22 = 0.0
                for M in Mats:
                    h1 = M[p, p] - M[q, q]
                    h2 = M[p, q] + M[q, p]
                    g11 += h1 * h1
                    g12 += h1 * h2
                    g22 += h2 * h2
                # Principal eigenvector of [[g11, g12], [g12, g22]]
                diff = g11 - g22
                r = math.hypot(diff, 2.0 * g12)
                if r < 1e-15:
                    continue
                cos2t = (diff + r) / (2.0 * r) if diff >= 0 else (2.0 * g12 * g12) / (r * (r - diff))
                cos2t = max(min(cos2t, 1.0), -1.0)
                # Direct formula: tan(2*theta) = 2*g12 / (g11 - g22)
                theta = 0.5 * math.atan2(2.0 * g12, diff)
                c = math.cos(theta)
                s = math.sin(theta)
                if abs(s) > 1e-7:
                    max_s = max(max_s, abs(s))
                    for M in Mats:
                        mp = M[p, :].copy()
                        mq = M[q, :].copy()
                        M[p, :] = c * mp + s * mq
                        M[q, :] = -s * mp + c * mq
                        mp = M[:, p].copy()
                        mq = M[:, q].copy()
                        M[:, p] = c * mp + s * mq
                        M[:, q] = -s * mp + c * mq
                    qp = Q[:, p].copy()
                    qq = Q[:, q].copy()
                    Q[:, p] = c * qp + s * qq
                    Q[:, q] = -s * qp + c * qq
        if max_s < tol:
            break
    return Q


def spectral_temporal_jd(Xw, k=5):
    """Joint diagonalization across narrowband spectral + time-segmented covariances."""
    T, D = Xw.shape
    U, S, Vt = np.linalg.svd(Xw, full_matrices=False)
    k = min(k, len(S))
    Z = U[:, :k] * math.sqrt(T)  # (T, k), Z^T Z / T = I

    # Build target matrices:
    # 1. Frequency-domain real cross-spectral matrices across narrow bands
    Zf = np.fft.rfft(Z * np.hanning(T)[:, None], axis=0)
    freqs = np.fft.rfftfreq(T, d=1.0 / FS)
    Ms = []
    # Slow bands
    band_edges = [(0.05, 0.25), (0.25, 0.55)]
    # Narrow HR bands every 0.20 Hz from 0.60 to 3.00 Hz
    f = 0.60
    while f < 3.00:
        band_edges.append((f, f + 0.25))
        f += 0.20
    # Harmonic / broadband bands
    band_edges += [(3.0, 4.5), (4.5, 7.0), (7.0, 12.0)]
    for lo, hi in band_edges:
        mask = (freqs >= lo) & (freqs < hi)
        if np.any(mask):
            sub = Zf[mask]
            M = np.real(sub.conj().T @ sub)
            tr = np.trace(M)
            if tr > 1e-12:
                Ms.append(M / tr)
    # 2. Time-segmented covariances (5 windows of 60 frames) -> separates bursty motion!
    for w_idx in range(5):
        seg = Z[w_idx * 60 : (w_idx + 1) * 60]
        M = (seg.T @ seg) / 60.0
        Ms.append(M / (np.trace(M) + 1e-12))
    # 3. Time-lagged covariances
    for lag in (1, 2, 4, 8, 15):
        Cl = (Z[:-lag].T @ Z[lag:]) / (T - lag)
        Ms.append(0.5 * (Cl + Cl.T))

    Q = jacobi_joint_diag(Ms)
    S_sep = Z @ Q
    A_w = (Vt[:k].T * (S[:k] / math.sqrt(T))[None, :]) @ Q
    return S_sep, A_w


def score_pulse_candidate(col, wave):
    c3 = col.reshape(10, 3)
    if np.mean(c3[:8, 1]) < 0:
        c3 = -c3
        wave = -wave
    norm_all = np.linalg.norm(c3) + 1e-12
    ref_frac = np.linalg.norm(c3[8:]) / norm_all
    skin = c3[:8]
    neg_frac = np.linalg.norm(np.minimum(skin, 0.0)) / (np.linalg.norm(skin) + 1e-12)
    mean_rgb = np.mean(skin, axis=0)
    prior = np.array([0.40, 1.0, 0.26])
    prior /= np.linalg.norm(prior)
    rgb_cos = float(np.dot(mean_rgb, prior) / (np.linalg.norm(mean_rgb) + 1e-12))
    # Check each patch green dominance and low sign variance
    g_pos_frac = float(np.mean(skin[:, 1] > 0.05 * np.max(np.abs(skin[:, 1]))))
    g_dom = float(np.mean((skin[:, 1] > skin[:, 0]) & (skin[:, 1] > skin[:, 2])))

    fft = np.abs(np.fft.rfft(wave * np.hanning(len(wave)))) ** 2
    freqs = np.fft.rfftfreq(len(wave), d=1.0 / FS)
    tot = np.sum(fft) + 1e-12
    in_hr = np.sum(fft[(freqs >= 0.65) & (freqs <= 3.0)]) / tot
    slow = np.sum(fft[freqs < 0.55]) / tot
    # Kurtosis penalty for bursts (pulse has near-sinusoidal kurtosis ~ 1.5-2.2, bursts have kurtosis > 5)
    w_std = sd(wave) + 1e-12
    kurt = float(np.mean(((wave - wave.mean()) / w_std) ** 4))
    kurt_pen = max(0.0, kurt - 3.2) * 0.25

    score = (
        -6.0 * ref_frac
        - 5.0 * neg_frac
        + 3.0 * rgb_cos
        + 1.5 * g_pos_frac
        + 1.2 * g_dom
        + 1.8 * in_hr
        - 2.0 * slow
        - kurt_pen
    )
    return score, c3.ravel(), wave


def extract_clip_jd(X, unweighted=False):
    T, D = X.shape
    if unweighted:
        sig2 = np.ones(D) * 0.3
        C = (X.T @ X) / T
    else:
        sig2, C = estimate_noise_and_subspace(X, rank=5, n_iter=8)
    inv_s = 1.0 / np.sqrt(sig2)
    Xw = X * inv_s[None, :]
    Cw = (Xw.T @ Xw) / T
    ev, ec = np.linalg.eigh(Cw)
    idx = np.argsort(ev)[::-1]
    ev = ev[idx]
    k_act = int(np.sum(ev > 1.35))
    k_act = max(2, min(5, k_act))

    S_sep, A_w = spectral_temporal_jd(Xw, k=k_act)
    A_orig = A_w * np.sqrt(sig2)[:, None]

    best_i = 0
    best_sc = -1e9
    best_a = None
    best_wave = None
    for i in range(k_act):
        sc, a_cand, w_cand = score_pulse_candidate(A_orig[:, i], S_sep[:, i])
        if sc > best_sc:
            best_sc = sc
            best_i = i
            best_a = a_cand
            best_wave = w_cand

    # Refine a_hat by OLS regression of X on best_wave after projecting out other separated waves!
    other_idx = [i for i in range(k_act) if i != best_i]
    S_all = np.column_stack([best_wave] + [S_sep[:, j] for j in other_idx])
    # Exact OLS: A_ols = (X^T S_all) (S_all^T S_all)^{-1}
    A_ols = np.linalg.lstsq(S_all, X, rcond=None)[0].T  # (30, k_act)
    a_raw = A_ols[:, 0].reshape(10, 3).copy()
    if np.mean(a_raw[:8, 1]) < 0:
        a_raw = -a_raw
    a_raw[8:, :] = 0.0
    a_raw = np.maximum(a_raw, 0.0)
    gm = np.mean(a_raw[:8, 1])
    if gm > 1e-6:
        a_hat = (a_raw / gm).ravel()
    else:
        a_hat = np.zeros(30)
        a_hat[1:24:3] = 1.0
        a_hat[0:24:3] = 0.4
        a_hat[2:24:3] = 0.26

    # Interference columns (exact scale)
    U_int = A_ols[:, 1:]  # (30, k_act - 1)
    # Remove any small pulse-scale projection? No, U_int already corresponds to S_other orthogonal to best_wave
    # Build signal-weighted interference covariance C_int = U_int @ Cov(S_other) @ U_int.T
    if len(other_idx) > 0:
        S_other = S_all[:, 1:]
        C_int = (U_int @ (S_other.T @ S_other / T) @ U_int.T)
    else:
        C_int = np.zeros((30, 30))

    return {
        "a": a_hat,
        "sig2": sig2,
        "U_int": U_int,
        "C_int": C_int,
        "k_int": len(other_idx),
        "score": best_sc,
    }


def solve_beamformer(a, C_int, sig2, int_boost=35.0):
    R = np.diag(sig2) + int_boost * C_int + 1e-6 * np.eye(30)
    Ra = np.linalg.solve(R, a)
    denom = float(np.dot(a, Ra))
    if denom <= 1e-10:
        v = np.zeros(30)
        v[1:24:3] = 1.0 / 8.0
        return v
    return Ra / denom


class ImprovedBlindSolver:
    def __init__(self, mode="full"):
        self.mode = mode

    def run_step(self, video, student, teacher, memory):
        X = video.reshape(N_FRAMES, 30)
        est = extract_clip_jd(X, unweighted=(self.mode == "unweighted"))

        if self.mode == "stateless":
            v_target = solve_beamformer(est["a"], est["C_int"], est["sig2"], int_boost=40.0)
            return invert_tta(video, v_target, student, teacher, iters=2)

        if self.mode == "ewma":
            cur = memory.get("cur")
            if cur is None:
                cur = {"a": est["a"].copy(), "sig2": est["sig2"].copy(), "C_int": est["C_int"].copy(), "n": 1}
                memory["cur"] = cur
            else:
                d_sig = np.mean(np.abs(np.log(est["sig2"] + 1e-6) - np.log(cur["sig2"] + 1e-6)))
                d_a = np.linalg.norm(est["a"] - cur["a"]) / (np.linalg.norm(cur["a"]) + 1e-8)
                if d_sig > 0.30 or d_a > 0.22:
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
                    cur["C_int"] = 0.60 * cur["C_int"] + 0.40 * est["C_int"]
            C_use = 0.45 * cur["C_int"] + 0.55 * est["C_int"]
            v_target = solve_beamformer(cur["a"], C_use, cur["sig2"], int_boost=40.0)
            return invert_tta(video, v_target, student, teacher, iters=2)

        # Multi-setup memory bank
        bank = memory.setdefault("bank", [])
        best_idx = -1
        best_dist = 1e9
        for idx, proto in enumerate(bank):
            d_sig = np.mean(np.abs(np.log(est["sig2"] + 1e-6) - np.log(proto["sig2"] + 1e-6)))
            d_a = np.linalg.norm(est["a"] - proto["a"]) / (np.linalg.norm(proto["a"]) + 1e-8)
            dist = d_sig + 1.5 * d_a
            if dist < best_dist:
                best_dist = dist
                best_idx = idx

        thresh = 0.42 if self.mode != "unweighted" else 0.25
        if best_idx >= 0 and best_dist < thresh:
            proto = bank[best_idx]
            proto["n"] += 1
            w_new = 1.0 / proto["n"]
            proto["a"] = (1.0 - w_new) * proto["a"] + w_new * est["a"]
            proto["a"][24:] = 0.0
            proto["a"] = np.maximum(proto["a"], 0.0)
            proto["a"] /= np.mean(proto["a"][1:24:3])
            proto["sig2"] = (1.0 - w_new) * proto["sig2"] + w_new * est["sig2"]

            # Preserve dormant directions from proto["C_int"] while adapting active directions from est["C_int"]!
            # Normalize C_int scale or keep top-4 whitened eigenvectors
            if self.mode == "frozen_mem":
                # Ablation: never adapt disturbance subspace after step 0 of setup!
                C_use = proto["C_int"]
            else:
                # Project proto C_int orthogonal to est["U_int"] to keep ONLY dormant part of proto,
                # and replace active directions with est["C_int"]!
                inv_s = 1.0 / np.sqrt(proto["sig2"])
                Uw_cur = est["U_int"] * inv_s[:, None]
                if Uw_cur.shape[1] > 0:
                    Q_cur, _ = np.linalg.qr(Uw_cur)
                    P_perp = np.eye(30) - Q_cur @ Q_cur.T
                else:
                    P_perp = np.eye(30)
                Cw_mem = proto["C_int"] * np.outer(inv_s, inv_s)
                Cw_dormant = P_perp @ Cw_mem @ P_perp
                C_dormant = Cw_dormant * np.outer(np.sqrt(proto["sig2"]), np.sqrt(proto["sig2"]))
                # Combined covariance: active current directions (fresh!) + dormant remembered directions!
                C_use = est["C_int"] + 0.85 * C_dormant
                # Update stored prototype C_int smoothly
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

        v_target = solve_beamformer(a_use, C_use, sig2_use, int_boost=45.0)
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
        solver = ImprovedBlindSolver(mode=mode)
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
