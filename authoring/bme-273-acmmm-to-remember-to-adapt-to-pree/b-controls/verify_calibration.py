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
from test_mvdr_blind import init_a_from_clip


def extract_U_from_X_no_p(X, p_hat, a_hat, sig2, ev_thresh=6.0, U_anchor=None):
    """Extract active disturbance directions from X orthogonal to p_hat in time, guarded against pulse leakage."""
    T = float(X.shape[0])
    inv_s = 1.0 / np.sqrt(np.maximum(sig2, 1e-8))
    s_hat = np.sqrt(np.maximum(sig2, 1e-8))
    p_norm2 = float(np.dot(p_hat, p_hat))
    if p_norm2 < 1e-10:
        return np.zeros((30, 0)), np.zeros((300, 0))

    X_no_p = X - np.outer(p_hat, (p_hat @ X) / p_norm2)
    Xw_no_p = X_no_p * inv_s[None, :]
    Us, Ss, Vts = np.linalg.svd(Xw_no_p, full_matrices=False)
    ev = (Ss ** 2) / T

    aw = a_hat * inv_s
    aw_u = aw / (np.linalg.norm(aw) + 1e-12)

    if U_anchor is not None and U_anchor.shape[1] > 0:
        Qa, _ = np.linalg.qr(U_anchor * inv_s[:, None])
    else:
        Qa = None

    keep = []
    for i in range(min(5, len(ev))):
        if ev[i] <= ev_thresh:
            break
        vi = Vts[i]
        # Reject if it's purely leftover pulse (aligned with a_w and NOT aligned with anchor)
        cos_a = abs(float(np.dot(vi, aw_u)))
        if Qa is not None:
            proj_anchor = float(np.linalg.norm(Qa.T @ vi))
            # If this vector is almost orthogonal to the known 4D setup disturbance subspace, skip!
            if proj_anchor < 0.65:
                continue
        elif cos_a > 0.88:
            continue
        keep.append(i)
        if len(keep) == 4:
            break

    if not keep:
        return np.zeros((30, 0)), np.zeros((300, 0))
    S_U = Us[:, keep]
    U_act = s_hat[:, None] * Vts[keep].T
    return U_act, S_U


def merge_anchored_rank4(U_mem, U_cur, sig2, adapt_rate=0.75):
    """Merge current active U_cur into stored 4D U_mem in whitened space, preserving dormant directions."""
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
        _, ec = np.linalg.eigh(P_blend)
        return s_hat[:, None] * ec[:, -4:]

    # Find dormant orthogonal complement of Qc inside span(Qm)
    Qm_perp = Qm - Qc @ (Qc.T @ Qm)
    u_p, s_p, _ = np.linalg.svd(Qm_perp, full_matrices=False)
    n_fill = min(4 - k_cur, int(np.sum(s_p > 0.25)))
    # Also softly blend the active part Qc with its projection in Qm
    if n_fill > 0:
        Q_comb = np.column_stack([Qc, u_p[:, :n_fill]])
    else:
        Q_comb = Qc
    return s_hat[:, None] * Q_comb


def refine_clip_safe(X, sig2, a_init, U_mem=None):
    T = float(X.shape[0])
    C = (X.T @ X) / T
    a_hat = a_init.copy()

    if U_mem is not None and U_mem.shape[1] > 0:
        v = gls_beamformer(a_hat, U_mem, sig2)
    else:
        Ca = np.linalg.solve(C + 1e-5 * np.eye(30), a_hat)
        v = Ca / max(float(np.dot(a_hat, Ca)), 1e-10)

    U_act = np.zeros((30, 0))
    for _it in range(4):
        p_hat = X @ v
        p_hat -= p_hat.mean()
        U_act, S_U = extract_U_from_X_no_p(X, p_hat, a_hat, sig2, ev_thresh=6.0, U_anchor=U_mem)
        k_act = U_act.shape[1]
        if k_act > 0:
            p_clean = p_hat - S_U @ (S_U.T @ p_hat)
        else:
            p_clean = p_hat

        # Unbiased estimate of a: X^T p_clean - (T - k_act) * (sig2 * v)
        a_raw = (X.T @ p_clean - (T - k_act) * (sig2 * v)).reshape(10, 3)
        if np.mean(a_raw[:8, 1]) < 0:
            a_raw = -a_raw
        a_raw[8:] = 0.0
        a_raw = np.maximum(a_raw, 0.0)
        gm = float(np.mean(a_raw[:8, 1]))
        if gm > 1e-6:
            a_cand = (a_raw / gm).ravel()
            # Guard against huge jump if U_mem is given
            if U_mem is None or np.linalg.norm(a_cand - a_init) / (np.linalg.norm(a_init) + 1e-8) < 0.45:
                a_hat = a_cand

        U_use = merge_anchored_rank4(U_mem, U_act, sig2, adapt_rate=0.80) if (U_mem is not None and U_mem.shape[1] > 0) else U_act
        if U_use.shape[1] > 0:
            v = gls_beamformer(a_hat, U_use, sig2)
        else:
            iv = a_hat / sig2
            v = iv / float(np.dot(a_hat, iv))

    return a_hat, U_act


class SafeBlindSolver:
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
            a_hat, U_act = refine_clip_safe(X, sig2_clip, a0, U_mem=None)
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
                a_hat, U_act = refine_clip_safe(X, sig2_clip, a0, U_mem=None)
                cur = {"a": a_hat, "sig2": sig2_clip.copy(), "U_mem": U_act, "n": 1}
                memory["cur"] = cur
                U_use = U_act
            else:
                a_hat, U_act = refine_clip_safe(X, cur["sig2"], cur["a"], U_mem=cur["U_mem"])
                cur["n"] += 1
                lr = 1.0 / cur["n"]
                cur["a"] = (1 - lr) * cur["a"] + lr * a_hat
                cur["a"][24:] = 0.0
                cur["a"] = np.maximum(cur["a"], 0.0)
                cur["a"] /= np.mean(cur["a"][1:24:3])
                cur["sig2"] = (1 - lr) * cur["sig2"] + lr * sig2_clip
                U_use = merge_anchored_rank4(cur["U_mem"], U_act, cur["sig2"], adapt_rate=0.80)
                cur["U_mem"] = merge_anchored_rank4(cur["U_mem"], U_act, cur["sig2"], adapt_rate=0.55)
            v_target = gls_beamformer(cur["a"], U_use, cur["sig2"]) if U_use.shape[1] > 0 else (cur["a"] / cur["sig2"]) / np.dot(cur["a"], cur["a"] / cur["sig2"])
            return invert_tta(video, v_target, student, teacher, iters=3)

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
            dist = d_sig + 0.55 * max(0.0, resid_var - 0.95)
            if dist < best_dist:
                best_dist = dist
                best_idx = idx

        thresh = 0.45 if not unw else 0.70
        if best_idx >= 0 and best_dist < thresh:
            proto = bank[best_idx]
            a_hat, U_act = refine_clip_safe(X, proto["sig2"], proto["a"], U_mem=proto["U_mem"])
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
                U_use = merge_anchored_rank4(proto["U_mem"], U_act, proto["sig2"], adapt_rate=0.82)
                proto["U_mem"] = merge_anchored_rank4(proto["U_mem"], U_act, proto["sig2"], adapt_rate=0.55)
            a_use, sig2_use = proto["a"], proto["sig2"]
        else:
            a0 = init_a_from_clip(X, sig2_clip)
            a_hat, U_act = refine_clip_safe(X, sig2_clip, a0, U_mem=None)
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
        solver = SafeBlindSolver(mode=mode)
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
