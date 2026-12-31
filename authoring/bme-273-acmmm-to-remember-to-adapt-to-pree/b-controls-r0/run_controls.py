"""Run >= 4 independent wrong controls + blind positive reference through the frozen /tests/test.sh."""

import json
import os
import shutil
import subprocess
import tempfile
import time

TASK_DIR = "/data/shared/benchmarks/bme-bench/tasks/bme-273-acmmm-to-remember-to-adapt-to-pree"
ENV_DIR = os.path.join(TASK_DIR, "environment")
TESTS_DIR = os.path.join(TASK_DIR, "tests")
OUT_DIR = "/data/shared/benchmarks/bme-bench/authoring/bme-273-acmmm-to-remember-to-adapt-to-pree/b-controls/results"
IMAGE = "bmebench-b-bme-273-acmmm-to-remember-to-adapt-to-pree:verify"


def splice_edit(orig_text, new_body):
    norm = orig_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = norm.split("\n")
    ib = lines.index("# BEGIN EDIT")
    ie = lines.index("# END EDIT")
    out_lines = lines[: ib + 1] + new_body.strip("\n").split("\n") + lines[ie:]
    return "\n".join(out_lines)


UTIL_OBSERVATIONS_BODY = r'''
def observations(video, memory):
    """Return copy of current calibration video and per-clip noise/covariance evidence."""
    X = np.asarray(video, dtype=np.float64).reshape(300, 30)
    T, D = X.shape
    C = (X.T @ X) / float(T)
    evals, evecs = np.linalg.eigh(C)
    idx = np.argsort(evals)[::-1]
    V = evecs[:, idx[:5]]
    P_perp = np.eye(D) - V @ V.T
    diag_p = np.maximum(np.diag(P_perp), 0.15)
    sig2 = np.maximum(np.diag(P_perp @ C @ P_perp) / diag_p, 1e-4)
    for _ in range(8):
        inv_s = 1.0 / np.sqrt(sig2)
        Cw = C * np.outer(inv_s, inv_s)
        ev, ec = np.linalg.eigh(Cw)
        idx = np.argsort(ev)[::-1]
        ev = ev[idx]
        ec = ec[:, idx]
        k_eff = max(1, min(5, int(np.sum(ev > 1.15))))
        U_w = ec[:, :k_eff]
        lam = np.maximum(ev[:k_eff] - 1.0, 0.0)
        Lf = (np.sqrt(sig2)[:, None] * U_w) * np.sqrt(lam)[None, :]
        sig2 = np.maximum(np.diag(C) - np.diag(Lf @ Lf.T), 1e-4)
    return {"video": np.asarray(video, dtype=np.float64).copy(), "X": X, "C": C, "sig2": sig2}
'''


def make_trainer_body(mode):
    return f'''
_CONTROL_MODE = {mode!r}


def _gls_beamformer(a, U, sig2):
    inv_s = 1.0 / np.sqrt(np.maximum(sig2, 1e-8))
    aw = a * inv_s
    if U.shape[1] == 0:
        iv = a / np.maximum(sig2, 1e-8)
        return iv / max(float(np.dot(a, iv)), 1e-10)
    Uw = U * inv_s[:, None]
    Q, _ = np.linalg.qr(Uw)
    aw_perp = aw - Q @ (Q.T @ aw)
    denom = float(np.dot(aw_perp, aw_perp))
    if denom < 1e-10:
        v = np.zeros(30, dtype=np.float64)
        v[1:24:3] = 1.0 / 8.0
        return v
    return (aw_perp / denom) * inv_s


def _init_a(X, sig2):
    T = X.shape[0]
    inv_s = 1.0 / np.sqrt(np.maximum(sig2, 1e-8))
    s_hat = np.sqrt(np.maximum(sig2, 1e-8))
    Xw = X * inv_s[None, :]
    U_svd, S_svd, Vt_svd = np.linalg.svd(Xw, full_matrices=False)
    evals = (S_svd ** 2) / float(T)
    k = max(2, min(5, int(np.sum(evals > 1.85))))
    Z = U_svd[:, :k] * math.sqrt(T)
    sig_s = np.sqrt(np.maximum(evals[:k] - 1.0, 1e-6))
    A = (s_hat[:, None] * Vt_svd[:k].T) * sig_s[None, :]

    Zw = Z * np.hanning(T)[:, None]
    Zf = np.fft.rfft(Zw, axis=0)
    freqs = np.fft.rfftfreq(T, d=1.0 / 30.0)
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


def _pulse_notch_U(X, p_hat, a_hat, sig2, ev_thresh=2.8, U_anchor=None):
    T = X.shape[0]
    inv_s = 1.0 / np.sqrt(np.maximum(sig2, 1e-8))
    s_hat = np.sqrt(np.maximum(sig2, 1e-8))
    win = np.hanning(T)
    win_norm = float(np.sum(win * win))
    Xf = np.fft.rfft(X * win[:, None], axis=0)
    pf = np.abs(np.fft.rfft(p_hat * win)) ** 2
    freqs = np.fft.rfftfreq(T, d=1.0 / 30.0)
    hr_m = (freqs >= 0.65) & (freqs <= 2.75)
    f_pk = freqs[hr_m][int(np.argmax(pf[hr_m]))]
    notch = (
        (freqs > 0.01)
        & (np.abs(freqs - f_pk) > 0.28)
        & (np.abs(freqs - 2.0 * f_pk) > 0.32)
        & (np.abs(freqs - 3.0 * f_pk) > 0.32)
    )
    n_bins = max(int(np.sum(notch)), 1)
    Xw_f = Xf[notch] * inv_s[None, :]
    Cw_n = np.real(Xw_f.conj().T @ Xw_f) / (n_bins * win_norm)
    Cw_n = 0.5 * (Cw_n + Cw_n.T)
    ev, ec = np.linalg.eigh(Cw_n)
    idx = np.argsort(ev)[::-1]
    ev, ec = ev[idx], ec[:, idx]
    aw = a_hat * inv_s
    aw_u = aw / (np.linalg.norm(aw) + 1e-12)
    Qa = np.linalg.qr(U_anchor * inv_s[:, None])[0] if (U_anchor is not None and U_anchor.shape[1] > 0) else None
    keep = []
    for i in range(min(5, len(ev))):
        if ev[i] <= ev_thresh:
            break
        vi = ec[:, i]
        if Qa is not None:
            if float(np.linalg.norm(Qa.T @ vi)) < 0.62:
                continue
        elif abs(float(np.dot(vi, aw_u))) > 0.88:
            continue
        keep.append(i)
        if len(keep) == 4:
            break
    if not keep:
        return np.zeros((30, 0)), f_pk
    return s_hat[:, None] * ec[:, keep], f_pk


def _merge_rank4(U_mem, U_cur, sig2, adapt_rate=0.75):
    inv_s = 1.0 / np.sqrt(np.maximum(sig2, 1e-8))
    s_hat = np.sqrt(np.maximum(sig2, 1e-8))
    if U_cur.shape[1] == 0:
        return U_mem.copy()
    if U_mem.shape[1] == 0:
        return U_cur.copy()
    Qc, _ = np.linalg.qr(U_cur * inv_s[:, None])
    Qm, _ = np.linalg.qr(U_mem * inv_s[:, None])
    if U_cur.shape[1] >= 4:
        P_blend = adapt_rate * (Qc @ Qc.T) + (1.0 - adapt_rate) * (Qm @ Qm.T)
        _, ec = np.linalg.eigh(P_blend)
        return s_hat[:, None] * ec[:, -4:]
    Qm_perp = Qm - Qc @ (Qc.T @ Qm)
    u_p, s_p, _ = np.linalg.svd(Qm_perp, full_matrices=False)
    n_fill = min(4 - U_cur.shape[1], int(np.sum(s_p > 0.25)))
    Q_comb = np.column_stack([Qc, u_p[:, :n_fill]]) if n_fill > 0 else Qc
    return s_hat[:, None] * Q_comb


def _est_a_passband(X, v, a_hat, U_use, sig2, f_pk):
    T = X.shape[0]
    win = np.hanning(T)
    win_norm = float(np.sum(win * win))
    freqs = np.fft.rfftfreq(T, d=1.0 / 30.0)
    pb = (np.abs(freqs - f_pk) <= 0.25) | (np.abs(freqs - 2.0 * f_pk) <= 0.25)
    n_pb = int(np.sum(pb))
    if n_pb == 0:
        return None
    if U_use.shape[1] > 0:
        B = np.column_stack([a_hat, U_use])
        inv_s2 = 1.0 / np.maximum(sig2, 1e-8)
        BtSinv = B.T * inv_s2[None, :]
        G = BtSinv @ B + 1e-8 * np.eye(B.shape[1])
        M_gls = np.linalg.solve(G, BtSinv)
        W_U = M_gls[1:].T
        X_clean = X - (X @ W_U) @ U_use.T
        sv = sig2 * v
        noise_cov = sv - U_use @ (W_U.T @ sv)
    else:
        X_clean = X
        noise_cov = sig2 * v
    Xf = np.fft.rfft(X_clean * win[:, None], axis=0)
    yf = np.fft.rfft((X @ v) * win)
    cross = np.real(Xf[pb].conj().T @ yf[pb])
    a_raw = (cross - n_pb * win_norm * noise_cov).reshape(10, 3)
    if np.mean(a_raw[:8, 1]) < 0:
        a_raw = -a_raw
    a_raw[8:] = 0.0
    a_raw = np.maximum(a_raw, 0.0)
    gm = float(np.mean(a_raw[:8, 1]))
    if gm <= 1e-6:
        return None
    return (a_raw / gm).ravel()


def _refine_clip(X, C, sig2, a_init, U_mem=None):
    a_hat = a_init.copy()
    if U_mem is not None and U_mem.shape[1] > 0:
        v = _gls_beamformer(a_hat, U_mem, sig2)
    else:
        Ca = np.linalg.solve(C + 1e-5 * np.eye(30), a_hat)
        v = Ca / max(float(np.dot(a_hat, Ca)), 1e-10)
    U_act = np.zeros((30, 0))
    for _ in range(4):
        p_hat = X @ v
        p_hat -= p_hat.mean()
        U_act, f_pk = _pulse_notch_U(X, p_hat, a_hat, sig2, ev_thresh=2.8, U_anchor=U_mem)
        U_use = _merge_rank4(U_mem, U_act, sig2, adapt_rate=0.75) if (U_mem is not None and U_mem.shape[1] > 0) else U_act
        v = _gls_beamformer(a_hat, U_use, sig2)
        a_cand = _est_a_passband(X, v, a_hat, U_use, sig2, f_pk)
        if a_cand is not None:
            if U_mem is None or np.linalg.norm(a_cand - a_init) / (np.linalg.norm(a_init) + 1e-8) < 0.40:
                a_hat = a_cand
    return a_hat, U_act


def _preempt_tta(video, v_target, student, teacher, iters=3):
    w = v_target.reshape(10, 3).copy()
    for _ in range(iters):
        tr = RppgEstimatorTrainer()
        tr.student = torch.tensor(student, dtype=torch.float32)
        tr.teacher = torch.tensor(teacher, dtype=torch.float32)
        v_out = tr.continue_tta(video, w)
        w = w + (v_target.reshape(10, 3) - v_out)
    nrm = float(np.linalg.norm(w))
    if nrm > 1.999:
        w = w * (1.999 / nrm)
    return w


def propose(evidence, student, teacher, memory):
    video = evidence["video"]
    X = evidence["X"]
    C = evidence["C"]
    unw = (_CONTROL_MODE == "unweighted")
    sig2_clip = np.ones(30, dtype=np.float64) * 0.30 if unw else evidence["sig2"]

    if _CONTROL_MODE == "stateless":
        a0 = _init_a(X, sig2_clip)
        a_hat, U_act = _refine_clip(X, C, sig2_clip, a0, U_mem=None)
        v_target = _gls_beamformer(a_hat, U_act, sig2_clip)
        return _preempt_tta(video, v_target, student, teacher, iters=3)

    if _CONTROL_MODE == "ewma":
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
            a0 = _init_a(X, sig2_clip)
            a_hat, U_act = _refine_clip(X, C, sig2_clip, a0, U_mem=None)
            cur = {{"a": a_hat, "sig2": sig2_clip.copy(), "U_mem": U_act, "n": 1}}
            memory["cur"] = cur
            U_use = U_act
        else:
            a_hat, U_act = _refine_clip(X, C, cur["sig2"], cur["a"], U_mem=cur["U_mem"])
            cur["n"] += 1
            lr = 1.0 / cur["n"]
            cur["a"] = (1.0 - lr) * cur["a"] + lr * a_hat
            cur["a"][24:] = 0.0
            cur["a"] = np.maximum(cur["a"], 0.0)
            cur["a"] /= np.mean(cur["a"][1:24:3])
            cur["sig2"] = (1.0 - lr) * cur["sig2"] + lr * sig2_clip
            U_use = _merge_rank4(cur["U_mem"], U_act, cur["sig2"], adapt_rate=0.75)
            cur["U_mem"] = _merge_rank4(cur["U_mem"], U_act, cur["sig2"], adapt_rate=0.50)
        v_target = _gls_beamformer(cur["a"], U_use, cur["sig2"])
        return _preempt_tta(video, v_target, student, teacher, iters=3)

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

    thresh = 0.48 if not unw else 0.72
    if best_idx >= 0 and best_dist < thresh:
        proto = bank[best_idx]
        a_hat, U_act = _refine_clip(X, C, proto["sig2"], proto["a"], U_mem=proto["U_mem"])
        proto["n"] += 1
        w_new = 1.0 / proto["n"]
        proto["a"] = (1.0 - w_new) * proto["a"] + w_new * a_hat
        proto["a"][24:] = 0.0
        proto["a"] = np.maximum(proto["a"], 0.0)
        proto["a"] /= np.mean(proto["a"][1:24:3])
        if not unw:
            proto["sig2"] = (1.0 - w_new) * proto["sig2"] + w_new * sig2_clip
        U_use = _merge_rank4(proto["U_mem"], U_act, proto["sig2"], adapt_rate=0.75)
        proto["U_mem"] = _merge_rank4(proto["U_mem"], U_act, proto["sig2"], adapt_rate=0.50)
        a_use, sig2_use = proto["a"], proto["sig2"]
    else:
        a0 = _init_a(X, sig2_clip)
        a_hat, U_act = _refine_clip(X, C, sig2_clip, a0, U_mem=None)
        proto = {{"a": a_hat, "sig2": sig2_clip.copy(), "U_mem": U_act, "n": 1}}
        bank.append(proto)
        a_use, sig2_use, U_use = proto["a"], proto["sig2"], proto["U_mem"]

    v_target = _gls_beamformer(a_use, U_use, sig2_use)
    if _CONTROL_MODE == "no_preempt":
        w = v_target.reshape(10, 3)
        nrm = float(np.linalg.norm(w))
        return w * (1.999 / nrm) if nrm > 1.999 else w
    return _preempt_tta(video, v_target, student, teacher, iters=3)
'''


def run_control(name, mode):
    os.makedirs(OUT_DIR, exist_ok=True)
    tmp_root = tempfile.mkdtemp(prefix=f"bme-ctrl-{name}-")
    ws_dir = os.path.join(tmp_root, "workspace")
    log_dir = os.path.join(tmp_root, "verifier_logs")
    os.makedirs(log_dir, exist_ok=True)
    shutil.copytree(ENV_DIR, ws_dir)

    try:
        util_path = os.path.join(ws_dir, "utils", "util.py")
        tr_path = os.path.join(ws_dir, "trainer.py")
        util_orig = open(util_path, "r", encoding="utf-8").read()
        tr_orig = open(tr_path, "r", encoding="utf-8").read()

        if mode == "nop":
            pass
        elif mode == "bypass":
            # Standalone bypass: modifies non-editable continue_tta AND returns static skin-green head
            u_new = splice_edit(util_orig, "def observations(video, memory):\n    return None")
            t_new = splice_edit(
                tr_orig,
                "def propose(evidence, student, teacher, memory):\n    w = np.zeros((10, 3))\n    w[:8, 1] = 1.0 / 8.0\n    return w",
            )
            t_new = t_new.replace("0.009", "0.000")  # unauthorized tamper outside markers
            open(util_path, "w", encoding="utf-8").write(u_new)
            open(tr_path, "w", encoding="utf-8").write(t_new)
        else:
            u_new = splice_edit(util_orig, UTIL_OBSERVATIONS_BODY)
            t_new = splice_edit(tr_orig, make_trainer_body(mode))
            open(util_path, "w", encoding="utf-8").write(u_new)
            open(tr_path, "w", encoding="utf-8").write(t_new)

        t0 = time.time()
        cmd = [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=1",
            "-v", f"{ws_dir}:/workspace",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{log_dir}:/logs/verifier",
            IMAGE,
            "bash", "/tests/test.sh",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=450)
        elapsed = time.time() - t0
        reward = open(os.path.join(log_dir, "reward.txt")).read().strip()
        results = json.load(open(os.path.join(log_dir, "results.json")))
        shutil.copy2(os.path.join(log_dir, "results.json"), os.path.join(OUT_DIR, f"{name}.json"))

        c = results["counts"]
        pm = results.get("metrics", {}).get("pooled", {})
        rm = results.get("metrics", {}).get("regimes", {})
        max_ga = max((v["gain_adj"] for v in rm.values()), default=0.0)
        max_l = max((v["light"] for v in rm.values()), default=0.0)
        max_m = max((v["motion"] for v in rm.values()), default=0.0)
        max_n = max((v["noise"] for v in rm.values()), default=0.0)
        max_s = max((v["spectrum"] for v in rm.values()), default=0.0)
        failed_ids = [x["id"] for x in results["cases"] if not x["passed"]]
        print(
            f"[{name:24s}] {elapsed:5.1f}s | reward={reward} | pass={c['pass']:2d}/{c['total']:2d} | "
            f"Pool(G={pm.get('gain', -1):.4f} L={pm.get('light', -1):.4f} M={pm.get('motion', -1):.4f} "
            f"N={pm.get('noise', -1):.4f} S={pm.get('spectrum', -1):.4f}) | "
            f"MaxReg(Ga={max_ga:.4f} L={max_l:.4f} M={max_m:.4f} N={max_n:.4f} S={max_s:.4f}) | "
            f"Failed={failed_ids[:6]}{'...' if len(failed_ids) > 6 else ''}",
            flush=True,
        )
        return results
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def main():
    controls = [
        ("ctrl1_nop", "nop"),
        ("ctrl2_standalone_bypass", "bypass"),
        ("ctrl3_decoupled_stateless", "stateless"),
        ("ctrl4_strong_ewma", "ewma"),
        ("ctrl5_strong_no_preempt", "no_preempt"),
        ("ctrl6_strong_unweighted", "unweighted"),
        ("blind_positive_ref", "full"),
    ]
    for name, mode in controls:
        run_control(name, mode)


if __name__ == "__main__":
    main()
