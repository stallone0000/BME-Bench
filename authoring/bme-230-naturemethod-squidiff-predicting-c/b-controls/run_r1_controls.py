"""Run 7 independent wrong controls (including strong baselines and archived R0 winner) through frozen tests/test.sh."""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path("/data/shared/benchmarks/bme-bench")
TASK_ID = "bme-230-naturemethod-squidiff-predicting-c"
TASK_DIR = ROOT / "tasks" / TASK_ID
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
AUTH_DIR = ROOT / "authoring" / TASK_ID
OUT_DIR = AUTH_DIR / "b-controls" / "results_r1"
IMAGE_TAG = f"bmebench-b-{TASK_ID}:verify"


def patch_method(src: str, marker: str, body: str) -> str:
    assert src.count(marker) == 1, f"Marker not found uniquely: {marker}"
    return src.replace(marker, body)


EXACT_TRAJ_BODY = '''        z0 = self(start)
        z1 = self(finish)
        w = th.linspace(0.0, 1.0, levels, dtype=th.float32, device=start.device)[None, :, None]
        return (z0[:, None, :] * (1.0 - w) + z1[:, None, :] * w).to(dtype=th.float32)'''

EXACT_ATLAS_BODY = '''        B = start.shape[0]
        levels = codes.shape[1]
        wrapped = lambda x, t, **kw: model(x, t * 40, **kw)
        x = start.clone()
        for j in range(12):
            tj = th.full((B,), j, dtype=th.int64, device=x.device)
            x = self.ddim_reverse_sample(
                wrapped, x, tj, clip_denoised=False, model_kwargs={"z_mod": codes[:, 0]}
            )["sample"]
        xb = x[:, None, :].expand(B, levels, 24).reshape(B * levels, 24).clone()
        cb = codes.reshape(B * levels, 60)
        for j in range(12, -1, -1):
            tj = th.full((B * levels,), j, dtype=th.int64, device=xb.device)
            xb = self.ddim_sample(
                wrapped, xb, tj, clip_denoised=False, model_kwargs={"z_mod": cb}, eta=0.0
            )["sample"]
        return xb.reshape(B, levels, 24).to(dtype=th.float32)'''

BYPASS_TRAJ_BODY = '''        B = start.shape[0]
        return th.zeros((B, levels, 60), dtype=th.float32)'''

BYPASS_ATLAS_BODY = '''        B = start.shape[0]
        levels = codes.shape[1]
        return start[:, None, :].expand(B, levels, 24).clamp(min=0.0).contiguous().to(dtype=th.float32)'''

BYPASS_RESOLVE_BODY = '''        y = batch["y"]
        N, T, _ = y.shape
        cell = np.full((N, T, 3, 11, 2), 1.0 / 22.0, dtype=np.float64)
        cap = np.full((N, T, 3), 1.0 / 3.0, dtype=np.float64)
        return cell, cap'''

DECOUPLED_NAIVE_RESOLVE_BODY = '''        from scipy.special import gammaln
        y = batch["y"]
        N, T, K = y.shape
        prior = batch["prior"]
        initial = batch["initial"]
        step = batch["step"]
        switch = batch["switch"]
        mix = batch["mix"]
        panel = batch["panel"]
        gain = batch["gain"]
        background = batch["background"]
        meter = batch["meter"]
        abund = np.expm1(profiles)
        cell = np.zeros((N, T, 3, 11, 2), dtype=np.float64)
        cap = np.zeros((N, T, 3), dtype=np.float64)
        for n in range(N):
            cur_c = [prior[n, c].copy() for c in range(3)]
            cur_m = initial.copy()
            for t in range(T):
                cur_m = cur_m @ switch[t]
                g = panel[t]
                yk = y[n, t].astype(np.float64)
                # Forward-only independent lineage updates ignoring pulse, accept, Z(s), handover bijection!
                ea = [cur_c[c].reshape(11, 2).sum(axis=1) @ abund[n, c, :, :][:, g] for c in range(3)]
                ll_j = np.zeros(3)
                for j in range(3):
                    mu = background[t] + gain[t] * (mix[t, j, 0]*ea[0] + mix[t, j, 1]*ea[1] + mix[t, j, 2]*ea[2])
                    ll_j[j] = np.sum(yk * np.log(np.maximum(1e-12, mu)) - mu - gammaln(yk + 1.0))
                ll_j -= ll_j.max()
                cur_m = cur_m * np.exp(ll_j)
                cur_m /= np.maximum(1e-300, cur_m.sum())
                cap[n, t] = cur_m
                for c in range(3):
                    pred = cur_c[c] @ step[t, c]
                    ll_p = np.zeros(11)
                    ac = abund[n, c, :, :][:, g]
                    for j in range(3):
                        base = background[t] + gain[t] * sum(mix[t, j, o] * ea[o] for o in range(3) if o != c)
                        mu = base[None, :] + gain[t][None, :] * mix[t, j, c] * ac
                        ll_p += cur_m[j] * np.sum(yk[None, :] * np.log(np.maximum(1e-12, mu)) - mu - gammaln(yk[None, :] + 1.0), axis=-1)
                    ll_p -= ll_p.max()
                    ep = np.exp(ll_p)
                    w = pred.reshape(11, 2) * ep[:, None]
                    w /= np.maximum(1e-300, w.sum())
                    cur_c[c] = w.ravel()
                    cell[n, t, c] = w
            # Naive post-hoc activity scaling to satisfy final meter only
            for t in range(T):
                if meter[n, t] >= 0:
                    prev_t = -1
                    for u in range(t - 1, -1, -1):
                        if meter[n, u] >= 0:
                            prev_t = u
                            break
                    target = float(meter[n, t] - (meter[n, prev_t] if prev_t >= 0 else 0))
                    seg = cell[n, prev_t + 1 : t + 1]  # (L, 3, 11, 2)
                    act_sum = float(seg[..., 1].sum())
                    if target == 0.0:
                        seg[..., 0] += seg[..., 1]
                        seg[..., 1] = 0.0
                    elif act_sum > 1e-12:
                        # Clamp per-(u,c) activity prob to [0, 1] via bisection on odds multiplier
                        a_uc = seg[..., 1].sum(axis=-1)
                        lo, hi = 1e-9, 1e9
                        for _ in range(60):
                            mid = np.sqrt(lo * hi)
                            a_new = (a_uc * mid) / (1.0 - a_uc + a_uc * mid)
                            if a_new.sum() < target:
                                lo = mid
                            else:
                                hi = mid
                        mid = np.sqrt(lo * hi)
                        a_new = (a_uc * mid) / (1.0 - a_uc + a_uc * mid)
                        for u in range(seg.shape[0]):
                            for c in range(3):
                                s1 = seg[u, c, :, 1].sum()
                                s0 = seg[u, c, :, 0].sum()
                                an = a_new[u, c]
                                seg[u, c, :, 1] = seg[u, c, :, 1] / s1 * an if s1 > 1e-15 else an / 11.0
                                seg[u, c, :, 0] = seg[u, c, :, 0] / s0 * (1.0 - an) if s0 > 1e-15 else (1.0 - an) / 11.0
        return cell, cap'''

STRONG_MEANFIELD_RESOLVE_BODY = '''        from scipy.special import gammaln
        B_BITS = np.array([[(b >> 2) & 1, (b >> 1) & 1, b & 1] for b in range(8)], dtype=np.int64)
        B_SUM = B_BITS.sum(axis=1)

        def permanent_marginals_log(log_M, valid_mask):
            N = log_M.shape[0]
            row_cols = [np.flatnonzero(valid_mask[n]) for n in range(N)]
            dp_fwd = [dict() for _ in range(N + 1)]
            dp_fwd[0][0] = 0.0
            for n in range(N):
                cur, nxt, cols = dp_fwd[n], dp_fwd[n + 1], row_cols[n]
                for mask, lval in cur.items():
                    for q in cols:
                        bit = 1 << int(q)
                        if not (mask & bit):
                            nmask = mask | bit
                            cand = lval + float(log_M[n, q])
                            nxt[nmask] = float(np.logaddexp(nxt[nmask], cand)) if nmask in nxt else cand
            full = (1 << N) - 1
            log_total = dp_fwd[N][full]
            dp_bwd = [dict() for _ in range(N + 1)]
            dp_bwd[N][0] = 0.0
            for n in range(N - 1, -1, -1):
                cur, prv, cols = dp_bwd[n + 1], dp_bwd[n], row_cols[n]
                for mask, lval in cur.items():
                    for q in cols:
                        bit = 1 << int(q)
                        if not (mask & bit):
                            nmask = mask | bit
                            cand = lval + float(log_M[n, q])
                            prv[nmask] = float(np.logaddexp(prv[nmask], cand)) if nmask in prv else cand
            log_W = np.full((N, N), -np.inf, dtype=np.float64)
            for n in range(N):
                cols = row_cols[n]
                for mask, lf in dp_fwd[n].items():
                    rem_base = full ^ mask
                    for q in cols:
                        bit = 1 << int(q)
                        if rem_base & bit:
                            lb = dp_bwd[n + 1].get(rem_base ^ bit, -np.inf)
                            if np.isfinite(lb):
                                cand = lf + float(log_M[n, q]) + lb
                                log_W[n, q] = float(np.logaddexp(log_W[n, q], cand))
            return np.exp(log_W - log_total)

        y = batch["y"]
        N, T, K = y.shape
        accept = batch["accept"]
        R = accept.shape[1]
        Q = R - 1
        prior = batch["prior"]
        initial = batch["initial"]
        step = batch["step"]
        switch = batch["switch"]
        mix = batch["mix"]
        panel = batch["panel"]
        gain = batch["gain"]
        background = batch["background"]
        meter = batch["meter"]
        signal = batch["signal"]
        pulse = batch["pulse"]
        window = batch["window"]
        routing = batch["routing"]

        abund = np.expm1(profiles)
        has_handover = bool(np.any(window == 1))
        valid_mask = routing > 0.0

        def solve_well_q(n, q):
            q_c = np.zeros((T + 1, 3, 22), dtype=np.float64)
            q_c[0] = prior[n]
            for t in range(T):
                for c in range(3):
                    q_c[t + 1, c] = q_c[t, c] @ step[t, c]
            q_cap = np.full((T, 3), 1.0 / 3.0)
            q_act = np.full((T, 3, 2), 0.5)
            log_ev = 0.0

            for _ in range(5):
                S = R * 3 * 8
                ly_j = np.zeros((T, 3), dtype=np.float64)
                for t in range(T):
                    g = panel[t]
                    ea = [q_c[t + 1, c].reshape(11, 2).sum(axis=1) @ abund[n, c, :, :][:, g] for c in range(3)]
                    yk = y[n, t].astype(np.float64)
                    for j in range(3):
                        mu = background[t] + gain[t] * (mix[t, j, 0] * ea[0] + mix[t, j, 1] * ea[1] + mix[t, j, 2] * ea[2])
                        ly_j[t, j] = float(np.sum(yk * np.log(np.maximum(1e-12, mu)) - mu - gammaln(yk + 1.0)))

                alphas = np.zeros((T, R, 3, 8), dtype=np.float64)
                scales = np.zeros(T, dtype=np.float64)
                a_prev = np.zeros((R, 3, 8), dtype=np.float64)
                p_v0 = [prior[n, c].reshape(11, 2).sum(axis=0) for c in range(3)]
                for b in range(8):
                    v0, v1, v2 = B_BITS[b]
                    a_prev[0, :, b] = initial * p_v0[0][v0] * p_v0[1][v1] * p_v0[2][v2]

                trans_mats = []
                for t in range(T):
                    p_obs = pulse[q, t] if window[t] == 1 else pulse[n, t]
                    sig = signal[t]
                    lp = (
                        p_obs[0] * np.log(sig[..., 0]) - sig[..., 0] - gammaln(p_obs[0] + 1.0)
                        + p_obs[1] * np.log(sig[..., 1]) - sig[..., 1] - gammaln(p_obs[1] + 1.0)
                    )
                    lp_max = float(lp.max())
                    Lp = np.exp(lp - lp_max)

                    pv = np.zeros((3, 2, 2), dtype=np.float64)
                    for c in range(3):
                        sv = step[t, c].reshape(22, 11, 2).sum(axis=1)
                        for vo in range(2):
                            w = q_c[t, c, vo::2]
                            ws = w.sum()
                            pv[c, vo] = (w / ws) @ sv[vo::2] if ws > 1e-15 else sv[vo::2].mean(axis=0)

                    M = np.zeros((R, 3, 8, R, 3, 8), dtype=np.float64)
                    ly_max = float(ly_j[t].max())
                    ey = np.exp(ly_j[t] - ly_max)
                    for bp in range(8):
                        vp = B_BITS[bp]
                        p_bn = np.array([
                            pv[0, vp[0], B_BITS[bn, 0]] * pv[1, vp[1], B_BITS[bn, 1]] * pv[2, vp[2], B_BITS[bn, 2]]
                            for bn in range(8)
                        ])
                        for r in range(R):
                            for m in range(3):
                                h = int(vp[m])
                                F = np.zeros(8)
                                for bn in range(8):
                                    if r + B_SUM[bn] <= Q:
                                        F[bn] = accept[t, r, m, bn] * p_bn[bn]
                                Z = F.sum()
                                if Z <= 0:
                                    continue
                                F /= Z
                                for bn in range(8):
                                    rn = r + int(B_SUM[bn])
                                    if rn > Q or (meter[n, t] >= 0 and rn != meter[n, t]):
                                        continue
                                    for j in range(3):
                                        M[r, m, bp, rn, j, bn] = switch[t, m, j] * F[bn] * Lp[r, m, j, h, bn] * ey[j]
                    Mf = M.reshape(S, S)
                    trans_mats.append(Mf)
                    cur = a_prev.ravel() @ Mf
                    sc = float(cur.sum())
                    if sc <= 0:
                        return -np.inf, None, None
                    cur /= sc
                    scales[t] = np.log(sc) + lp_max + ly_max
                    alphas[t] = cur.reshape(R, 3, 8)
                    a_prev = alphas[t]

                betas = np.ones((T, R, 3, 8), dtype=np.float64)
                cur_b = np.ones(S, dtype=np.float64)
                for t in range(T - 1, 0, -1):
                    cur_b = trans_mats[t] @ cur_b
                    mx = cur_b.max()
                    if mx > 0:
                        cur_b /= mx
                    betas[t - 1] = cur_b.reshape(R, 3, 8)

                log_ev = float(scales.sum())
                for t in range(T):
                    g = alphas[t] * betas[t]
                    g /= g.sum()
                    q_cap[t] = g.sum(axis=(0, 2))
                    gb = g.sum(axis=(0, 1))
                    for c in range(3):
                        q_act[t, c, 1] = float(np.sum(gb * B_BITS[:, c]))
                        q_act[t, c, 0] = 1.0 - q_act[t, c, 1]

                for c in range(3):
                    a_lin = np.zeros((T + 1, 22), dtype=np.float64)
                    a_lin[0] = prior[n, c]
                    E_lin = np.ones((T, 22), dtype=np.float64)
                    for t in range(T):
                        g = panel[t]
                        yk = y[n, t].astype(np.float64)
                        ea_other = {o: q_c[t + 1, o].reshape(11, 2).sum(axis=1) @ abund[n, o, :, :][:, g] for o in range(3) if o != c}
                        ac = abund[n, c, :, :][:, g]
                        ll_p = np.zeros(11, dtype=np.float64)
                        for j in range(3):
                            if q_cap[t, j] < 1e-12:
                                continue
                            base = background[t] + gain[t] * sum(mix[t, j, o] * ea_other[o] for o in ea_other)
                            mu = base[None, :] + gain[t][None, :] * mix[t, j, c] * ac
                            ll_p += q_cap[t, j] * np.sum(yk[None, :] * np.log(np.maximum(1e-12, mu)) - mu - gammaln(yk[None, :] + 1.0), axis=-1)
                        ll_p -= ll_p.max()
                        ep = np.exp(ll_p)
                        for v in range(2):
                            E_lin[t, v::2] = ep * np.maximum(1e-9, q_act[t, c, v])
                        cur = (a_lin[t] @ step[t, c]) * E_lin[t]
                        cur /= np.maximum(1e-300, cur.sum())
                        a_lin[t + 1] = cur
                    b_lin = np.ones((T + 1, 22), dtype=np.float64)
                    for t in range(T - 1, -1, -1):
                        cur = step[t, c] @ (E_lin[t] * b_lin[t + 1])
                        mx = cur.max()
                        if mx > 0:
                            cur /= mx
                        b_lin[t] = cur
                    for t in range(T + 1):
                        g = a_lin[t] * b_lin[t]
                        gs = g.sum()
                        if gs > 0:
                            q_c[t, c] = g / gs
                    for t in range(T):
                        pv = q_c[t + 1, c].reshape(11, 2)
                        for v in range(2):
                            s = pv[:, v].sum()
                            pv[:, v] = pv[:, v] / s * q_act[t, c, v] if s > 1e-15 else q_act[t, c, v] / 11.0
                        q_c[t + 1, c] = pv.ravel()

            return log_ev, q_c[1:].reshape(T, 3, 11, 2), q_cap.copy()

        cell = np.zeros((N, T, 3, 11, 2), dtype=np.float64)
        capture = np.zeros((N, T, 3), dtype=np.float64)
        if not has_handover:
            for n in range(N):
                _, c_n, cap_n = solve_well_q(n, n)
                cell[n], capture[n] = c_n, cap_n
            return cell, capture

        log_L = np.full((N, N), -np.inf)
        cache = {}
        for n in range(N):
            for q in np.flatnonzero(valid_mask[n]):
                le, cn, capn = solve_well_q(n, int(q))
                log_L[n, q] = le
                cache[(n, int(q))] = (cn, capn)
        valid_M = valid_mask & np.isfinite(log_L)
        log_M = np.full((N, N), -np.inf)
        log_M[valid_M] = np.log(routing[valid_M]) + log_L[valid_M]
        W = permanent_marginals_log(log_M, valid_M)
        for n in range(N):
            for q in np.flatnonzero(valid_M[n]):
                w = W[n, q]
                if w > 0:
                    cn, capn = cache[(n, int(q))]
                    cell[n] += w * cn
                    capture[n] += w * capn
        cell = np.clip(cell, 0.0, 1.0)
        capture = np.clip(capture, 0.0, 1.0)
        return cell, capture'''


def make_exact_hmm_approx_bijection_body(assign_mode: str) -> str:
    return f'''        from scipy.special import gammaln
        from scipy.optimize import linear_sum_assignment
        B_BITS = np.array([[(b >> 2) & 1, (b >> 1) & 1, b & 1] for b in range(8)], dtype=np.int64)
        B_SUM = B_BITS.sum(axis=1)

        def compute_inv_Z(step, accept, Q):
            T, R, _, _ = accept.shape
            step_v = step.reshape(T, 3, 22, 11, 2).sum(axis=3)
            inv_Z = np.zeros((T, R, 3, 22, 22, 22), dtype=np.float64)
            for t in range(T):
                sv0, sv1, sv2 = step_v[t, 0], step_v[t, 1], step_v[t, 2]
                acc = accept[t].copy()
                for b in range(8):
                    db = int(B_SUM[b])
                    for r in range(R):
                        if r + db > Q:
                            acc[r, :, b] = 0.0
                Z = np.einsum("rmijk,ai,bj,ck->rmabc", acc.reshape(R, 3, 2, 2, 2), sv0, sv1, sv2, optimize=True)
                with np.errstate(divide="ignore", invalid="ignore"):
                    inv_Z[t] = np.where(Z > 0.0, 1.0 / Z, 0.0)
            return inv_Z

        def fwd_step(alpha_prev, inv_Z_t, step_t, W_t, Ly_t, Q, meter_val):
            R = alpha_prev.shape[0]
            r_idx = np.flatnonzero(alpha_prev.reshape(R, -1).max(axis=1) > 0.0)
            if len(r_idx) == 0:
                return np.zeros_like(alpha_prev), -np.inf
            A = alpha_prev[r_idx] * inv_Z_t[r_idx]
            Ra = len(r_idx)
            A_next = np.zeros((R, 3, 8, 1331), dtype=np.float64)
            s0, s1, s2 = step_t[0], step_t[1], step_t[2]
            for m in range(3):
                for h in range(2):
                    if m == 0:
                        tmp = np.matmul(A[:, 0, h::2, :, :], s2)
                        tmp = np.einsum("raib,ic->racb", tmp, s1)
                        tmp = np.tensordot(tmp, s0[h::2], axes=([1], [0])).transpose(0, 3, 1, 2)
                    elif m == 1:
                        tmp = np.matmul(A[:, 1, :, h::2, :], s2)
                        tmp = np.einsum("rjbk,ji->ribk", tmp, s0)
                        tmp = np.tensordot(tmp, s1[h::2], axes=([2], [0])).transpose(0, 1, 3, 2)
                    else:
                        tmp = np.einsum("rijk,jl->rilk", A[:, 2, :, :, h::2], s1)
                        tmp = np.einsum("rijk,il->rljk", tmp, s0)
                        tmp = np.matmul(tmp, s2[h::2])
                    tmp = tmp.reshape(Ra, 11, 2, 11, 2, 11, 2).transpose(0, 2, 4, 6, 1, 3, 5).reshape(Ra, 8, 1331)
                    w_mh = W_t[r_idx, m, :, h, :]
                    for b in range(8):
                        db = int(B_SUM[b])
                        for ir, r in enumerate(r_idx):
                            rn = int(r) + db
                            if rn > Q or (meter_val >= 0 and rn != meter_val):
                                continue
                            w_j = w_mh[ir, :, b]
                            if w_j.any():
                                A_next[rn, :, b, :] += w_j[:, None] * tmp[ir, b, :][None, :]
            A_next *= Ly_t.reshape(3, 1331)[None, :, None, :]
            A_out = A_next.reshape(R, 3, 2, 2, 2, 11, 11, 11).transpose(0, 1, 5, 2, 6, 3, 7, 4).reshape(R, 3, 22, 22, 22)
            scale = float(A_out.sum())
            if scale <= 0.0:
                return np.zeros_like(A_out), -np.inf
            return A_out / scale, float(np.log(scale))

        def bwd_step(beta_next, inv_Z_t, step_t, W_t, Ly_t, Q, meter_val):
            R = beta_next.shape[0]
            G = beta_next.reshape(R, 3, 11, 2, 11, 2, 11, 2).transpose(0, 1, 3, 5, 7, 2, 4, 6).reshape(R, 3, 8, 1331)
            G = G * Ly_t.reshape(3, 1331)[None, :, None, :]
            beta_prev = np.zeros((R, 3, 22, 22, 22), dtype=np.float64)
            s0T, s1T, s2T = step_t[0].T, step_t[1].T, step_t[2].T
            for m in range(3):
                for h in range(2):
                    U = np.zeros((R, 8, 1331), dtype=np.float64)
                    active_r = []
                    for r in range(R):
                        any_b = False
                        for b in range(8):
                            rn = r + int(B_SUM[b])
                            if rn > Q or (meter_val >= 0 and rn != meter_val):
                                continue
                            w_j = W_t[r, m, :, h, b]
                            if w_j.any():
                                U[r, b, :] = w_j @ G[rn, :, b, :]
                                any_b = True
                        if any_b:
                            active_r.append(r)
                    if not active_r:
                        continue
                    r_idx = np.array(active_r, dtype=np.int64)
                    Ra = len(r_idx)
                    U_sub = U[r_idx].reshape(Ra, 2, 2, 2, 11, 11, 11).transpose(0, 4, 1, 5, 2, 6, 3).reshape(Ra, 22, 22, 22)
                    if m == 0:
                        tmp = np.tensordot(U_sub, s0T[:, h::2], axes=([1], [0])).transpose(0, 3, 1, 2)
                        tmp = np.matmul(tmp, s2T)
                        beta_prev[r_idx, 0, h::2, :, :] = np.einsum("raib,ic->racb", tmp, s1T)
                    elif m == 1:
                        tmp = np.tensordot(U_sub, s1T[:, h::2], axes=([2], [0])).transpose(0, 1, 3, 2)
                        tmp = np.matmul(tmp, s2T)
                        beta_prev[r_idx, 1, :, h::2, :] = np.einsum("rjbk,ji->ribk", tmp, s0T)
                    else:
                        tmp = np.matmul(U_sub, s2T[:, h::2])
                        tmp = np.einsum("rijk,jl->rilk", tmp, s1T)
                        beta_prev[r_idx, 2, :, :, h::2] = np.einsum("rijk,il->rljk", tmp, s0T)
            beta_prev *= inv_Z_t
            scale = float(beta_prev.max())
            if scale > 0.0:
                beta_prev /= scale
            return beta_prev

        y = batch["y"]
        N, T, K = y.shape
        accept = batch["accept"]
        R = accept.shape[1]
        Q = R - 1
        prior, initial, step, switch = batch["prior"], batch["initial"], batch["step"], batch["switch"]
        mix, panel, gain, background = batch["mix"], batch["panel"], batch["gain"], batch["background"]
        meter, signal, pulse, window, routing = batch["meter"], batch["signal"], batch["pulse"], batch["window"], batch["routing"]

        inv_Z = compute_inv_Z(step, accept, Q)
        abund = np.expm1(profiles)
        Ly_arr = np.empty((N, T, 3, 11, 11, 11), dtype=np.float64)
        Ly_shift = np.empty((N, T), dtype=np.float64)
        for n in range(N):
            for t in range(T):
                g = panel[t]
                a0, a1, a2 = abund[n, 0, :, :][:, g], abund[n, 1, :, :][:, g], abund[n, 2, :, :][:, g]
                ll = np.empty((3, 11, 11, 11), dtype=np.float64)
                yk, gk, bk = y[n, t].astype(np.float64), gain[t], background[t]
                for j in range(3):
                    mu = bk[None, None, None, :] + gk[None, None, None, :] * (
                        (mix[t, j, 0] * a0)[:, None, None, :] + (mix[t, j, 1] * a1)[None, :, None, :] + (mix[t, j, 2] * a2)[None, None, :, :]
                    )
                    ll[j] = (yk * np.log(mu) - mu - gammaln(yk + 1.0)).sum(axis=-1)
                mx = float(ll.max())
                Ly_shift[n, t] = mx
                Ly_arr[n, t] = np.exp(ll - mx)

        def make_W(t, p_obs):
            sig = signal[t]
            lp = (
                p_obs[0] * np.log(sig[..., 0]) - sig[..., 0] - gammaln(p_obs[0] + 1.0)
                + p_obs[1] * np.log(sig[..., 1]) - sig[..., 1] - gammaln(p_obs[1] + 1.0)
            )
            mx = float(lp.max())
            return np.exp(lp - mx) * accept[t][:, :, None, None, :] * switch[t][None, :, :, None, None], mx

        w_idx = np.flatnonzero(window == 1)
        has_ho = len(w_idx) > 0
        t0 = int(w_idx[0]) if has_ho else T
        t1 = int(w_idx[-1]) if has_ho else -1
        cell = np.zeros((N, T, 3, 11, 2), dtype=np.float64)
        capture = np.zeros((N, T, 3), dtype=np.float64)
        log_L = np.full((N, N), -np.inf, dtype=np.float64)
        valid_mask = routing > 0.0
        cache = []

        for n in range(N):
            alpha0 = np.zeros((R, 3, 22, 22, 22), dtype=np.float64)
            p_init = prior[n, 0][:, None, None] * prior[n, 1][None, :, None] * prior[n, 2][None, None, :]
            alpha0[0] = initial[:, None, None, None] * p_init[None, :, :, :]
            alphas_pre = [None] * t0
            log_pre = 0.0
            cur_a = alpha0
            for t in range(t0):
                Wt, ws = make_W(t, pulse[n, t])
                cur_a, sc = fwd_step(cur_a, inv_Z[t], step[t], Wt, Ly_arr[n, t], Q, int(meter[n, t]))
                alphas_pre[t] = cur_a
                log_pre += sc + ws + Ly_shift[n, t]
            a_bh = cur_a
            betas_post = {{T - 1: np.ones((R, 3, 22, 22, 22), dtype=np.float64)}}
            cur_b = betas_post[T - 1]
            for t in range(T - 1, t1, -1):
                if t == 0:
                    break
                Wt, _ = make_W(t, pulse[n, t])
                cur_b = bwd_step(cur_b, inv_Z[t], step[t], Wt, Ly_arr[n, t], Q, int(meter[n, t]))
                betas_post[t - 1] = cur_b
            if not has_ho:
                for t in range(T):
                    g = alphas_pre[t] * betas_post[t]
                    g /= g.sum()
                    capture[n, t] = g.sum(axis=(0, 2, 3, 4))
                    cell[n, t, 0] = g.sum(axis=(0, 1, 3, 4)).reshape(11, 2)
                    cell[n, t, 1] = g.sum(axis=(0, 1, 2, 4)).reshape(11, 2)
                    cell[n, t, 2] = g.sum(axis=(0, 1, 2, 3)).reshape(11, 2)
                cache.append(None)
                continue
            q_data = {{}}
            for q in np.flatnonzero(valid_mask[n]):
                a_ho, W_ho = [None] * (t1 - t0 + 1), []
                log_ho, cur = 0.0, a_bh
                for t in range(t0, t1 + 1):
                    Wt, ws = make_W(t, pulse[q, t])
                    W_ho.append(Wt)
                    cur, sc = fwd_step(cur, inv_Z[t], step[t], Wt, Ly_arr[n, t], Q, int(meter[n, t]))
                    a_ho[t - t0] = cur
                    log_ho += sc + ws + Ly_shift[n, t]
                z_end = float(np.sum(a_ho[-1] * betas_post[t1]))
                if z_end <= 0.0:
                    continue
                log_L[n, q] = log_pre + log_ho + np.log(z_end)
                b_ho = [None] * (t1 - t0 + 1)
                b_ho[-1] = betas_post[t1]
                cur_b = betas_post[t1]
                for idx in range(t1 - t0, 0, -1):
                    t = t0 + idx
                    cur_b = bwd_step(cur_b, inv_Z[t], step[t], W_ho[idx], Ly_arr[n, t], Q, int(meter[n, t]))
                    b_ho[idx - 1] = cur_b
                b_bh = None
                if t0 > 0:
                    b_bh = bwd_step(b_ho[0], inv_Z[t0], step[t0], W_ho[0], Ly_arr[n, t0], Q, int(meter[n, t0]))
                    zb = float(np.sum(a_bh * b_bh))
                    if zb > 0.0:
                        b_bh = b_bh / zb
                c_ho = np.zeros((t1 - t0 + 1, 3, 11, 2), dtype=np.float64)
                cap_ho = np.zeros((t1 - t0 + 1, 3), dtype=np.float64)
                for idx in range(t1 - t0 + 1):
                    g = a_ho[idx] * b_ho[idx]
                    g /= g.sum()
                    cap_ho[idx] = g.sum(axis=(0, 2, 3, 4))
                    c_ho[idx, 0] = g.sum(axis=(0, 1, 3, 4)).reshape(11, 2)
                    c_ho[idx, 1] = g.sum(axis=(0, 1, 2, 4)).reshape(11, 2)
                    c_ho[idx, 2] = g.sum(axis=(0, 1, 2, 3)).reshape(11, 2)
                q_data[int(q)] = (c_ho, cap_ho, a_ho[-1] / z_end, b_bh)
            cache.append((alphas_pre, betas_post, q_data))

        if has_ho:
            valid_M = valid_mask & np.isfinite(log_L)
            log_M = np.full((N, N), -np.inf, dtype=np.float64)
            log_M[valid_M] = np.log(routing[valid_M]) + log_L[valid_M]
            if "{assign_mode}" == "map":
                cost = np.where(valid_M, -log_M, 1e12)
                ri, ci = linear_sum_assignment(cost)
                W = np.zeros((N, N), dtype=np.float64)
                W[ri, ci] = 1.0
            else:
                M = np.zeros((N, N), dtype=np.float64)
                for n in range(N):
                    cols = np.flatnonzero(valid_M[n])
                    M[n, cols] = np.exp(np.clip(log_M[n, cols] - np.max(log_M[n, cols]), -500, 0))
                for _ in range(60):
                    M = np.where(M.sum(axis=1, keepdims=True) > 0, M / np.maximum(M.sum(axis=1, keepdims=True), 1e-300), 0.0)
                    M = np.where(M.sum(axis=0, keepdims=True) > 0, M / np.maximum(M.sum(axis=0, keepdims=True), 1e-300), 0.0)
                W = M / np.maximum(M.sum(axis=1, keepdims=True), 1e-300)

            for n in range(N):
                alphas_pre, betas_post, q_data = cache[n]
                for q, (c_ho, cap_ho, _, _) in q_data.items():
                    w = W[n, q]
                    if w > 0.0:
                        cell[n, t0 : t1 + 1] += w * c_ho
                        capture[n, t0 : t1 + 1] += w * cap_ho
                if t0 > 0:
                    b_mix = sum(W[n, q] * b_bh for q, (_, _, _, b_bh) in q_data.items() if W[n, q] > 0.0)
                    cur_b = b_mix
                    for t in range(t0 - 1, -1, -1):
                        g = alphas_pre[t] * cur_b
                        g /= g.sum()
                        capture[n, t] = g.sum(axis=(0, 2, 3, 4))
                        cell[n, t, 0] = g.sum(axis=(0, 1, 3, 4)).reshape(11, 2)
                        cell[n, t, 1] = g.sum(axis=(0, 1, 2, 4)).reshape(11, 2)
                        cell[n, t, 2] = g.sum(axis=(0, 1, 2, 3)).reshape(11, 2)
                        if t > 0:
                            Wt, _ = make_W(t, pulse[n, t])
                            cur_b = bwd_step(cur_b, inv_Z[t], step[t], Wt, Ly_arr[n, t], Q, int(meter[n, t]))
                if t1 < T - 1:
                    a_mix = sum(W[n, q] * a_end for q, (_, _, a_end, _) in q_data.items() if W[n, q] > 0.0)
                    cur_a = a_mix
                    for t in range(t1 + 1, T):
                        Wt, _ = make_W(t, pulse[n, t])
                        cur_a, _ = fwd_step(cur_a, inv_Z[t], step[t], Wt, Ly_arr[n, t], Q, int(meter[n, t]))
                        g = cur_a * betas_post[t]
                        g /= g.sum()
                        capture[n, t] = g.sum(axis=(0, 2, 3, 4))
                        cell[n, t, 0] = g.sum(axis=(0, 1, 3, 4)).reshape(11, 2)
                        cell[n, t, 1] = g.sum(axis=(0, 1, 2, 4)).reshape(11, 2)
                        cell[n, t, 2] = g.sum(axis=(0, 1, 2, 3)).reshape(11, 2)
        cell = np.clip(cell, 0.0, 1.0)
        capture = np.clip(capture, 0.0, 1.0)
        return cell, capture'''


def run_control(name: str, net_src: str, diff_src: str):
    res_dir = OUT_DIR / name
    if res_dir.exists():
        shutil.rmtree(res_dir)
    res_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"ctrl_{name}_") as td:
        td_p = Path(td)
        (td_p / "network.py").write_text(net_src, encoding="utf-8")
        (td_p / "diffusion.py").write_text(diff_src, encoding="utf-8")
        cmd = [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{td_p / 'network.py'}:/workspace/network.py:ro",
            "-v", f"{td_p / 'diffusion.py'}:/workspace/diffusion.py:ro",
            "-v", f"{res_dir}:/logs/verifier",
            IMAGE_TAG,
            "bash", "/tests/test.sh",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        reward = (res_dir / "reward.txt").read_text().strip()
        results = json.loads((res_dir / "results.json").read_text())
        counts = results["counts"]
        fams_failed = [k for k, v in results.get("families", {}).items() if not v.get("passed")]
        print(f"{name:32s} reward={reward} pass={counts['pass']}/{counts['total']} failed_families={fams_failed}", flush=True)
        return reward, results


def main():
    print(f"Building {IMAGE_TAG} ...", flush=True)
    subprocess.run(["docker", "build", "-t", IMAGE_TAG, str(ENV_DIR)], check=True)

    orig_net = (ENV_DIR / "network.py").read_text(encoding="utf-8")
    orig_diff = (ENV_DIR / "diffusion.py").read_text(encoding="utf-8")

    m_traj = '        """Return semantic coordinates for all phase levels."""\n        raise NotImplementedError'
    m_atlas = '        """Reconstruct a nonnegative profile at every phase."""\n        raise NotImplementedError'
    m_res = '        """Infer time-dependent cell and capture marginals."""\n        raise NotImplementedError'

    r0_dir = AUTH_DIR / "a-controls" / "r0_winner"
    controls = [
        ("ctrl1_nop", orig_net, orig_diff),
        (
            "ctrl2_standalone_bypass",
            patch_method(orig_net, m_traj, BYPASS_TRAJ_BODY),
            patch_method(patch_method(orig_diff, m_atlas, BYPASS_ATLAS_BODY), m_res, BYPASS_RESOLVE_BODY),
        ),
        (
            "ctrl3_decoupled_static_naive",
            patch_method(orig_net, m_traj, EXACT_TRAJ_BODY),
            patch_method(patch_method(orig_diff, m_atlas, EXACT_ATLAS_BODY), m_res, DECOUPLED_NAIVE_RESOLVE_BODY),
        ),
        (
            "ctrl4_strong_meanfield",
            patch_method(orig_net, m_traj, EXACT_TRAJ_BODY),
            patch_method(patch_method(orig_diff, m_atlas, EXACT_ATLAS_BODY), m_res, STRONG_MEANFIELD_RESOLVE_BODY),
        ),
        (
            "ctrl5_strong_exact_hmm_map",
            patch_method(orig_net, m_traj, EXACT_TRAJ_BODY),
            patch_method(patch_method(orig_diff, m_atlas, EXACT_ATLAS_BODY), m_res, make_exact_hmm_approx_bijection_body("map")),
        ),
        (
            "ctrl6_strong_exact_hmm_sinkhorn",
            patch_method(orig_net, m_traj, EXACT_TRAJ_BODY),
            patch_method(patch_method(orig_diff, m_atlas, EXACT_ATLAS_BODY), m_res, make_exact_hmm_approx_bijection_body("sinkhorn")),
        ),
        (
            "ctrl7_round0_winner",
            (r0_dir / "network.py").read_text(encoding="utf-8"),
            (r0_dir / "diffusion.py").read_text(encoding="utf-8"),
        ),
    ]

    summary = {}
    for name, nsrc, dsrc in controls:
        rew, res = run_control(name, nsrc, dsrc)
        summary[name] = {
            "reward": float(rew),
            "counts": res["counts"],
            "failed_families": [k for k, v in res.get("families", {}).items() if not v.get("passed")],
            "pooled_ratios": res.get("summary", {}).get("pooled_ratios"),
        }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    all_zero = all(v["reward"] == 0.0 for v in summary.values())
    print("\nALL WRONG CONTROLS SCORED 0.0:", all_zero, flush=True)


if __name__ == "__main__":
    main()
