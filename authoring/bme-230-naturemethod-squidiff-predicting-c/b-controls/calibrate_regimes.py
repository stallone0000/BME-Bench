import time
import numpy as np
import torch as th
import sys

sys.path.insert(0, "/env")
from engine import load


def compute_ref_atlas(model, clock, start_np, finish_np):
    with th.no_grad():
        N = start_np.shape[0]
        start = th.from_numpy(start_np.astype(np.float32)).reshape(3 * N, 24)
        finish = th.from_numpy(finish_np.astype(np.float32)).reshape(3 * N, 24)
        z0 = model.encoder(start)
        z1 = model.encoder(finish)
        w = th.linspace(0.0, 1.0, 11, dtype=th.float32)
        codes = z0[:, None, :] * (1.0 - w[None, :, None]) + z1[:, None, :] * w[None, :, None]

        def wrapped(x, t, **kw):
            return model(x, (t * 40).to(th.int64), **kw)

        x = start.clone()
        for j in range(12):
            tj = th.full((3 * N,), j, dtype=th.int64)
            x = clock.ddim_reverse_sample(
                wrapped, x, tj, model_kwargs={"z_mod": codes[:, 0, :]}, eta=0.0
            )["sample"]
        x_all = x[:, None, :].expand(3 * N, 11, 24).reshape(3 * N * 11, 24).clone()
        z_all = codes.reshape(3 * N * 11, 60)
        for j in range(12, -1, -1):
            tj = th.full((3 * N * 11,), j, dtype=th.int64)
            x_all = clock.ddim_sample(
                wrapped, x_all, tj, model_kwargs={"z_mod": z_all}, eta=0.0
            )["sample"]
        return x_all.reshape(N, 3, 11, 24).numpy().astype(np.float64)


def make_step_matrix(
    p_adv_active=(0.06, 0.44, 0.50),
    p_adv_quiescent=(0.90, 0.09, 0.01),
    p_back_quiescent=0.0,
    v_persist=(0.895, 0.895),
    non_absorbing_end=False,
):
    M = np.zeros((22, 22), dtype=np.float64)
    for p in range(11):
        for v in (0, 1):
            row = 2 * p + v
            p_stay_v = v_persist[v]
            v_probs = [p_stay_v, 1.0 - p_stay_v] if v == 0 else [1.0 - p_stay_v, p_stay_v]

            phase_dist = np.zeros(11, dtype=np.float64)
            if v == 1:
                s0, s1, s2 = p_adv_active
                if p == 10 and non_absorbing_end:
                    phase_dist[10] += 0.65
                    phase_dist[9] += 0.25
                    phase_dist[8] += 0.10
                else:
                    phase_dist[p] += s0
                    phase_dist[min(10, p + 1)] += s1
                    phase_dist[min(10, p + 2)] += s2
            else:
                s0, s1, s2 = p_adv_quiescent
                sb = p_back_quiescent
                rem = 1.0 - sb
                if p == 10 and non_absorbing_end:
                    phase_dist[10] += 0.45
                    phase_dist[9] += 0.35
                    phase_dist[8] += 0.20
                else:
                    phase_dist[max(0, p - 1)] += sb
                    phase_dist[p] += rem * s0
                    phase_dist[min(10, p + 1)] += rem * s1
                    phase_dist[min(10, p + 2)] += rem * s2

            for p2 in range(11):
                if phase_dist[p2] > 0:
                    M[row, 2 * p2 + 0] += phase_dist[p2] * v_probs[0]
                    M[row, 2 * p2 + 1] += phase_dist[p2] * v_probs[1]
            M[row] /= M[row].sum()
    return M


def sample_anchors(rng, N, x_mean, mode="standard"):
    start = np.empty((N, 3, 24), dtype=np.float32)
    finish = np.empty((N, 3, 24), dtype=np.float32)
    for n in range(N):
        base = x_mean + rng.normal(0.0, 0.20, size=24)
        for c in range(3):
            s = base + rng.normal(0.0, 0.22, size=24)
            f = base + rng.normal(0.0, 0.22, size=24)
            up_idx = np.arange(c * 8, c * 8 + 8)
            dn_idx = np.arange(((c + 1) % 3) * 8, ((c + 1) % 3) * 8 + 8)
            shared_up = np.array([0, 4, 8, 12, 16, 20])
            shared_dn = np.array([2, 6, 10, 14, 18, 22])
            if mode == "collinear":
                amp = 1.18
                s[shared_up] -= 0.72 * amp
                f[shared_up] += 0.88 * amp
                s[shared_dn] += 0.72 * amp
                f[shared_dn] -= 0.62 * amp
                s[up_idx] -= 0.48 * amp
                f[up_idx] += 0.58 * amp
                s[dn_idx] += 0.42 * amp
                f[dn_idx] -= 0.38 * amp
            elif mode == "curved":
                amp = 1.32
                s[up_idx] -= 0.82 * amp
                f[up_idx] += 1.02 * amp
                s[dn_idx] += 0.75 * amp
                f[dn_idx] -= 0.70 * amp
                s[shared_up] -= 0.45
                f[shared_up] += 0.55
            else:
                amp = 1.24
                s[up_idx] -= 0.70 * amp
                f[up_idx] += 0.88 * amp
                s[dn_idx] += 0.65 * amp
                f[dn_idx] -= 0.58 * amp
                s[shared_up] -= 0.45
                f[shared_up] += 0.55
                s[shared_dn] += 0.45
                f[shared_dn] -= 0.40
            start[n, c] = np.clip(s, 0.05, 4.7).astype(np.float32)
            finish[n, c] = np.clip(f, 0.05, 4.7).astype(np.float32)
    return start, finish


def simulate_regime(model, clock, x_mean, spec, N=120, T=10):
    rng = np.random.default_rng(spec["seed"])
    start, finish = sample_anchors(rng, N, x_mean, mode=spec.get("anchor_mode", "standard"))
    X = compute_ref_atlas(model, clock, start, finish)

    prior = np.zeros((N, 3, 22), dtype=np.float64)
    p_mode = spec.get("prior_mode", "mid_entry")
    for n in range(N):
        for c in range(3):
            if p_mode == "early_mid":
                ph = np.exp(-0.5 * ((np.arange(11) - 1.2) / 1.5) ** 2)
                vp = np.array([0.48, 0.52])
            elif p_mode == "staggered":
                center = rng.uniform(0.8, 5.2)
                ph = np.exp(-0.5 * ((np.arange(11) - center) / 1.5) ** 2)
                vp = np.array([0.45, 0.55])
            elif p_mode == "high_entry":
                center = rng.uniform(3.5, 7.2)
                ph = np.exp(-0.5 * ((np.arange(11) - center) / 1.6) ** 2)
                vp = np.array([0.48, 0.52])
            else:
                ph = np.exp(-0.5 * ((np.arange(11) - 2.0) / 1.9) ** 2)
                vp = np.array([0.48, 0.52])
            ph /= ph.sum()
            prior[n, c] = np.outer(ph, vp).reshape(22)

    initial = np.array(spec.get("initial", [0.34, 0.33, 0.33]), dtype=np.float64)
    initial /= initial.sum()

    step = spec["step_fn"](T)
    switch = spec["switch_fn"](T)
    mix = spec["mix_fn"](T)
    panel = spec["panel_fn"](T, rng)
    gain = spec["gain_fn"](T, panel.shape[1])
    background = spec["bg_fn"](T, panel.shape[1])

    true_s = np.empty((N, T, 3), dtype=np.int64)
    true_m = np.empty((N, T), dtype=np.int64)
    y = np.empty((N, T, panel.shape[1]), dtype=np.int64)
    A = np.expm1(X)

    for n in range(N):
        sc = np.array([rng.choice(22, p=prior[n, c]) for c in range(3)], dtype=np.int64)
        mc = int(rng.choice(3, p=initial))
        for t in range(T):
            for c in range(3):
                sc[c] = rng.choice(22, p=step[t, c, sc[c]])
            mc = int(rng.choice(3, p=switch[t, mc]))
            true_s[n, t] = sc
            true_m[n, t] = mc
            g = panel[t]
            abund = (
                mix[t, mc, 0] * A[n, 0, sc[0] // 2, g]
                + mix[t, mc, 1] * A[n, 1, sc[1] // 2, g]
                + mix[t, mc, 2] * A[n, 2, sc[2] // 2, g]
            )
            lam = background[t] + gain[t] * abund
            y[n, t] = rng.poisson(lam)

    batch = dict(
        start=start,
        finish=finish,
        prior=prior,
        initial=initial,
        step=step,
        switch=switch,
        mix=mix,
        panel=panel.astype(np.int64),
        gain=gain.astype(np.float64),
        background=background.astype(np.float64),
        y=y.astype(np.int64),
    )
    return batch, X, true_s, true_m


def score_predictions(X, cell, cap, true_s, true_m):
    N, T, _ = true_s.shape
    true_p = true_s // 2
    true_v = true_s % 2

    q = cell.sum(axis=-1)
    pred_expr = np.einsum("ntci,ncig->ntcg", q, X)
    idx_n = np.arange(N)[:, None, None]
    idx_c = np.arange(3)[None, None, :]
    true_expr = X[idx_n, idx_c, true_p, :]
    expr_loss = float(np.mean(np.abs(pred_expr - true_expr)))

    cdf = np.cumsum(q, axis=-1)[..., :10]
    j_grid = np.arange(10)[None, None, None, :]
    ind = (true_p[..., None] <= j_grid).astype(np.float64)
    phase_loss = float(np.mean(np.sum((cdf - ind) ** 2, axis=-1)))

    p_v1 = cell[..., 1].sum(axis=-1)
    act_loss = float(np.mean((p_v1 - true_v) ** 2))

    m_onehot = np.eye(3, dtype=np.float64)[true_m]
    cap_loss = float(np.mean(np.sum((cap - m_onehot) ** 2, axis=-1)))

    p_true = cell[
        np.arange(N)[:, None, None],
        np.arange(T)[None, :, None],
        np.arange(3)[None, None, :],
        true_p,
        true_v,
    ]
    state_loss = float(np.mean(-np.log(np.maximum(1e-9, p_true))))

    return dict(
        expression=expr_loss,
        phase=phase_loss,
        activity=act_loss,
        capture=cap_loss,
        state=state_loss,
    )


def solve_exact(X, batch, forward_only=False):
    A = np.expm1(X)
    prior = batch["prior"]
    initial = batch["initial"]
    step = batch["step"]
    switch = batch["switch"]
    mix = batch["mix"]
    panel = batch["panel"]
    gain = batch["gain"]
    bg = batch["background"]
    y = batch["y"]
    N, T, K = y.shape

    cell = np.empty((N, T, 3, 11, 2), dtype=np.float64)
    cap = np.empty((N, T, 3), dtype=np.float64)

    def fwd_step(a, st, sw):
        a = a @ sw
        a = np.tensordot(a, st[2], axes=([2], [0])).transpose(0, 1, 3, 2)
        a = np.tensordot(a, st[1], axes=([1], [0])).transpose(0, 3, 1, 2)
        a = np.tensordot(st[0].T, a, axes=([1], [0]))
        return a

    def bwd_step(b, st, sw):
        b = b @ sw.T
        b = np.tensordot(b, st[2].T, axes=([2], [0])).transpose(0, 1, 3, 2)
        b = np.tensordot(b, st[1].T, axes=([1], [0])).transpose(0, 3, 1, 2)
        b = np.tensordot(st[0], b, axes=([1], [0]))
        return b

    for n in range(N):
        alphas = np.empty((T, 22, 22, 22, 3), dtype=np.float64)
        likes = np.empty((T, 11, 11, 11, 3), dtype=np.float64)
        for t in range(T):
            g = panel[t]
            a0 = A[n, 0][:, g]
            a1 = A[n, 1][:, g]
            a2 = A[n, 2][:, g]
            ll = np.empty((11, 11, 11, 3), dtype=np.float64)
            yt = y[n, t]
            gt = gain[t]
            bgt = bg[t]
            for m in range(3):
                r0 = (gt * mix[t, m, 0]) * a0
                r1 = (gt * mix[t, m, 1]) * a1
                r2 = (gt * mix[t, m, 2]) * a2
                lam = bgt + r0[:, None, None, :] + r1[None, :, None, :] + r2[None, None, :, :]
                ll[:, :, :, m] = np.sum(yt * np.log(lam) - lam, axis=-1)
            ll -= ll.max()
            L = np.exp(ll)
            likes[t] = L
            if t == 0:
                p0 = prior[n, 0] @ step[0, 0]
                p1 = prior[n, 1] @ step[0, 1]
                p2 = prior[n, 2] @ step[0, 2]
                pm = initial @ switch[0]
                pred = (
                    p0[:, None, None, None]
                    * p1[None, :, None, None]
                    * p2[None, None, :, None]
                    * pm[None, None, None, :]
                )
            else:
                pred = fwd_step(alphas[t - 1], step[t], switch[t])
            cur = (pred.reshape(11, 2, 11, 2, 11, 2, 3) * L[:, None, :, None, :, None, :]).reshape(22, 22, 22, 3)
            s = cur.sum()
            cur = cur / s if s > 0 else np.full_like(cur, 1.0 / cur.size)
            alphas[t] = cur

        if forward_only:
            for t in range(T):
                post = alphas[t]
                cell[n, t, 0] = post.sum(axis=(1, 2, 3)).reshape(11, 2)
                cell[n, t, 1] = post.sum(axis=(0, 2, 3)).reshape(11, 2)
                cell[n, t, 2] = post.sum(axis=(0, 1, 3)).reshape(11, 2)
                cap[n, t] = post.sum(axis=(0, 1, 2))
        else:
            beta = np.ones((22, 22, 22, 3), dtype=np.float64)
            for t in range(T - 1, -1, -1):
                post = alphas[t] * beta
                s = post.sum()
                post = post / s if s > 0 else alphas[t]
                cell[n, t, 0] = post.sum(axis=(1, 2, 3)).reshape(11, 2)
                cell[n, t, 1] = post.sum(axis=(0, 2, 3)).reshape(11, 2)
                cell[n, t, 2] = post.sum(axis=(0, 1, 3)).reshape(11, 2)
                cap[n, t] = post.sum(axis=(0, 1, 2))
                if t > 0:
                    msg = (
                        beta.reshape(11, 2, 11, 2, 11, 2, 3)
                        * likes[t][:, None, :, None, :, None, :]
                    ).reshape(22, 22, 22, 3)
                    beta = bwd_step(msg, step[t], switch[t])
                    bs = beta.sum()
                    beta = beta / bs if bs > 0 else np.ones_like(beta)
    return cell, cap


def hmm_fb_1d(prior0, trans, log_emit):
    T, S = log_emit.shape
    alpha = np.empty((T, S), dtype=np.float64)
    emit = np.exp(log_emit - log_emit.max(axis=1, keepdims=True))
    for t in range(T):
        pred = (prior0 @ trans[0]) if t == 0 else (alpha[t - 1] @ trans[t])
        cur = pred * emit[t]
        s = cur.sum()
        alpha[t] = cur / s if s > 0 else np.full(S, 1.0 / S)
    beta = np.ones(S, dtype=np.float64)
    gamma = np.empty((T, S), dtype=np.float64)
    for t in range(T - 1, -1, -1):
        g = alpha[t] * beta
        s = g.sum()
        gamma[t] = g / s if s > 0 else alpha[t]
        if t > 0:
            beta = trans[t] @ (beta * emit[t])
            bs = beta.sum()
            beta = beta / bs if bs > 0 else np.ones(S)
    return gamma


def solve_mfvi(X, batch, n_iter=20):
    A = np.expm1(X)
    prior = batch["prior"]
    initial = batch["initial"]
    step = batch["step"]
    switch = batch["switch"]
    mix = batch["mix"]
    panel = batch["panel"]
    gain = batch["gain"]
    bg = batch["background"]
    y = batch["y"]
    N, T, K = y.shape

    cell = np.empty((N, T, 3, 11, 2), dtype=np.float64)
    cap = np.empty((N, T, 3), dtype=np.float64)

    for n in range(N):
        LL = np.empty((T, 11, 11, 11, 3), dtype=np.float64)
        for t in range(T):
            g = panel[t]
            a0 = A[n, 0][:, g]
            a1 = A[n, 1][:, g]
            a2 = A[n, 2][:, g]
            yt = y[n, t]
            gt = gain[t]
            bgt = bg[t]
            for m in range(3):
                r0 = (gt * mix[t, m, 0]) * a0
                r1 = (gt * mix[t, m, 1]) * a1
                r2 = (gt * mix[t, m, 2]) * a2
                lam = bgt + r0[:, None, None, :] + r1[None, :, None, :] + r2[None, None, :, :]
                LL[t, :, :, :, m] = np.sum(yt * np.log(lam) - lam, axis=-1)

        q_c = [np.empty((T, 22), dtype=np.float64) for _ in range(3)]
        for c in range(3):
            cur = prior[n, c]
            for t in range(T):
                cur = cur @ step[t, c]
                q_c[c][t] = cur
        q_m = np.empty((T, 3), dtype=np.float64)
        cm = initial.copy()
        for t in range(T):
            cm = cm @ switch[t]
            q_m[t] = cm

        for _ in range(n_iter):
            qp0 = q_c[0].reshape(T, 11, 2).sum(axis=-1)
            qp1 = q_c[1].reshape(T, 11, 2).sum(axis=-1)
            qp2 = q_c[2].reshape(T, 11, 2).sum(axis=-1)
            le_m = np.einsum("tijkm,ti,tj,tk->tm", LL, qp0, qp1, qp2)
            q_m_new = hmm_fb_1d(initial, switch, le_m)
            q_m = 0.65 * q_m_new + 0.35 * q_m
            for c in range(3):
                qp0 = q_c[0].reshape(T, 11, 2).sum(axis=-1)
                qp1 = q_c[1].reshape(T, 11, 2).sum(axis=-1)
                qp2 = q_c[2].reshape(T, 11, 2).sum(axis=-1)
                if c == 0:
                    le_p = np.einsum("tijkm,tj,tk,tm->ti", LL, qp1, qp2, q_m)
                elif c == 1:
                    le_p = np.einsum("tijkm,ti,tk,tm->tj", LL, qp0, qp2, q_m)
                else:
                    le_p = np.einsum("tijkm,ti,tj,tm->tk", LL, qp0, qp1, q_m)
                le_s = np.repeat(le_p, 2, axis=-1)
                q_new = hmm_fb_1d(prior[n, c], step[:, c], le_s)
                q_c[c] = 0.65 * q_new + 0.35 * q_c[c]

        for c in range(3):
            cell[n, :, c] = q_c[c].reshape(T, 11, 2)
        cap[n] = q_m
    return cell, cap


def build_specs():
    def const_switch(diag):
        off = (1.0 - diag) / 2.0
        S = np.full((3, 3), off, dtype=np.float64)
        np.fill_diagonal(S, diag)
        return lambda T: np.tile(S[None, :, :], (T, 1, 1))

    def asym_mix(hi=0.67, mid=0.20, lo=0.13):
        M = np.array([[hi, mid, lo], [lo, hi, mid], [mid, lo, hi]], dtype=np.float64)
        return lambda T: np.tile(M[None, :, :], (T, 1, 1))

    def base_step(v_pers=(0.90, 0.90), non_abs=False, act=(0.04, 0.54, 0.42), qui=(0.92, 0.07, 0.01)):
        def fn(T):
            out = np.empty((T, 3, 22, 22), dtype=np.float64)
            M = make_step_matrix(
                p_adv_active=act,
                p_adv_quiescent=qui,
                v_persist=v_pers,
                non_absorbing_end=non_abs,
            )
            out[:] = M
            return out
        return fn

    def rotating_panel(K):
        def fn(T, rng):
            out = np.empty((T, K), dtype=np.int64)
            for t in range(T):
                base = (t * K) % 24
                out[t] = (np.arange(K) + base) % 24
            return out
        return fn

    def fixed_panel(genes):
        arr = np.array(genes, dtype=np.int64)
        return lambda T, rng: np.tile(arr[None, :], (T, 1))

    specs = [
        # Family 1: Capture-Expression Confounding
        dict(
            name="confound_switch",
            family="capture_confounding",
            seed=101,
            anchor_mode="collinear",
            prior_mode="mid_entry",
            step_fn=base_step((0.90, 0.90)),
            switch_fn=const_switch(0.72),
            mix_fn=asym_mix(0.67, 0.20, 0.13),
            panel_fn=fixed_panel([0, 2, 4, 8, 12, 16, 20]),
            gain_fn=lambda T, K: np.full((T, K), 4.9),
            bg_fn=lambda T, K: np.full((T, K), 0.7),
        ),
        dict(
            name="confound_reversal",
            family="capture_confounding",
            seed=102,
            anchor_mode="collinear",
            prior_mode="staggered",
            step_fn=base_step((0.90, 0.90)),
            switch_fn=const_switch(0.69),
            mix_fn=lambda T: np.array([
                [[0.68, 0.19, 0.13], [0.13, 0.68, 0.19], [0.19, 0.13, 0.68]]
                if t < T // 2
                else [[0.13, 0.19, 0.68], [0.68, 0.13, 0.19], [0.19, 0.68, 0.13]]
                for t in range(T)
            ]),
            panel_fn=rotating_panel(7),
            gain_fn=lambda T, K: np.full((T, K), 5.0),
            bg_fn=lambda T, K: np.full((T, K), 0.7),
        ),
        # Family 2: Partially Observed & Rotating Panels
        dict(
            name="panel_rotating",
            family="partial_panel",
            seed=201,
            anchor_mode="standard",
            prior_mode="mid_entry",
            step_fn=base_step((0.905, 0.905)),
            switch_fn=const_switch(0.74),
            mix_fn=asym_mix(0.67, 0.20, 0.13),
            panel_fn=rotating_panel(6),
            gain_fn=lambda T, K: np.full((T, K), 5.3),
            bg_fn=lambda T, K: np.full((T, K), 0.6),
        ),
        dict(
            name="panel_sparse_unmeasured",
            family="partial_panel",
            seed=202,
            anchor_mode="curved",
            prior_mode="early_mid",
            step_fn=base_step((0.905, 0.905)),
            switch_fn=const_switch(0.76),
            mix_fn=asym_mix(0.68, 0.19, 0.13),
            panel_fn=rotating_panel(5),
            gain_fn=lambda T, K: np.full((T, K), 6.0),
            bg_fn=lambda T, K: np.full((T, K), 0.6),
        ),
        # Family 3: Non-Stationary Burst & Quiescence Kinetics
        dict(
            name="kinetics_burst_pause",
            family="nonstationary_kinetics",
            seed=301,
            anchor_mode="standard",
            prior_mode="early_mid",
            step_fn=lambda T: np.array([
                [
                    make_step_matrix(
                        p_adv_active=(0.03, 0.42, 0.55) if 3 <= t <= 6 else (0.06, 0.58, 0.36),
                        p_adv_quiescent=(0.92, 0.07, 0.01),
                        v_persist=(0.90, 0.90),
                    )
                    for _ in range(3)
                ]
                for t in range(T)
            ]),
            switch_fn=const_switch(0.72),
            mix_fn=asym_mix(0.66, 0.21, 0.13),
            panel_fn=fixed_panel([0, 3, 6, 9, 13, 17, 21]),
            gain_fn=lambda T, K: np.full((T, K), 4.9),
            bg_fn=lambda T, K: np.full((T, K), 0.7),
        ),
        dict(
            name="kinetics_bistable_arrest",
            family="nonstationary_kinetics",
            seed=302,
            anchor_mode="standard",
            prior_mode="staggered",
            step_fn=lambda T: np.array([
                [
                    make_step_matrix(
                        p_adv_active=(0.04, 0.54, 0.42),
                        p_adv_quiescent=(0.92, 0.07, 0.01),
                        p_back_quiescent=0.20 if t >= 4 else 0.07,
                        v_persist=(0.90, 0.90),
                    )
                    for _ in range(3)
                ]
                for t in range(T)
            ]),
            switch_fn=const_switch(0.72),
            mix_fn=asym_mix(0.67, 0.20, 0.13),
            panel_fn=rotating_panel(7),
            gain_fn=lambda T, K: np.full((T, K), 5.3),
            bg_fn=lambda T, K: np.full((T, K), 0.7),
        ),
        # Family 4: Low-SNR Gain Dips & High Ambient Background
        dict(
            name="low_snr_gain_dip",
            family="low_snr_background",
            seed=401,
            anchor_mode="standard",
            prior_mode="mid_entry",
            step_fn=base_step((0.91, 0.91)),
            switch_fn=const_switch(0.77),
            mix_fn=asym_mix(0.68, 0.19, 0.13),
            panel_fn=fixed_panel([1, 4, 7, 10, 14, 18, 22]),
            gain_fn=lambda T, K: np.array([
                np.full(K, 0.70 if t in (3, 4, 7) else 6.4) for t in range(T)
            ]),
            bg_fn=lambda T, K: np.full((T, K), 0.7),
        ),
        dict(
            name="high_background_drift",
            family="low_snr_background",
            seed=402,
            anchor_mode="curved",
            prior_mode="early_mid",
            step_fn=base_step((0.905, 0.905)),
            switch_fn=const_switch(0.74),
            mix_fn=asym_mix(0.67, 0.20, 0.13),
            panel_fn=rotating_panel(7),
            gain_fn=lambda T, K: np.array([
                np.linspace(4.5, 6.8, K) * (0.85 + 0.03 * t) for t in range(T)
            ]),
            bg_fn=lambda T, K: np.array([
                np.full(K, 0.8 + 0.55 * t) for t in range(T)
            ]),
        ),
        # Family 5: Mid-Trajectory Asynchronous Entry & Non-Absorbing Endpoint
        dict(
            name="async_entry_coupled",
            family="async_endpoint",
            seed=501,
            anchor_mode="collinear",
            prior_mode="staggered",
            step_fn=base_step((0.90, 0.90)),
            switch_fn=const_switch(0.72),
            mix_fn=asym_mix(0.67, 0.20, 0.13),
            panel_fn=fixed_panel([0, 4, 8, 12, 16, 20, 23]),
            gain_fn=lambda T, K: np.full((T, K), 4.9),
            bg_fn=lambda T, K: np.full((T, K), 0.7),
        ),
        dict(
            name="endpoint_nonabsorbing",
            family="async_endpoint",
            seed=502,
            anchor_mode="standard",
            prior_mode="high_entry",
            step_fn=base_step((0.91, 0.91), non_abs=True),
            switch_fn=const_switch(0.71),
            mix_fn=asym_mix(0.67, 0.20, 0.13),
            panel_fn=rotating_panel(7),
            gain_fn=lambda T, K: np.full((T, K), 5.6),
            bg_fn=lambda T, K: np.full((T, K), 0.7),
        ),
        # Family 6: Multi-Perturbation Stress & Skewed Capture
        dict(
            name="stress_combo_shift",
            family="multi_perturbation",
            seed=601,
            anchor_mode="curved",
            prior_mode="staggered",
            step_fn=lambda T: np.array([
                [
                    make_step_matrix(
                        p_adv_active=(0.04, 0.46, 0.50) if t >= 5 else (0.05, 0.55, 0.40),
                        p_adv_quiescent=(0.92, 0.07, 0.01),
                        v_persist=(0.905, 0.905),
                        non_absorbing_end=True,
                    )
                    for _ in range(3)
                ]
                for t in range(T)
            ]),
            switch_fn=lambda T: np.array([
                np.array([[0.76, 0.12, 0.12], [0.12, 0.76, 0.12], [0.12, 0.12, 0.76]])
                if t < 5
                else np.array([[0.65, 0.175, 0.175], [0.175, 0.65, 0.175], [0.175, 0.175, 0.65]])
                for t in range(T)
            ]),
            mix_fn=asym_mix(0.68, 0.19, 0.13),
            panel_fn=rotating_panel(7),
            gain_fn=lambda T, K: np.array([
                np.full(K, 0.85 if t == 5 else 5.9) for t in range(T)
            ]),
            bg_fn=lambda T, K: np.full((T, K), 0.8),
        ),
        dict(
            name="stress_skewed_capture",
            family="multi_perturbation",
            seed=602,
            anchor_mode="collinear",
            prior_mode="mid_entry",
            step_fn=base_step((0.90, 0.90)),
            switch_fn=const_switch(0.71),
            mix_fn=asym_mix(0.69, 0.19, 0.12),
            panel_fn=fixed_panel([0, 3, 6, 10, 14, 18, 22]),
            gain_fn=lambda T, K: np.full((T, K), 5.0),
            bg_fn=lambda T, K: np.full((T, K), 0.7),
        ),
    ]
    return specs


def main():
    model, clock = load()
    sd = model.state_dict()
    W1 = sd["encoder.fc1.weight"].numpy()
    b1 = sd["encoder.fc1.bias"].numpy()
    rm1 = sd["encoder.bn1.running_mean"].numpy()
    x_mean, *_ = np.linalg.lstsq(W1, rm1 - b1, rcond=None)

    limits_pool = dict(expression=0.080, phase=0.390, activity=0.146, capture=0.0995, state=1.31)
    limits_reg = dict(expression=0.106, phase=0.525, activity=0.201, capture=0.169, state=1.60)

    specs = build_specs()
    results = {k: [] for k in ("exact", "mfvi", "fwd")}
    t0 = time.perf_counter()
    for sp in specs:
        batch, X, ts, tm = simulate_regime(model, clock, x_mean, sp, N=120, T=10)
        c_ex, m_ex = solve_exact(X, batch, forward_only=False)
        c_fw, m_fw = solve_exact(X, batch, forward_only=True)
        c_vi, m_vi = solve_mfvi(X, batch, n_iter=20)
        r_ex = score_predictions(X, c_ex, m_ex, ts, tm)
        r_fw = score_predictions(X, c_fw, m_fw, ts, tm)
        r_vi = score_predictions(X, c_vi, m_vi, ts, tm)
        results["exact"].append((sp["name"], r_ex))
        results["fwd"].append((sp["name"], r_fw))
        results["mfvi"].append((sp["name"], r_vi))
        print(
            f"{sp['name']:24s} | "
            f"EX: E={r_ex['expression']:.4f} P={r_ex['phase']:.3f} A={r_ex['activity']:.4f} C={r_ex['capture']:.4f} S={r_ex['state']:.3f} | "
            f"VI: E={r_vi['expression']:.4f} P={r_vi['phase']:.3f} A={r_vi['activity']:.4f} C={r_vi['capture']:.4f} S={r_vi['state']:.3f} | "
            f"FW: A={r_fw['activity']:.4f} S={r_fw['state']:.3f}"
        )

    print(f"\nTotal time (all 3 solvers x 12 regimes, N=120, T=10): {time.perf_counter()-t0:.1f}s\n")
    for name in ("exact", "mfvi", "fwd"):
        print(f"=== {name.upper()} ===")
        for metric in ("expression", "phase", "activity", "capture", "state"):
            vals = [r[metric] for _, r in results[name]]
            pool = float(np.mean(vals))
            mx = float(np.max(vals))
            lp = limits_pool[metric]
            lr = limits_reg[metric]
            hp = (lp - pool) / lp * 100.0
            hr = (lr - mx) / lr * 100.0
            ok = (pool <= lp) and (mx <= lr)
            print(
                f"  {metric:10s}: pool={pool:.4f} (lim {lp:.4f}, hdrm {hp:+5.1f}%) | "
                f"max={mx:.4f} (lim {lr:.4f}, hdrm {hr:+5.1f}%) | {'PASS' if ok else 'FAIL'}"
            )


if __name__ == "__main__":
    main()
