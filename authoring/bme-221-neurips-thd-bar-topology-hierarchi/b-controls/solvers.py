"""Independent Role B exact Bayes-optimal reference and wrong/strong baselines.

Built strictly from CONTRACT.md without inspecting Role A's solution.
"""
import numpy as np
from model.standard_1020_chorder import standard_1020, ms_ch_dict, ch_nums


def build_topology():
    levels = list(ms_ch_dict.values())
    offsets = [0, 1, 4, 16, 52]
    ch_to_idx = {ch: i for i, ch in enumerate(standard_1020)}
    parents = np.full(142, -1, dtype=np.int64)
    for s in range(1, 5):
        for i, g in enumerate(levels[s]):
            gs = set(g)
            for j, pg in enumerate(levels[s - 1]):
                if gs.issubset(pg):
                    parents[offsets[s] + i] = offsets[s - 1] + j
                    break

    # Children lists
    z_to_s2 = [[n for n in range(4, 16) if parents[n] == z + 1] for z in range(3)]
    s2_to_s3 = [[n for n in range(16, 52) if parents[n] == n2] for n2 in range(4, 16)]
    s3_to_ch = [[n - 52 for n in range(52, 142) if parents[n] == n3] for n3 in range(16, 52)]

    # Channel ancestors: (zone_k, s2_idx 0..11, s3_idx 0..35, ch_idx 0..89)
    ch_anc = np.zeros((90, 4), dtype=np.int64)
    for c in range(90):
        n4 = 52 + c
        n3 = parents[n4]
        n2 = parents[n3]
        n1 = parents[n2]
        ch_anc[c] = [n1 - 1, n2 - 4, n3 - 16, c]

    # Zone membership masks for electrodes
    zone_chs = [[c for c in range(90) if ch_anc[c, 0] == k] for k in range(3)]

    return {
        "levels": levels,
        "offsets": offsets,
        "ch_to_idx": ch_to_idx,
        "parents": parents,
        "z_to_s2": z_to_s2,
        "s2_to_s3": s2_to_s3,
        "s3_to_ch": s3_to_ch,
        "ch_anc": ch_anc,
        "zone_chs": zone_chs,
    }


TOPO = build_topology()


def logsumexp(x, axis=-1, keepdims=False):
    m = np.max(x, axis=axis, keepdims=True)
    # Handle all -inf safely
    finite_m = np.where(np.isfinite(m), m, 0.0)
    out = finite_m + np.log(np.sum(np.exp(x - finite_m), axis=axis, keepdims=True))
    if not keepdims:
        out = np.squeeze(out, axis=axis)
    return out


def softmax(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def compute_scale_embeddings(book, kernels):
    """Return E of shape (5, 5, 6), C_all (5,5,5,5,5,6), B_all (5,5,5,5,5,3)."""
    E = np.empty((5, 5, 6), dtype=np.float64)
    for s in range(5):
        E[s] = 0.5 * (book + book @ kernels[s].T)
    C_all = (
        E[0][:, None, None, None, None, :]
        + E[1][None, :, None, None, None, :]
        + E[2][None, None, :, None, None, :]
        + E[3][None, None, None, :, None, :]
        + E[4][None, None, None, None, :, :]
    )
    B_all = np.empty((5, 5, 5, 5, 5, 3), dtype=np.float64)
    for b in range(3):
        B_all[..., b] = np.hypot(C_all[..., 2 * b], C_all[..., 2 * b + 1])
    return E, C_all, B_all


class ExactBayesSolver:
    """Exact causal Bayesian filtering on the 5-scale hierarchical tree + 3-state pickup."""

    def __init__(self):
        self.pi = None  # shape (5, 5, 5, 5, 3) for (r, z0, z1, z2, u)
        self.E = None
        self.C_flat = None  # (3125, 6)
        self.C_sq = None    # (3125, 6)
        self.B_all = None   # (5, 5, 5, 5, 5, 3)
        self.B_flat = None  # (3125, 3)

    def _init_recording(self, book, kernels):
        self.E, C_all, self.B_all = compute_scale_embeddings(book, kernels)
        self.C_flat = C_all.reshape(3125, 6)
        self.C_sq = self.C_flat * self.C_flat
        self.B_flat = self.B_all.reshape(3125, 3)
        self.pi = np.zeros((5, 5, 5, 5, 3), dtype=np.float64)
        self.pi[0, 0, 0, 0, 0] = 1.0

    def forward(self, frame):
        book = np.asarray(frame["book"], dtype=np.float64)
        kernels = np.asarray(frame["kernels"], dtype=np.float64)
        if self.pi is None:
            self._init_recording(book, kernels)

        names = frame["names"]
        eeg = np.asarray(frame["eeg"], dtype=np.float64)
        bank = np.asarray(frame["bank"], dtype=np.float64)
        sigma = np.asarray(frame["sigma"], dtype=np.float64)
        field = np.asarray(frame["field"], dtype=np.float64)
        switch = np.asarray(frame["switch"], dtype=np.float64)
        global_p = np.asarray(frame["global_p"], dtype=np.float64)
        zone_p = np.asarray(frame["zone_p"], dtype=np.float64)
        local_p = np.asarray(frame["local_p"], dtype=np.float64)
        log_local = np.log(local_p)

        # 1. Temporal prediction for (r, z0, z1, z2, u)
        pred = np.einsum("rabcu,uv->rabcv", self.pi, switch)
        pred = np.einsum("rabcv,rR->Rabcv", pred, global_p)
        pred = np.einsum("Rabcv,RaA->RAbcv", pred, zone_p[0])
        pred = np.einsum("RAbcv,RbB->RABcv", pred, zone_p[1])
        pred = np.einsum("RABcv,RcC->RABCv", pred, zone_p[2])
        # pred has shape (5, 5, 5, 5, 3)

        # 2. Compute channel log-likelihoods for observed channels
        M = len(names)
        obs_ll = {}  # c -> (3, 5, 5, 5, 5, 5) over (u, r, z, x2, x3, x4)
        if M > 0:
            yhat = (eeg @ bank.T) * 0.01  # (M, 6)
            inv_var = 1.0 / (sigma * sigma)  # (M, 6)
            # delta: (M, 3, 6)
            delta = yhat[:, None, :] - np.transpose(field, (1, 0, 2))
            # For each m, u: -0.5 * sum_d inv_var[m,d] * (delta[m,u,d] - C[k,d])^2
            # = -0.5 * (sum_d inv_var*delta^2 - 2*(inv_var*delta)@C.T + inv_var@C_sq.T)
            iv_delta = inv_var[:, None, :] * delta  # (M, 3, 6)
            c_term = inv_var @ self.C_sq.T  # (M, 3125)
            d_sq = np.sum(iv_delta * delta, axis=2)  # (M, 3)
            cross = iv_delta.reshape(M * 3, 6) @ self.C_flat.T  # (M*3, 3125)
            cross = cross.reshape(M, 3, 3125)
            ll_all = -0.5 * (d_sq[:, :, None] - 2.0 * cross + c_term[:, None, :])
            ll_all = ll_all.reshape(M, 3, 5, 5, 5, 5, 5)
            ch_to_idx = TOPO["ch_to_idx"]
            for m, nm in enumerate(names):
                obs_ll[ch_to_idx[nm]] = ll_all[m]

        # 3. Upward pass: scale 4 -> 3 -> 2 -> 1
        L3 = {}
        L2 = {}
        L1 = np.zeros((3, 3, 5, 5), dtype=np.float64)  # (k, u, r, z)

        s3_has_obs = [False] * 36
        s2_has_obs = [False] * 12

        for s3_i in range(36):
            chs = TOPO["s3_to_ch"][s3_i]
            acc = None
            for c in chs:
                if c in obs_ll:
                    # obs_ll[c]: (3, 5, 5, 5, 5, 5) + log_local[52+c-4] (5, 5) on (x3, x4)
                    msg = logsumexp(obs_ll[c] + log_local[48 + c][None, None, None, None, :, :], axis=-1)
                    acc = msg if acc is None else (acc + msg)
            if acc is not None:
                s3_has_obs[s3_i] = True
                L3[s3_i] = acc  # (3, 5, 5, 5, 5) over (u, r, z, x2, x3)

        for s2_i in range(12):
            acc = None
            for n3 in TOPO["s2_to_s3"][s2_i]:
                s3_i = n3 - 16
                if s3_has_obs[s3_i]:
                    msg = logsumexp(L3[s3_i] + log_local[n3 - 4][None, None, None, :, :], axis=-1)
                    acc = msg if acc is None else (acc + msg)
            if acc is not None:
                s2_has_obs[s2_i] = True
                L2[s2_i] = acc  # (3, 5, 5, 5) over (u, r, z, x2)

        for k in range(3):
            acc = np.zeros((3, 5, 5), dtype=np.float64)
            for n2 in TOPO["z_to_s2"][k]:
                s2_i = n2 - 4
                if s2_has_obs[s2_i]:
                    msg = logsumexp(L2[s2_i] + log_local[n2 - 4][None, None, :, :], axis=-1)
                    acc = acc + msg
            L1[k] = acc

        # 4. Exact joint posterior for (r, z0, z1, z2, u)
        # L1[k] has shape (3, 5, 5) over (u, r, z_k) -> transpose to (r, z_k, u)
        L0_rzu = np.transpose(L1[0], (1, 2, 0))  # (r, z0, u)
        L1_rzu = np.transpose(L1[1], (1, 2, 0))  # (r, z1, u)
        L2_rzu = np.transpose(L1[2], (1, 2, 0))  # (r, z2, u)
        log_like = (
            L0_rzu[:, :, None, None, :]
            + L1_rzu[:, None, :, None, :]
            + L2_rzu[:, None, None, :, :]
        )
        # Safe log(pred)
        with np.errstate(divide="ignore"):
            log_pred = np.where(pred > 0.0, np.log(pred), -np.inf)
        log_post = log_pred + log_like
        post = softmax(log_post.reshape(-1)).reshape(5, 5, 5, 5, 3)
        self.pi = post

        # 5. Downward pass for P (142, 5) and A (90, 3)
        P = np.empty((142, 5), dtype=np.float64)
        A = np.empty((90, 3), dtype=np.float64)

        P[0] = np.sum(post, axis=(1, 2, 3, 4))
        P[1] = np.sum(post, axis=(0, 2, 3, 4))
        P[2] = np.sum(post, axis=(0, 1, 3, 4))
        P[3] = np.sum(post, axis=(0, 1, 2, 4))

        # Q1[k]: (u, r, z_k)
        Q1 = [
            np.transpose(np.sum(post, axis=(2, 3)), (2, 0, 1)),  # (u, r, z0)
            np.transpose(np.sum(post, axis=(1, 3)), (2, 0, 1)),  # (u, r, z1)
            np.transpose(np.sum(post, axis=(1, 2)), (2, 0, 1)),  # (u, r, z2)
        ]

        for k in range(3):
            for n2 in TOPO["z_to_s2"][k]:
                s2_i = n2 - 4
                if s2_has_obs[s2_i]:
                    cond2 = softmax(log_local[n2 - 4][None, None, :, :] + L2[s2_i], axis=-1)
                else:
                    cond2 = np.broadcast_to(local_p[n2 - 4][None, None, :, :], (3, 5, 5, 5))
                Q2 = Q1[k][:, :, :, None] * cond2  # (u, r, z, x2)
                P[n2] = np.sum(Q2, axis=(0, 1, 2))

                for n3 in TOPO["s2_to_s3"][s2_i]:
                    s3_i = n3 - 16
                    if s3_has_obs[s3_i]:
                        cond3 = softmax(log_local[n3 - 4][None, None, None, :, :] + L3[s3_i], axis=-1)
                    else:
                        cond3 = np.broadcast_to(local_p[n3 - 4][None, None, None, :, :], (3, 5, 5, 5, 5))
                    Q3 = Q2[:, :, :, :, None] * cond3  # (u, r, z, x2, x3)
                    P[n3] = np.sum(Q3, axis=(0, 1, 2, 3))

                    # Precompute sum over u for unobserved channels
                    Q3_no_u = None
                    for c in TOPO["s3_to_ch"][s3_i]:
                        n4 = 52 + c
                        if c in obs_ll:
                            cond4 = softmax(
                                log_local[n4 - 4][None, None, None, None, :, :] + obs_ll[c],
                                axis=-1,
                            )
                            # Sum over u directly: Q4 (r, z, x2, x3, x4)
                            Q4 = np.einsum("urzab,urzabc->rzabc", Q3, cond4)
                        else:
                            if Q3_no_u is None:
                                Q3_no_u = np.sum(Q3, axis=0)  # (r, z, x2, x3)
                            Q4 = Q3_no_u[:, :, :, :, None] * local_p[n4 - 4][None, None, None, :, :]
                        P[n4] = np.sum(Q4, axis=(0, 1, 2, 3))
                        A[c] = Q4.reshape(3125) @ self.B_flat

        return P, A


class MyopicExactSpatialSolver(ExactBayesSolver):
    """Strong Baseline 1: Exact 5-scale spatial + pickup inference + exact A,
    but resets temporal belief each frame (ignores inter-packet dynamics)."""

    def forward(self, frame):
        if self.pi is not None:
            # Reset to stationary/initial uniform-like state instead of carrying forward
            self.pi = np.full((5, 5, 5, 5, 3), 1.0 / 1875.0, dtype=np.float64)
        return super().forward(frame)


class NoPickupCouplingSolver(ExactBayesSolver):
    """Strong Baseline 2: Exact hierarchical tree BP + temporal tracking for (r, z0..2),
    but averages out field under pickup prior (ignores shared pickup state tracking u_t)."""

    def forward(self, frame):
        # Replace field with prior-weighted mean field (or zero) so u_t is decoupled
        f2 = dict(frame)
        sw = np.asarray(frame["switch"], dtype=np.float64)
        # Approximate stationary distribution of switch
        eigvals, eigvecs = np.linalg.eig(sw.T)
        idx = np.argmin(np.abs(eigvals - 1.0))
        stat = np.abs(np.real(eigvecs[:, idx]))
        stat = stat / np.sum(stat)
        fld = np.asarray(frame["field"], dtype=np.float64)
        mean_fld = np.tensordot(stat, fld, axes=([0], [0]))  # (M, 6)
        f2["field"] = np.broadcast_to(mean_fld[None, :, :], fld.shape).copy()
        return super().forward(f2)


class ExactPJensenASolver(ExactBayesSolver):
    """Strong Baseline 3: 100% exact Bayesian P (optimal on 4/5 metrics!),
    but computes A = ||D|| (Jensen lower bound) instead of exact E[||C||]."""

    def forward(self, frame):
        P, _ = super().forward(frame)
        # Compute D from P
        D = np.zeros((90, 6), dtype=np.float64)
        anc = TOPO["ch_anc"]
        e0 = P[0] @ self.E[0]
        e1 = P[1:4] @ self.E[1]
        e2 = P[4:16] @ self.E[2]
        e3 = P[16:52] @ self.E[3]
        e4 = P[52:142] @ self.E[4]
        D = e0[None, :] + e1[anc[:, 0]] + e2[anc[:, 1]] + e3[anc[:, 2]] + e4
        A = np.empty((90, 3), dtype=np.float64)
        for b in range(3):
            A[:, b] = np.hypot(D[:, 2 * b], D[:, 2 * b + 1])
        return P, A


class FactorizedTemporalMapPickupSolver:
    """Strong Baseline 4 (Competent Engineer Baseline):
    Tracks factorized marginals p(r), p(z_k), p(u) independently across packets
    (instead of joint 1875-state belief), picks MAP pickup state u_hat via
    coarse regional likelihood, runs exact 5-scale spatial tree BP given u_hat,
    and computes A using independent-marginal product (ignoring path correlations)."""

    def __init__(self):
        self.E = None
        self.C_flat = None
        self.C_sq = None
        self.B_all = None
        self.p_r = None
        self.p_z = None
        self.p_u = None

    def _init_recording(self, book, kernels):
        self.E, C_all, self.B_all = compute_scale_embeddings(book, kernels)
        self.C_flat = C_all.reshape(3125, 6)
        self.C_sq = self.C_flat * self.C_flat
        self.p_r = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
        self.p_z = np.zeros((3, 5))
        self.p_z[:, 0] = 1.0
        self.p_u = np.array([1.0, 0.0, 0.0])

    def forward(self, frame):
        book = np.asarray(frame["book"], dtype=np.float64)
        kernels = np.asarray(frame["kernels"], dtype=np.float64)
        if self.p_r is None:
            self._init_recording(book, kernels)

        names = frame["names"]
        eeg = np.asarray(frame["eeg"], dtype=np.float64)
        bank = np.asarray(frame["bank"], dtype=np.float64)
        sigma = np.asarray(frame["sigma"], dtype=np.float64)
        field = np.asarray(frame["field"], dtype=np.float64)
        switch = np.asarray(frame["switch"], dtype=np.float64)
        global_p = np.asarray(frame["global_p"], dtype=np.float64)
        zone_p = np.asarray(frame["zone_p"], dtype=np.float64)
        local_p = np.asarray(frame["local_p"], dtype=np.float64)
        log_local = np.log(local_p)

        # Factorized temporal prediction
        pred_u = self.p_u @ switch
        pred_r = self.p_r @ global_p
        # pred_z_given_r[k, r, z] = sum_{z_prev} p_z[k, z_prev] * zone_p[k, r, z_prev, z]
        pred_z_given_r = np.einsum("kp,krpq->krq", self.p_z, zone_p)

        M = len(names)
        obs_ll = {}
        if M > 0:
            yhat = (eeg @ bank.T) * 0.01
            inv_var = 1.0 / (sigma * sigma)
            # Pick MAP pickup state using coarse residual against prior mean clean vector
            mean_clean = (
                pred_r @ self.E[0]
                + np.mean(np.einsum("r,krz->kz", pred_r, pred_z_given_r) @ self.E[1], axis=0)
            )
            u_scores = np.log(np.maximum(pred_u, 1e-300))
            for u in range(3):
                diff = yhat - field[u] - mean_clean[None, :]
                # Coarse variance inflation for unmodeled local scales
                u_scores[u] += -0.5 * np.sum((diff * diff) / (sigma * sigma + 16.0))
            u_post = softmax(u_scores)
            u_hat = int(np.argmax(u_post))
            self.p_u = u_post

            delta = yhat - field[u_hat]  # (M, 6)
            iv_delta = inv_var * delta
            c_term = inv_var @ self.C_sq.T
            d_sq = np.sum(iv_delta * delta, axis=1)
            cross = iv_delta @ self.C_flat.T
            ll_all = -0.5 * (d_sq[:, None] - 2.0 * cross + c_term)
            ll_all = ll_all.reshape(M, 5, 5, 5, 5, 5)
            ch_to_idx = TOPO["ch_to_idx"]
            for m, nm in enumerate(names):
                obs_ll[ch_to_idx[nm]] = ll_all[m]
        else:
            self.p_u = pred_u

        # Exact spatial upward pass given u_hat
        L3, L2 = {}, {}
        L1 = np.zeros((3, 5, 5), dtype=np.float64)  # (k, r, z)
        s3_has_obs = [False] * 36
        s2_has_obs = [False] * 12

        for s3_i in range(36):
            acc = None
            for c in TOPO["s3_to_ch"][s3_i]:
                if c in obs_ll:
                    msg = logsumexp(obs_ll[c] + log_local[48 + c][None, None, None, :, :], axis=-1)
                    acc = msg if acc is None else (acc + msg)
            if acc is not None:
                s3_has_obs[s3_i] = True
                L3[s3_i] = acc

        for s2_i in range(12):
            acc = None
            for n3 in TOPO["s2_to_s3"][s2_i]:
                s3_i = n3 - 16
                if s3_has_obs[s3_i]:
                    msg = logsumexp(L3[s3_i] + log_local[n3 - 4][None, None, :, :], axis=-1)
                    acc = msg if acc is None else (acc + msg)
            if acc is not None:
                s2_has_obs[s2_i] = True
                L2[s2_i] = acc

        for k in range(3):
            acc = np.zeros((5, 5), dtype=np.float64)
            for n2 in TOPO["z_to_s2"][k]:
                s2_i = n2 - 4
                if s2_has_obs[s2_i]:
                    msg = logsumexp(L2[s2_i] + log_local[n2 - 4][None, :, :], axis=-1)
                    acc = acc + msg
            L1[k] = acc

        # Root & zone posterior under factorized prior
        with np.errstate(divide="ignore"):
            log_pr = np.where(pred_r > 0, np.log(pred_r), -np.inf)
            log_pzr = np.where(pred_z_given_r > 0, np.log(pred_z_given_r), -np.inf)
        log_z_joint = log_pzr + L1  # (3, 5, 5)
        log_z_marg = logsumexp(log_z_joint, axis=-1)  # (3, 5)
        post_r = softmax(log_pr + np.sum(log_z_marg, axis=0))
        post_z_given_r = softmax(log_z_joint, axis=-1)  # (3, 5, 5)
        Q1 = post_r[None, :, None] * post_z_given_r  # (3, 5, 5)

        self.p_r = post_r
        self.p_z = np.sum(Q1, axis=1)

        P = np.empty((142, 5), dtype=np.float64)
        P[0] = post_r
        P[1:4] = self.p_z

        for k in range(3):
            for n2 in TOPO["z_to_s2"][k]:
                s2_i = n2 - 4
                if s2_has_obs[s2_i]:
                    cond2 = softmax(log_local[n2 - 4][None, :, :] + L2[s2_i], axis=-1)
                else:
                    cond2 = np.broadcast_to(local_p[n2 - 4][None, :, :], (5, 5, 5))
                Q2 = Q1[k][:, :, None] * cond2
                P[n2] = np.sum(Q2, axis=(0, 1))
                for n3 in TOPO["s2_to_s3"][s2_i]:
                    s3_i = n3 - 16
                    if s3_has_obs[s3_i]:
                        cond3 = softmax(log_local[n3 - 4][None, None, :, :] + L3[s3_i], axis=-1)
                    else:
                        cond3 = np.broadcast_to(local_p[n3 - 4][None, None, :, :], (5, 5, 5, 5))
                    Q3 = Q2[:, :, :, None] * cond3
                    P[n3] = np.sum(Q3, axis=(0, 1, 2))
                    for c in TOPO["s3_to_ch"][s3_i]:
                        n4 = 52 + c
                        if c in obs_ll:
                            cond4 = softmax(log_local[n4 - 4][None, None, None, :, :] + obs_ll[c], axis=-1)
                            Q4 = Q3[:, :, :, :, None] * cond4
                        else:
                            Q4 = Q3[:, :, :, :, None] * local_p[n4 - 4][None, None, None, :, :]
                        P[n4] = np.sum(Q4, axis=(0, 1, 2, 3))

        # Approximate A via Jensen lower bound ||D|| (common competent shortcut)
        anc = TOPO["ch_anc"]
        e0 = P[0] @ self.E[0]
        e1 = P[1:4] @ self.E[1]
        e2 = P[4:16] @ self.E[2]
        e3 = P[16:52] @ self.E[3]
        e4 = P[52:142] @ self.E[4]
        D = e0[None, :] + e1[anc[:, 0]] + e2[anc[:, 1]] + e3[anc[:, 2]] + e4
        A = np.empty((90, 3), dtype=np.float64)
        for b in range(3):
            A[:, b] = np.hypot(D[:, 2 * b], D[:, 2 * b + 1])
        return P, A


class CoordinateMeanFieldSolver:
    """Strong Baseline 5 (Variational Mean-Field / Coordinate Ascent across scales):
    A strong classical solver that avoids the 5^5=3125 Cartesian table by doing
    damped coordinate-ascent mean-field updates across scales 0..4 + pickup u,
    with temporal tracking of factorized marginals."""

    def __init__(self):
        self.E = None
        self.p_r = None
        self.p_z = None
        self.p_u = None

    def _init_recording(self, book, kernels):
        self.E, _, _ = compute_scale_embeddings(book, kernels)
        self.p_r = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
        self.p_z = np.zeros((3, 5))
        self.p_z[:, 0] = 1.0
        self.p_u = np.array([1.0, 0.0, 0.0])

    def forward(self, frame):
        book = np.asarray(frame["book"], dtype=np.float64)
        kernels = np.asarray(frame["kernels"], dtype=np.float64)
        if self.p_r is None:
            self._init_recording(book, kernels)

        names = frame["names"]
        eeg = np.asarray(frame["eeg"], dtype=np.float64)
        bank = np.asarray(frame["bank"], dtype=np.float64)
        sigma = np.asarray(frame["sigma"], dtype=np.float64)
        field = np.asarray(frame["field"], dtype=np.float64)
        switch = np.asarray(frame["switch"], dtype=np.float64)
        global_p = np.asarray(frame["global_p"], dtype=np.float64)
        zone_p = np.asarray(frame["zone_p"], dtype=np.float64)
        local_p = np.asarray(frame["local_p"], dtype=np.float64)

        pred_u = self.p_u @ switch
        pred_r = self.p_r @ global_p
        pred_z_given_r = np.einsum("kp,krpq->krq", self.p_z, zone_p)

        # Initialize Q marginals from prior
        P = np.empty((142, 5), dtype=np.float64)
        P[0] = pred_r
        P[1:4] = np.einsum("r,krz->kz", P[0], pred_z_given_r)
        parents = TOPO["parents"]
        for v in range(4, 142):
            P[v] = P[parents[v]] @ local_p[v - 4]
        qu = pred_u.copy()

        M = len(names)
        if M > 0:
            yhat = (eeg @ bank.T) * 0.01
            inv_var = 1.0 / (sigma * sigma)
            ch_to_idx = TOPO["ch_to_idx"]
            obs_idx = np.array([ch_to_idx[nm] for nm in names], dtype=np.int64)
            obs_anc = TOPO["ch_anc"][obs_idx]  # (M, 4)

            # Precompute E_sq: (5, 5, 6)
            E = self.E
            E_sq = E * E

            # 8 iterations of exact coordinate-ascent mean-field (VI)
            log_lp = np.log(local_p)
            with np.errstate(divide="ignore"):
                log_pr = np.where(pred_r > 0, np.log(pred_r), -1e9)
                log_pzr = np.where(pred_z_given_r > 0, np.log(pred_z_given_r), -1e9)
                log_pu = np.where(pred_u > 0, np.log(pred_u), -1e9)

            for _ in range(8):
                # Expected embeddings at each scale for observed channels
                m0 = P[0] @ E[0]  # (6,)
                m1 = P[1:4] @ E[1]  # (3, 6)
                m2 = P[4:16] @ E[2]  # (12, 6)
                m3 = P[16:52] @ E[3]  # (36, 6)
                m4 = P[52:142] @ E[4]  # (90, 6)
                mf = np.tensordot(qu, field, axes=([0], [0]))  # (M, 6)

                tot = (
                    m0[None, :]
                    + m1[obs_anc[:, 0]]
                    + m2[obs_anc[:, 1]]
                    + m3[obs_anc[:, 2]]
                    + m4[obs_idx]
                    + mf
                )
                # Update u
                res_no_u = yhat - (tot - mf)  # (M, 6)
                lu = log_pu.copy()
                for u in range(3):
                    d = res_no_u - field[u]
                    lu[u] += -0.5 * np.sum(inv_var * d * d)
                qu = softmax(lu)
                mf = np.tensordot(qu, field, axes=([0], [0]))
                tot = (yhat - res_no_u) + mf

                # Update root (scale 0)
                res = yhat - (tot - m0[None, :])  # (M, 6)
                lr = log_pr.copy()
                for k in range(3):
                    lr += P[1 + k] @ log_pzr[k].T
                # Gaussian term: -0.5 * sum_m,d inv_var * (E[0,i,d]^2 - 2 res[m,d] E[0,i,d])
                sum_iv = np.sum(inv_var, axis=0)  # (6,)
                sum_ivr = np.sum(inv_var * res, axis=0)  # (6,)
                lr += -0.5 * (E_sq[0] @ sum_iv - 2.0 * (E[0] @ sum_ivr))
                P[0] = softmax(lr)
                m0_new = P[0] @ E[0]
                tot += (m0_new - m0)[None, :]
                m0 = m0_new

                # Update zones (scale 1)
                for k in range(3):
                    lz = P[0] @ log_pzr[k]
                    for n2 in TOPO["z_to_s2"][k]:
                        lz = lz + log_lp[n2 - 4] @ P[n2]
                    mask = obs_anc[:, 0] == k
                    if np.any(mask):
                        rk = yhat[mask] - (tot[mask] - m1[k][None, :])
                        ivk = inv_var[mask]
                        lz += -0.5 * (E_sq[1] @ np.sum(ivk, axis=0) - 2.0 * (E[1] @ np.sum(ivk * rk, axis=0)))
                    P[1 + k] = softmax(lz)
                    m1_new = P[1 + k] @ E[1]
                    if np.any(mask):
                        tot[mask] += (m1_new - m1[k])[None, :]
                    m1[k] = m1_new

                # Update scale 2
                for n2 in range(4, 16):
                    s2_i = n2 - 4
                    l2 = P[parents[n2]] @ log_lp[s2_i]
                    for n3 in TOPO["s2_to_s3"][s2_i]:
                        l2 = l2 + log_lp[n3 - 4] @ P[n3]
                    mask = obs_anc[:, 1] == s2_i
                    if np.any(mask):
                        r2 = yhat[mask] - (tot[mask] - m2[s2_i][None, :])
                        iv2 = inv_var[mask]
                        l2 += -0.5 * (E_sq[2] @ np.sum(iv2, axis=0) - 2.0 * (E[2] @ np.sum(iv2 * r2, axis=0)))
                    P[n2] = softmax(l2)
                    m2_new = P[n2] @ E[2]
                    if np.any(mask):
                        tot[mask] += (m2_new - m2[s2_i])[None, :]
                    m2[s2_i] = m2_new

                # Update scale 3
                for n3 in range(16, 52):
                    s3_i = n3 - 16
                    l3 = P[parents[n3]] @ log_lp[n3 - 4]
                    for c in TOPO["s3_to_ch"][s3_i]:
                        l3 = l3 + log_lp[48 + c] @ P[52 + c]
                    mask = obs_anc[:, 2] == s3_i
                    if np.any(mask):
                        r3 = yhat[mask] - (tot[mask] - m3[s3_i][None, :])
                        iv3 = inv_var[mask]
                        l3 += -0.5 * (E_sq[3] @ np.sum(iv3, axis=0) - 2.0 * (E[3] @ np.sum(iv3 * r3, axis=0)))
                    P[n3] = softmax(l3)
                    m3_new = P[n3] @ E[3]
                    if np.any(mask):
                        tot[mask] += (m3_new - m3[s3_i])[None, :]
                    m3[s3_i] = m3_new

                # Update scale 4
                obs_set = set(obs_idx.tolist())
                obs_pos = {int(c): m for m, c in enumerate(obs_idx)}
                for c in range(90):
                    n4 = 52 + c
                    l4 = P[parents[n4]] @ log_lp[n4 - 4]
                    if c in obs_set:
                        m = obs_pos[c]
                        r4 = yhat[m] - (tot[m] - m4[c])
                        iv4 = inv_var[m]
                        l4 += -0.5 * (E_sq[4] @ iv4 - 2.0 * (E[4] @ (iv4 * r4)))
                    P[n4] = softmax(l4)
                    m4_new = P[n4] @ E[4]
                    if c in obs_set:
                        tot[obs_pos[c]] += m4_new - m4[c]
                    m4[c] = m4_new

        self.p_r = P[0].copy()
        self.p_z = P[1:4].copy()
        self.p_u = qu.copy()

        # Compute A using independent-marginals expectation (valid, obeys Jensen & triangle!)
        anc = TOPO["ch_anc"]
        # Use exact expectation under product of marginals P[0]*P[z]*P[s2]*P[s3]*P[s4]
        # To keep it fast and exact for product-of-marginals:
        # Actually compute ||D|| or exact product-of-marginals via E
        e0 = P[0] @ self.E[0]
        e1 = P[1:4] @ self.E[1]
        e2 = P[4:16] @ self.E[2]
        e3 = P[16:52] @ self.E[3]
        e4 = P[52:142] @ self.E[4]
        D = e0[None, :] + e1[anc[:, 0]] + e2[anc[:, 1]] + e3[anc[:, 2]] + e4
        # Approximate E[||C||] via second-moment delta method clamped to [||D||, upper_bound]
        A = np.empty((90, 3), dtype=np.float64)
        for b in range(3):
            low = np.hypot(D[:, 2 * b], D[:, 2 * b + 1])
            # Upper bound
            ub = (
                (P[0] @ np.hypot(self.E[0][:, 2 * b], self.E[0][:, 2 * b + 1]))
                + (P[1:4] @ np.hypot(self.E[1][:, 2 * b], self.E[1][:, 2 * b + 1]))[anc[:, 0]]
                + (P[4:16] @ np.hypot(self.E[2][:, 2 * b], self.E[2][:, 2 * b + 1]))[anc[:, 1]]
                + (P[16:52] @ np.hypot(self.E[3][:, 2 * b], self.E[3][:, 2 * b + 1]))[anc[:, 2]]
                + (P[52:142] @ np.hypot(self.E[4][:, 2 * b], self.E[4][:, 2 * b + 1]))
            )
            # Variance under product of marginals
            var_x = (
                (P[0] @ (self.E[0][:, 2 * b] ** 2) - e0[2 * b] ** 2)
                + (P[1:4] @ (self.E[1][:, 2 * b] ** 2) - e1[:, 2 * b] ** 2)[anc[:, 0]]
                + (P[4:16] @ (self.E[2][:, 2 * b] ** 2) - e2[:, 2 * b] ** 2)[anc[:, 1]]
                + (P[16:52] @ (self.E[3][:, 2 * b] ** 2) - e3[:, 2 * b] ** 2)[anc[:, 2]]
                + (P[52:142] @ (self.E[4][:, 2 * b] ** 2) - e4[:, 2 * b] ** 2)
            )
            var_y = (
                (P[0] @ (self.E[0][:, 2 * b + 1] ** 2) - e0[2 * b + 1] ** 2)
                + (P[1:4] @ (self.E[1][:, 2 * b + 1] ** 2) - e1[:, 2 * b + 1] ** 2)[anc[:, 0]]
                + (P[4:16] @ (self.E[2][:, 2 * b + 1] ** 2) - e2[:, 2 * b + 1] ** 2)[anc[:, 1]]
                + (P[16:52] @ (self.E[3][:, 2 * b + 1] ** 2) - e3[:, 2 * b + 1] ** 2)[anc[:, 2]]
                + (P[52:142] @ (self.E[4][:, 2 * b + 1] ** 2) - e4[:, 2 * b + 1] ** 2)
            )
            rms = np.sqrt(np.maximum(low * low + np.maximum(var_x + var_y, 0.0), 0.0))
            A[:, b] = np.clip(0.5 * (low + rms), low, np.minimum(ub, 100.0))
        return P, A
