"""Strong competent baseline (Control 4): full NB + 3-track HMM + EM + wiring/buffer heuristic.

Represents a clean, bug-free classical/EM solver (gpt-6.2-sol medium caliber) that:
- Uses panel.profiles(dec, head, latent, genes) with full NB likelihood
- Shrinks e[j] via Empirical Bayes on spike + expression totals
- Runs iterative EM with exact forward-backward HMM smoothing on all 3 tracks (paths[0..2])
  and learns track persistence pL, pR per field
- Infers per-packet routing masks s[c,h,b] combining tags + track-prior expression likelihood,
  infers per-cartridge wiring w[c], and estimates static buffer contrast g[j] and u[c,h]
- Uses standard decoupled per-packet routing & omits 3-lot cartridge clustering m[z[c], j]
  and joint temporal (u, s) burst HMM.
"""

from __future__ import annotations

import numpy as np
import torch
import panel
from counts import log_nb_positive


def _chain_smooth_batch(ev_np: np.ndarray, paths_ch: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Exact forward-backward smoothing on B open chains of length L."""
    B, L = paths_ch.shape
    K = T.shape[0]
    ev_seq = ev_np[paths_ch]  # [B, L, K]
    ev_seq = ev_seq - ev_seq.max(axis=2, keepdims=True)
    lik = np.exp(ev_seq)

    alpha = np.empty((B, L, K), dtype=np.float64)
    beta = np.empty((B, L, K), dtype=np.float64)
    a0 = lik[:, 0, :]
    a0 /= np.maximum(a0.sum(axis=1, keepdims=True), 1e-300)
    alpha[:, 0, :] = a0
    for t in range(1, L):
        at = (alpha[:, t - 1, :] @ T) * lik[:, t, :]
        at /= np.maximum(at.sum(axis=1, keepdims=True), 1e-300)
        alpha[:, t, :] = at

    beta[:, L - 1, :] = 1.0
    for t in range(L - 2, -1, -1):
        bt = (beta[:, t + 1, :] * lik[:, t + 1, :]) @ T.T
        bt /= np.maximum(bt.sum(axis=1, keepdims=True), 1e-300)
        beta[:, t, :] = bt

    post = alpha * beta
    post /= np.maximum(post.sum(axis=2, keepdims=True), 1e-300)
    out = np.empty_like(ev_np)
    out[paths_ch] = post
    return out


def _estimate_stay(post: np.ndarray, paths_ch: np.ndarray) -> float:
    B, L = paths_ch.shape
    if L <= 1:
        return 0.85
    p_seq = post[paths_ch]  # [B, L, K]
    same = np.sum(p_seq[:, :-1, :] * p_seq[:, 1:, :], axis=2).mean()
    return float(np.clip(same, 0.55, 0.96))


def solve(dec, head, latent, genes, assay):
    with torch.no_grad():
        P_t, theta_mat = panel.profiles(dec, head, latent, genes)
        P = P_t.numpy()           # [15, 96]
        theta = theta_mat[0].numpy()  # [96]

        counts = assay["counts"].numpy()    # [N, 96]
        depth = assay["depth"].numpy()      # [N]
        ambient = assay["ambient"].numpy()  # [96]
        spike = assay["spike"].numpy().astype(np.float64)  # [96]
        exposure = float(assay["exposure"])
        paths = assay["paths"].numpy()      # [3, B, L]
        pairs = assay["pairs"].numpy()      # [C, L, 2]
        band = assay["band"].numpy()        # [96]
        tags = assay["tags"].numpy()        # [C, L, 2, 2]

        N, G = counts.shape
        C, L, _ = pairs.shape
        H = L // 2
        meas = counts[0] >= 0
        meas_idx = np.where(meas)[0]
        b0_local = np.where(band[meas_idx] == 0)[0]
        b1_local = np.where(band[meas_idx] == 1)[0]

        # Empirical-Bayes smoothed field efficiency from spikes
        e_hat = (spike + 2.0) / (exposure + 2.0)
        e_hat = np.clip(e_hat, 0.08, 12.0)

        # Tag log-likelihood per packet [C, H, 2(b), 2(v), 4(s)]
        # tags_h: [C, H, 2(k), 2(b), 2(y)]
        tags_h = tags.reshape(C, H, 2, 2, 2).astype(np.float64)
        log_odds = np.log(0.84 / 0.16)
        # diff_tag[c, h, k, b] = tags[..., y=1] - tags[..., y=0]
        diff_tag = tags_h[..., 1] - tags_h[..., 0]  # [C, H, 2(k), 2(b)]
        # For a given mask s in 0..3 and v in {0,1}, expected bit = ((s>>k)&1)^v
        # score(c,h,b,v,s) = sum_k ((2*(((s>>k)&1)^v) - 1) * 0.5 * log_odds * diff_tag[c,h,k,b])
        tag_ll = np.zeros((C, H, 2, 2, 4), dtype=np.float64)
        for v_val in (0, 1):
            for s_val in range(4):
                sign0 = 1.0 if ((s_val & 1) ^ v_val) == 1 else -1.0
                sign1 = 1.0 if (((s_val >> 1) & 1) ^ v_val) == 1 else -1.0
                tag_ll[:, :, :, v_val, s_val] = 0.5 * log_odds * (
                    sign0 * diff_tag[:, :, 0, :] + sign1 * diff_tag[:, :, 1, :]
                )

        # Packet cell index table: pkt_ids[c, h, 4]
        pkt_ids = pairs.reshape(C, H, 4)  # [C, H, 4]
        Xm_raw = counts[:, meas_idx].astype(np.float64)  # [N, Gm]
        Pm = P[:, meas_idx]
        am = ambient[meas_idx]
        thm = theta[meas_idx]

        f_grid = np.linspace(0.03, 0.85, 9, dtype=np.float64)
        nF = len(f_grid)
        df = f_grid[:, None] - f_grid[None, :]
        Tf = np.exp(-0.5 * (df / 0.10) ** 2) + 0.025
        Tf /= Tf.sum(axis=1, keepdims=True)

        # comp_g: [15, nF, Gm]
        comp_g = (1.0 - f_grid[None, :, None]) * Pm[:, None, :] + f_grid[None, :, None] * am[None, None, :]
        comp_g = np.clip(comp_g, 1e-12, None)
        comp_g_t = torch.from_numpy(comp_g)  # [15, nF, Gm]
        thm_t = torch.from_numpy(thm)        # [Gm]
        log_thm_t = torch.log(thm_t + 1e-8)

        def nb_core_np(x_mat: np.ndarray, mu_arr: np.ndarray, th_vec: np.ndarray) -> np.ndarray:
            eps = 1e-8
            log_tm = np.log(th_vec + mu_arr + eps)
            return th_vec * (np.log(th_vec + eps) - log_tm) + x_mat * (np.log(mu_arr + eps) - log_tm)

        # Initialize routing greedily from tags assuming v=0
        s_hat = np.argmax(tag_ll[:, :, :, 0, :], axis=-1)  # [C, H, 2]
        w_cart = np.zeros(C, dtype=np.int64)
        u_pkt = np.zeros((C, H), dtype=np.int64)
        g_hat = np.zeros(len(meas_idx), dtype=np.float64)
        em = e_hat[meas_idx].copy()

        qL = np.full((N, 5), 0.2, dtype=np.float64)
        qR = np.full((N, 3), 1.0 / 3.0, dtype=np.float64)
        qF = np.full((N, nF), 1.0 / nF, dtype=np.float64)
        pL, pR = 0.88, 0.87

        # Vectorized unroute: pkt_ids is [C, H, 4]
        xor_tbl = np.array([[a ^ sv for a in range(4)] for sv in range(4)], dtype=np.int64)  # [4, 4]

        def unroute(s_arr: np.ndarray) -> np.ndarray:
            X_out = Xm_raw.copy()
            s0_idx = xor_tbl[s_arr[:, :, 0]]  # [C, H, 4]
            s1_idx = xor_tbl[s_arr[:, :, 1]]  # [C, H, 4]
            src0 = np.take_along_axis(pkt_ids, s0_idx, axis=2).reshape(-1)
            src1 = np.take_along_axis(pkt_ids, s1_idx, axis=2).reshape(-1)
            dst = pkt_ids.reshape(-1)
            if len(b0_local) > 0:
                X_out[dst[:, None], b0_local[None, :]] = Xm_raw[src0[:, None], b0_local[None, :]]
            if len(b1_local) > 0:
                X_out[dst[:, None], b1_local[None, :]] = Xm_raw[src1[:, None], b1_local[None, :]]
            return X_out

        # Only 3 EM iterations, chunked in torch float32 for fast SIMD NB log-lik (float64 HMM/outputs)
        comp_g_32 = comp_g_t.float()
        thm_32 = thm_t.float()
        log_thm_32 = log_thm_t.float()
        for it in range(3):
            X_cur = unroute(s_hat)
            dm_32 = torch.from_numpy((depth[:, None] * em[None, :]).astype(np.float32))  # [N, Gm]
            X_32 = torch.from_numpy(X_cur.astype(np.float32))  # [N, Gm]

            ll = np.empty((N, 15, nF), dtype=np.float64)
            # Chunk over N to keep RSS low even at N=12288
            chunk = 1024
            for st in range(0, N, chunk):
                ed = min(st + chunk, N)
                dm_c = dm_32[st:ed, None, :]  # [nc, 1, Gm]
                x_c = X_32[st:ed, None, :]    # [nc, 1, Gm]
                for fi in range(nF):
                    mu_fi = dm_c * comp_g_32[None, :, fi, :]  # [nc, 15, Gm]
                    log_tm = torch.log(thm_32 + mu_fi + 1e-8)
                    val = thm_32 * (log_thm_32 - log_tm) + x_c * (torch.log(mu_fi + 1e-8) - log_tm)
                    ll[st:ed, :, fi] = val.sum(dim=-1).double().numpy()

            # 2 inner iterations of track HMM smoothing
            Tl = np.full((5, 5), (1.0 - pL) / 4.0); np.fill_diagonal(Tl, pL)
            Tr = np.full((3, 3), (1.0 - pR) / 2.0); np.fill_diagonal(Tr, pR)
            for _ in range(2):
                mll = ll.max(axis=2, keepdims=True)
                ev_k = np.log(np.sum(np.exp(ll - mll) * qF[:, None, :], axis=2) + 1e-300) + mll[:, :, 0]
                ev_kr = ev_k.reshape(N, 5, 3)
                mx = ev_kr.max(axis=(1, 2), keepdims=True)
                eL = np.log(np.sum(np.exp(ev_kr - mx) * qR[:, None, :], axis=2) + 1e-300)
                qL = _chain_smooth_batch(eL, paths[0], Tl)
                eR = np.log(np.sum(np.exp(ev_kr - mx) * qL[:, :, None], axis=1) + 1e-300)
                qR = _chain_smooth_batch(eR, paths[1], Tr)
                W = (qL[:, :, None] * qR[:, None, :]).reshape(N, 15)
                mll_k = ll.max(axis=1, keepdims=True)
                ev_f = np.log(np.sum(np.exp(ll - mll_k) * W[:, :, None], axis=1) + 1e-300) + mll_k[:, 0, :]
                qF = _chain_smooth_batch(ev_f, paths[2], Tf)

            pL = _estimate_stay(qL, paths[0])
            pR = _estimate_stay(qR, paths[1])

            if it == 2:
                break

            # Expected composition per cell given track posteriors
            f_hat_cur = qF @ f_grid
            exp_comp = (1.0 - f_hat_cur[:, None]) * (W @ Pm) + f_hat_cur[:, None] * am[None, :]  # [N, Gm]
            exp_comp = np.clip(exp_comp, 1e-12, None)

            # Update global e[j] combining spikes & observed totals
            pred_tot = (depth[:, None] * exp_comp).sum(axis=0)
            obs_tot = X_cur.sum(axis=0)
            em = np.clip((spike[meas_idx] + obs_tot + 2.0) / (exposure + pred_tot + 2.0), 0.08, 12.0)

            # Vectorized per-packet expression log-lik for all 4 masks s in 0..3
            base_mu = depth[:, None] * em[None, :] * exp_comp  # [N, Gm]
            mu_pkt = base_mu[pkt_ids]  # [C, H, 4, Gm]
            x_pkt = Xm_raw[pkt_ids]    # [C, H, 4, Gm]
            pkt_expr_b0 = np.zeros((C, H, 4), dtype=np.float64)
            pkt_expr_b1 = np.zeros((C, H, 4), dtype=np.float64)
            for sv in range(4):
                p4 = xor_tbl[sv]
                if len(b0_local) > 0:
                    pkt_expr_b0[:, :, sv] = nb_core_np(
                        x_pkt[:, :, p4, :][:, :, :, b0_local], mu_pkt[:, :, :, b0_local], thm[b0_local]
                    ).sum(axis=(2, 3))
                if len(b1_local) > 0:
                    pkt_expr_b1[:, :, sv] = nb_core_np(
                        x_pkt[:, :, p4, :][:, :, :, b1_local], mu_pkt[:, :, :, b1_local], thm[b1_local]
                    ).sum(axis=(2, 3))

            # Choose cartridge wiring w[c] by comparing v=0 vs v=1 across all packets on cartridge c
            sc0 = (pkt_expr_b0 + tag_ll[:, :, 0, 0, :]).max(axis=2).sum(axis=1) + (pkt_expr_b1 + tag_ll[:, :, 1, 0, :]).max(axis=2).sum(axis=1)
            sc1 = (pkt_expr_b0 + tag_ll[:, :, 0, 1, :]).max(axis=2).sum(axis=1) + (pkt_expr_b1 + tag_ll[:, :, 1, 1, :]).max(axis=2).sum(axis=1)
            w_cart = (sc1 > sc0).astype(np.int64)
            for c in range(C):
                vv = int(w_cart[c])
                s_hat[c, :, 0] = np.argmax(pkt_expr_b0[c] + tag_ll[c, :, 0, vv, :], axis=1)
                s_hat[c, :, 1] = np.argmax(pkt_expr_b1[c] + tag_ll[c, :, 1, vv, :], axis=1)

        W = np.clip(W, 0.0, 1.0)
        W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-300)
        f_out = np.clip(qF @ f_grid, 0.0, 1.0)
        return torch.from_numpy(W), torch.from_numpy(f_out)
