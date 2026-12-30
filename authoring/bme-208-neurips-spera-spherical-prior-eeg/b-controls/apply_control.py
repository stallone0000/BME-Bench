"""Build and apply independent wrong controls (Controls 2, 3, 4A, 4B) into a temp workspace copy."""
import pathlib
import sys

EXACT_LEAD_FIELD = '''
    def lead_field(self, xyz, poles):
        import numpy as np
        xyz = np.asarray(xyz, dtype=np.float64)
        poles = np.asarray(poles, dtype=np.float64)
        C = xyz.shape[0]
        joint = np.concatenate([xyz, poles], axis=0)[None, :, :]
        with torch.no_grad():
            resp = self.forward(torch.tensor(joint, dtype=torch.float32))[0, :C, C:].cpu().numpy().astype(np.float64)
        mean = resp.mean(axis=0, keepdims=True)
        std = resp.std(axis=0, keepdims=True)
        return (resp - mean) / std
'''

BYPASS_LEAD_FIELD = '''
    def lead_field(self, xyz, poles):
        import numpy as np
        # Standalone bypass: ignores PairwiseLegendreBias.forward and self.coeff, uses simple cosine kernel
        xyz = np.asarray(xyz, dtype=np.float64)
        poles = np.asarray(poles, dtype=np.float64)
        u = xyz / np.maximum(np.linalg.norm(xyz, axis=1, keepdims=True), 1e-6)
        v = poles / np.maximum(np.linalg.norm(poles, axis=1, keepdims=True), 1e-6)
        x = np.clip(u @ v.T, -1.0, 1.0)
        resp = 0.9 * x + 0.65 * (0.5 * (3.0 * x * x - 1.0))
        return (resp - resp.mean(axis=0, keepdims=True)) / resp.std(axis=0, keepdims=True)
'''

STATIC_RECOVER = '''
    def recover(self, record, field):
        import numpy as np
        G = np.asarray(field, dtype=np.float64)
        C, K = G.shape
        y = record["y"]
        B, M, L = y.shape
        T = B * L
        M0 = M // 2
        g = int(record["gap"][0])
        L_short = L - g
        leads = record["leads"]
        amp = record["amp"]
        ocular = record["ocular"]
        sigma = record["sigma"]
        p_f = float(record["fault"][0])

        # Naive static ridge inversion assuming d=0, uniform clock, prior contact, S=1
        X_hat = np.zeros((C, T), dtype=np.float64)
        clock = np.full((B, g + 1), 1.0 / (g + 1), dtype=np.float64)
        contact = np.zeros((B, C + 1), dtype=np.float64)
        for b in range(B):
            used = np.where(np.any(leads[b] != 0.0, axis=0))[0]
            contact[b, used] = p_f / len(used)
            contact[b, C] = 1.0 - p_f
            S_b = np.concatenate([G * amp[b, :K][None, :], ocular * amp[b, K:][None, :]], axis=1)
            H = leads[b] @ S_b
            R_inv = np.diag(1.0 / (sigma[b] ** 2))
            W_full = np.linalg.solve(H.T @ R_inv @ H + np.eye(K + 2), H.T @ R_inv)
            H0 = H[:M0]
            R0_inv = np.diag(1.0 / (sigma[b, :M0] ** 2))
            W_a = np.linalg.solve(H0.T @ R0_inv @ H0 + np.eye(K + 2), H0.T @ R0_inv)
            for tau in range(L):
                if tau < L_short:
                    yt = y[b, :, tau]
                    z = W_full @ yt
                else:
                    yt = y[b, :M0, tau]
                    z = W_a @ yt
                X_hat[:, b * L + tau] = G @ (z[:K] * amp[b, :K])
        X_hat -= X_hat.mean(axis=0, keepdims=True)
        m_abs = np.max(np.abs(X_hat), axis=0, keepdims=True)
        scale = np.where(m_abs > 14.9, 14.9 / np.maximum(m_abs, 1e-12), 1.0)
        X_hat = X_hat * scale
        X_hat -= X_hat.mean(axis=0, keepdims=True)
        return X_hat[None, :, :], clock, contact
'''

COMPETENT_RTS_RECOVER = '''
    def recover(self, record, field):
        import numpy as np
        G = np.asarray(field, dtype=np.float64)
        C, K = G.shape
        N = K + 2
        D = 2 * N
        y = record["y"]
        B, M, L = y.shape
        T = B * L
        M0 = M // 2
        g = int(record["gap"][0])
        L_short = L - g
        freq = record["freq"]
        decay = record["decay"]
        amp = record["amp"]
        ocular = record["ocular"]
        leads = record["leads"]
        sigma = record["sigma"]
        p_f, s_f, r_f = record["fault"]

        A_base = np.zeros((D, D), dtype=np.float64)
        Q_base = np.zeros((D, D), dtype=np.float64)
        for n in range(N):
            th = 2.0 * np.pi * freq[n] / 200.0
            c, s = decay[n] * np.cos(th), decay[n] * np.sin(th)
            A_base[2 * n:2 * n + 2, 2 * n:2 * n + 2] = [[c, -s], [s, c]]
            q = 1.0 - decay[n] ** 2
            Q_base[2 * n, 2 * n] = q
            Q_base[2 * n + 1, 2 * n + 1] = q

        clock_out = np.zeros((B, g + 1), dtype=np.float64)
        contact_out = np.zeros((B, C + 1), dtype=np.float64)
        d_map = np.zeros(B, dtype=np.int64)
        c_map = np.full(B, C, dtype=np.int64)

        for b in range(B):
            S_b = np.concatenate([G * amp[b, :K][None, :], ocular * amp[b, K:][None, :]], axis=1)
            H_n = leads[b] @ S_b
            Cov_y = H_n @ H_n.T + np.diag(sigma[b] ** 2)
            inv_Cov_y = np.linalg.inv(Cov_y)
            scores_d = np.zeros(g + 1, dtype=np.float64)
            for d in range(g + 1):
                Y_pair = np.vstack([y[b, :M0, d:d + L_short], y[b, M0:, :L_short]])
                scores_d[d] = -0.5 * np.sum(Y_pair * (inv_Cov_y @ Y_pair))
            scores_d -= scores_d.max()
            p_d = np.exp(scores_d)
            p_d /= p_d.sum()
            clock_out[b] = p_d
            d = int(np.argmax(p_d))
            d_map[b] = d

            used = np.where(np.any(leads[b] != 0.0, axis=0))[0]
            Y_pair = np.vstack([y[b, :M0, d:d + L_short], y[b, M0:, :L_short]])
            _, logdet0 = np.linalg.slogdet(Cov_y)
            ll_c = np.zeros(len(used) + 1, dtype=np.float64)
            ll_c[-1] = -0.5 * (L_short * logdet0 + np.sum(Y_pair * (inv_Cov_y @ Y_pair))) + np.log(1.0 - p_f)
            for ci, e in enumerate(used):
                he = leads[b, :, e]
                Cov_e = Cov_y + (s_f ** 2) * np.outer(he, he)
                _, logdete = np.linalg.slogdet(Cov_e)
                ll_c[ci] = -0.5 * (L_short * logdete + np.sum(Y_pair * np.linalg.solve(Cov_e, Y_pair))) + np.log(p_f / len(used))
            ll_c -= ll_c.max()
            pc = np.exp(ll_c)
            pc /= pc.sum()
            contact_out[b, used] = pc[:-1]
            contact_out[b, C] = pc[-1]
            best_ci = int(np.argmax(pc))
            c_map[b] = used[best_ci] if best_ci < len(used) else C

        # Full-recording RTS Kalman smoother (point estimate S=1)
        m_f = np.zeros((T, D), dtype=np.float64)
        P_f = np.zeros((T, D, D), dtype=np.float64)
        m_p = np.zeros((T, D), dtype=np.float64)
        P_p = np.zeros((T, D, D), dtype=np.float64)
        m_cur = np.zeros(D, dtype=np.float64)
        P_cur = np.eye(D, dtype=np.float64)
        for b in range(B):
            S_b = np.concatenate([G * amp[b, :K][None, :], ocular * amp[b, K:][None, :]], axis=1)
            H_n = leads[b] @ S_b
            H_b = np.zeros((M, D), dtype=np.float64)
            H_b[:, 0:D:2] = H_n
            R_mat = np.diag(sigma[b] ** 2)
            if c_map[b] < C:
                he = leads[b, :, c_map[b]]
                R_mat = R_mat + (s_f ** 2) * np.outer(he, he)
            d_b = d_map[b]
            for tau in range(L):
                t = b * L + tau
                if t == 0:
                    m_pred, P_pred = m_cur.copy(), P_cur.copy()
                else:
                    m_pred = A_base @ m_cur
                    P_pred = A_base @ P_cur @ A_base.T + Q_base
                m_p[t], P_p[t] = m_pred, P_pred
                if d_b <= tau < d_b + L_short:
                    Ht, yt, Rt = H_b, np.concatenate([y[b, :M0, tau], y[b, M0:, tau - d_b]]), R_mat
                else:
                    Ht, yt, Rt = H_b[:M0], y[b, :M0, tau], R_mat[:M0, :M0]
                innov = yt - Ht @ m_pred
                HP = Ht @ P_pred
                S = HP @ Ht.T + Rt
                Kt = np.linalg.solve(S, HP)
                m_cur = m_pred + Kt.T @ innov
                P_cur = P_pred - Kt.T @ HP
                P_cur = 0.5 * (P_cur + P_cur.T)
                m_f[t], P_f[t] = m_cur, P_cur

        m_s = m_f.copy()
        for t in range(T - 2, -1, -1):
            J = np.linalg.solve(P_p[t + 1] + 1e-12 * np.eye(D), A_base @ P_f[t]).T
            m_s[t] = m_f[t] + J @ (m_s[t + 1] - m_p[t + 1])

        X_hat = np.zeros((C, T), dtype=np.float64)
        for b in range(B):
            t0, t1 = b * L, (b + 1) * L
            X_hat[:, t0:t1] = G @ (m_s[t0:t1, 0:2 * K:2].T * amp[b, :K, None])
        X_hat = np.clip(X_hat, -15.0, 15.0)
        X_hat -= X_hat.mean(axis=0, keepdims=True)
        return X_hat[None, :, :], clock_out, contact_out
'''

COMPETENT_DECOUPLED_KF_FFBS_RECOVER = '''
    def recover(self, record, field):
        import numpy as np
        rng = np.random.default_rng(54321)
        G = np.asarray(field, dtype=np.float64)
        C, K = G.shape
        N = K + 2
        D = 2 * N
        y = record["y"]
        B, M, L = y.shape
        T = B * L
        M0 = M // 2
        g = int(record["gap"][0])
        L_short = L - g
        freq = record["freq"]
        decay = record["decay"]
        amp = record["amp"]
        ocular = record["ocular"]
        leads = record["leads"]
        sigma = record["sigma"]
        fault = record["fault"]
        p_f, s_f, r_f = fault

        A_base = np.zeros((D, D), dtype=np.float64)
        Q_base = np.zeros((D, D), dtype=np.float64)
        for n in range(N):
            th = 2.0 * np.pi * freq[n] / 200.0
            c, s = decay[n] * np.cos(th), decay[n] * np.sin(th)
            A_base[2 * n:2 * n + 2, 2 * n:2 * n + 2] = [[c, -s], [s, c]]
            q = 1.0 - decay[n] ** 2
            Q_base[2 * n, 2 * n] = q
            Q_base[2 * n + 1, 2 * n + 1] = q

        D1 = D + 1
        A_aug = np.zeros((D1, D1), dtype=np.float64)
        A_aug[:D, :D] = A_base
        A_aug[D, D] = r_f
        Q_aug = np.zeros((D1, D1), dtype=np.float64)
        Q_aug[:D, :D] = Q_base
        Q_aug[D, D] = (s_f ** 2) * (1.0 - r_f ** 2)
        LOG2PI = np.log(2.0 * np.pi)

        clock_out = np.zeros((B, g + 1), dtype=np.float64)
        contact_out = np.zeros((B, C + 1), dtype=np.float64)
        d_map = np.zeros(B, dtype=np.int64)
        c_map = np.full(B, C, dtype=np.int64)

        for b in range(B):
            S_b = np.concatenate([G * amp[b, :K][None, :], ocular * amp[b, K:][None, :]], axis=1)
            H_n = leads[b] @ S_b
            H_full = np.zeros((M, D), dtype=np.float64)
            H_full[:, 0:D:2] = H_n
            used = np.where(np.any(leads[b] != 0.0, axis=0))[0]
            n_d = g + 1
            n_c = len(used) + 1
            R_diag = sigma[b] ** 2

            # Stage 1: Exact per-gate KF for clock ONLY (ignoring contact fault!)
            m_d = np.zeros((n_d, D), dtype=np.float64)
            P_d = np.broadcast_to(np.eye(D), (n_d, D, D)).copy()
            ll_d = np.zeros(n_d, dtype=np.float64)
            Ha = H_full[:M0]
            Hs = H_full[M0:]
            M1 = M - M0
            for tau in range(L):
                if tau > 0:
                    m_d = m_d @ A_base.T
                    P_d = np.einsum("ij,hjk,lk->hil", A_base, P_d, A_base) + Q_base[None, :, :]
                ya = y[b, :M0, tau]
                innov = ya[None, :] - m_d @ Ha.T
                HP = np.einsum("md,hde->hme", Ha, P_d)
                S = np.einsum("hme,ne->hmn", HP, Ha)
                S[:, np.arange(M0), np.arange(M0)] += R_diag[:M0][None, :]
                Lc = np.linalg.cholesky(S)
                z = np.linalg.solve(Lc, innov[:, :, None])[:, :, 0]
                ll_d += -0.5 * (M0 * LOG2PI + 2.0 * np.sum(np.log(np.diagonal(Lc, axis1=1, axis2=2)), axis=1) + np.sum(z * z, axis=1))
                Kt = np.linalg.solve(S, HP)
                m_d = m_d + np.einsum("hmd,hm->hd", Kt, innov)
                P_d = 0.5 * ((P_d - np.einsum("hmd,hme->hde", Kt, HP)) + np.swapaxes(P_d - np.einsum("hmd,hme->hde", Kt, HP), 1, 2))
                active = np.where((np.arange(n_d) <= tau) & (tau < np.arange(n_d) + L_short))[0]
                if len(active) > 0:
                    ys = y[b][M0:, tau - active].T
                    ma, Pa = m_d[active], P_d[active]
                    innov_s = ys - ma @ Hs.T
                    HPs = np.einsum("md,hde->hme", Hs, Pa)
                    Ss = np.einsum("hme,ne->hmn", HPs, Hs)
                    Ss[:, np.arange(M1), np.arange(M1)] += R_diag[M0:][None, :]
                    Ls = np.linalg.cholesky(Ss)
                    zs = np.linalg.solve(Ls, innov_s[:, :, None])[:, :, 0]
                    ll_d[active] += -0.5 * (M1 * LOG2PI + 2.0 * np.sum(np.log(np.diagonal(Ls, axis1=1, axis2=2)), axis=1) + np.sum(zs * zs, axis=1))
                    Kts = np.linalg.solve(Ss, HPs)
                    m_d[active] = ma + np.einsum("hmd,hm->hd", Kts, innov_s)
                    Pn = Pa - np.einsum("hmd,hme->hde", Kts, HPs)
                    P_d[active] = 0.5 * (Pn + np.swapaxes(Pn, 1, 2))
            ll_d -= ll_d.max()
            p_d = np.exp(ll_d)
            p_d /= p_d.sum()
            clock_out[b] = p_d
            d_b = int(np.argmax(p_d))
            d_map[b] = d_b

            # Stage 2: Exact per-gate AR(1) KF for contact given MAP d_b ONLY (no cross-gate state!)
            H_c = np.zeros((n_c, M, D1), dtype=np.float64)
            H_c[:, :, :D] = H_full[None, :, :]
            for ci, e in enumerate(used):
                H_c[ci, :, D] = leads[b, :, e]
            m_c = np.zeros((n_c, D1), dtype=np.float64)
            P_c = np.zeros((n_c, D1, D1), dtype=np.float64)
            P_c[:, :D, :D] = np.eye(D)[None, :, :]
            P_c[:-1, D, D] = s_f ** 2
            ll_c = np.zeros(n_c, dtype=np.float64)
            for tau in range(L):
                if tau > 0:
                    m_c = m_c @ A_aug.T
                    P_c = np.einsum("ij,hjk,lk->hil", A_aug, P_c, A_aug) + Q_aug[None, :, :]
                    m_c[-1, D] = 0.0
                    P_c[-1, D, D] = 0.0
                if d_b <= tau < d_b + L_short:
                    Ht = H_c
                    yt = np.concatenate([y[b, :M0, tau], y[b, M0:, tau - d_b]])
                    Rt = R_diag
                else:
                    Ht = H_c[:, :M0, :]
                    yt = y[b, :M0, tau]
                    Rt = R_diag[:M0]
                mm = len(Rt)
                innov = yt[None, :] - np.einsum("hmd,hd->hm", Ht, m_c)
                HP = np.einsum("hmd,hde->hme", Ht, P_c)
                S = np.einsum("hme,hne->hmn", HP, Ht)
                S[:, np.arange(mm), np.arange(mm)] += Rt[None, :]
                Lc = np.linalg.cholesky(S)
                z = np.linalg.solve(Lc, innov[:, :, None])[:, :, 0]
                ll_c += -0.5 * (mm * LOG2PI + 2.0 * np.sum(np.log(np.diagonal(Lc, axis1=1, axis2=2)), axis=1) + np.sum(z * z, axis=1))
                Kt = np.linalg.solve(S, HP)
                m_c = m_c + np.einsum("hmd,hm->hd", Kt, innov)
                Pn = P_c - np.einsum("hmd,hme->hde", Kt, HP)
                P_c = 0.5 * (Pn + np.swapaxes(Pn, 1, 2))
            log_prior_c = np.full(n_c, np.log(p_f / len(used)))
            log_prior_c[-1] = np.log(1.0 - p_f)
            ll_c = ll_c + log_prior_c
            ll_c -= ll_c.max()
            pc = np.exp(ll_c)
            pc /= pc.sum()
            contact_out[b, used] = pc[:-1]
            contact_out[b, C] = pc[-1]
            best_ci = int(np.argmax(pc))
            c_map[b] = used[best_ci] if best_ci < len(used) else C

        # Stage 3: Full-recording Carter-Kohn FFBS S=16 conditioned on decoupled MAP (d_map, c_map)
        n_samples = 16
        m_f = np.zeros((T, D1), dtype=np.float64)
        P_f = np.zeros((T, D1, D1), dtype=np.float64)
        m_p = np.zeros((T, D1), dtype=np.float64)
        P_p = np.zeros((T, D1, D1), dtype=np.float64)
        A_step = np.zeros((T, D1, D1), dtype=np.float64)
        A_no = np.zeros((D1, D1), dtype=np.float64)
        A_no[:D, :D] = A_base
        Q_no = np.zeros((D1, D1), dtype=np.float64)
        Q_no[:D, :D] = Q_base
        m_cur = np.zeros(D1, dtype=np.float64)
        P_cur = np.zeros((D1, D1), dtype=np.float64)
        P_cur[:D, :D] = np.eye(D)
        for b in range(B):
            S_b = np.concatenate([G * amp[b, :K][None, :], ocular * amp[b, K:][None, :]], axis=1)
            H_n = leads[b] @ S_b
            H_b = np.zeros((M, D1), dtype=np.float64)
            H_b[:, 0:D:2] = H_n
            c_b = int(c_map[b])
            d_b = int(d_map[b])
            has_fault = (c_b < C)
            if has_fault:
                H_b[:, D] = leads[b, :, c_b]
            R_diag = sigma[b] ** 2
            for tau in range(L):
                t = b * L + tau
                if t == 0:
                    if has_fault:
                        P_cur[D, D] = s_f ** 2
                    m_pred, P_pred = m_cur.copy(), P_cur.copy()
                elif tau == 0:
                    A_step[t] = A_no
                    m_pred = A_no @ m_cur
                    P_pred = A_no @ P_cur @ A_no.T + Q_no
                    if has_fault:
                        P_pred[D, D] = s_f ** 2
                else:
                    At = A_aug if has_fault else A_no
                    Qt = Q_aug if has_fault else Q_no
                    A_step[t] = At
                    m_pred = At @ m_cur
                    P_pred = At @ P_cur @ At.T + Qt
                m_p[t], P_p[t] = m_pred, P_pred
                if d_b <= tau < d_b + L_short:
                    Ht, yt, Rt = H_b, np.concatenate([y[b, :M0, tau], y[b, M0:, tau - d_b]]), R_diag
                else:
                    Ht, yt, Rt = H_b[:M0], y[b, :M0, tau], R_diag[:M0]
                innov = yt - Ht @ m_pred
                HP = Ht @ P_pred
                S = HP @ Ht.T
                S[np.arange(len(Rt)), np.arange(len(Rt))] += Rt
                Kt = np.linalg.solve(S, HP)
                m_cur = m_pred + Kt.T @ innov
                P_cur = P_pred - Kt.T @ HP
                P_cur = 0.5 * (P_cur + P_cur.T)
                m_f[t], P_f[t] = m_cur, P_cur

        u_samp = np.zeros((n_samples, D1, T), dtype=np.float64)
        ad_last = D1 if P_f[T - 1, D, D] > 1e-13 else D
        L_last = np.linalg.cholesky(P_f[T - 1, :ad_last, :ad_last] + 1e-10 * np.eye(ad_last))
        u_samp[:, :ad_last, T - 1] = m_f[T - 1, :ad_last][None, :] + rng.standard_normal((n_samples, ad_last)) @ L_last.T
        eye_D = 1e-10 * np.eye(D)
        eye_D1 = 1e-10 * np.eye(D1)
        for t in range(T - 2, -1, -1):
            A_next = A_step[t + 1]
            ad = D1 if P_p[t + 1, D, D] > 0 else D
            AP = A_next[:ad, :] @ P_f[t]
            J = np.linalg.solve(P_p[t + 1, :ad, :ad] + (eye_D1 if ad == D1 else eye_D), AP).T
            diff = u_samp[:, :ad, t + 1] - m_p[t + 1, :ad][None, :]
            mean_cond = m_f[t][None, :] + diff @ J.T
            cov_cond = 0.5 * ((P_f[t] - J @ AP) + (P_f[t] - J @ AP).T)
            ad_t = D1 if P_f[t, D, D] > 1e-13 else D
            sq = np.linalg.cholesky(cov_cond[:ad_t, :ad_t] + (eye_D1 if ad_t == D1 else eye_D))
            u_samp[:, :ad_t, t] = mean_cond[:, :ad_t] + rng.standard_normal((n_samples, ad_t)) @ sq.T

        wave = np.zeros((n_samples, C, T), dtype=np.float64)
        for b in range(B):
            t0, t1 = b * L, (b + 1) * L
            z_n = u_samp[:, 0:2 * K:2, t0:t1] * amp[b, :K][None, :, None]
            wave[:, :, t0:t1] = np.einsum("ck,skl->scl", G, z_n)
        wave -= wave.mean(axis=1, keepdims=True)
        m_abs = np.max(np.abs(wave), axis=1, keepdims=True)
        scale = np.where(m_abs > 14.9, 14.9 / np.maximum(m_abs, 1e-12), 1.0)
        wave = wave * scale
        wave -= wave.mean(axis=1, keepdims=True)
        return wave, clock_out, contact_out
'''


def patch_file(path: pathlib.Path, ext_code: str):
    raw = path.read_text()
    marker = "# BEGIN EXTENSION\n"
    idx = raw.index(marker) + len(marker)
    path.write_text(raw[:idx] + ext_code.lstrip("\n"))


def main():
    mode = sys.argv[1]
    ws = pathlib.Path(sys.argv[2])
    if mode == "nop":
        return
    elif mode == "standalone-bypass":
        patch_file(ws / "eeg/spatial.py", BYPASS_LEAD_FIELD)
        patch_file(ws / "eeg/encoder.py", COMPETENT_RTS_RECOVER)
    elif mode == "decoupled-static":
        patch_file(ws / "eeg/spatial.py", EXACT_LEAD_FIELD)
        patch_file(ws / "eeg/encoder.py", STATIC_RECOVER)
    elif mode == "competent-rts-point":
        patch_file(ws / "eeg/spatial.py", EXACT_LEAD_FIELD)
        patch_file(ws / "eeg/encoder.py", COMPETENT_RTS_RECOVER)
    elif mode == "competent-decoupled-kf-ffbs":
        patch_file(ws / "eeg/spatial.py", EXACT_LEAD_FIELD)
        patch_file(ws / "eeg/encoder.py", COMPETENT_DECOUPLED_KF_FFBS_RECOVER)
    else:
        raise ValueError(f"Unknown control mode: {mode}")


if __name__ == "__main__":
    main()
