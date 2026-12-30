        import numpy as np
        # Strong competent classical baseline:
        # - Spatial covariance whitening from quiet[:, :1240] (high-pass detrended)
        # - Robust IRLS (Huber) pilot calibration on switched banks, preserving unswitched banks
        # - Whitened matched-filter beat detection with DP spacing (108..235)
        # - Sub-sample quadratic timing refinement for c0 and c1
        # - Per-beat joint linear LS for orientation p and (a0, a1)
        # - Greedy single-pass reflection subtraction in [c0+43, c0+68]
        # (Deliberately omits spatiotemporal Gaussian noise whitening, epoch-wide |dp|<=0.29 MAP/DP,
        #  and joint nonlinear Gauss-Newton/IRLS over burst outliers & overlapping reflection+vib1)
        if not hasattr(self, "_ep"):
            self._ep = 0
            self._G = np.ones((2, 5), dtype=np.float64)
            self._F = np.zeros((2, 5), dtype=np.float64)
        ep = self._ep
        self._ep += 1
        switched = ((0, 1, 2, 3, 4), (0, 2), (1, 3), (0, 4))[ep % 4]

        K = kernel
        K_prev = np.zeros_like(K); K_prev[..., 1:] = K[..., :-1]
        K_next = np.zeros_like(K); K_next[..., :-1] = K[..., 1:]
        dK = 0.5 * (K_prev - K_next)

        # Remove slow sinusoidal drift via moving average subtraction (window 121)
        def detrend_ma(arr):
            T = arr.shape[1]
            win = min(121, T)
            cs = np.cumsum(np.pad(arr, ((0, 0), (1, 0))), axis=1)
            idx = np.arange(T)
            lo = np.maximum(0, idx - win // 2)
            hi = np.minimum(T, idx + (win - win // 2))
            ma = (cs[:, hi] - cs[:, lo]) / (hi - lo)[None, :]
            return arr - ma

        q_clean = detrend_ma(quiet[:, :1240])
        cov = (q_clean @ q_clean.T) / q_clean.shape[1]
        cov += 1e-3 * np.eye(50)
        W = np.linalg.inv(cov)  # Spatial precision matrix (50, 50)
        diag_var = np.diag(cov)

        # Robust Huber-IRLS calibration on switched banks
        p1 = quiet[:, 1248:1313] - np.mean(quiet[:, 1210:1245], axis=1, keepdims=True)
        p2 = quiet[:, 1448:1513] - np.mean(quiet[:, 1410:1445], axis=1, keepdims=True)
        y0 = (p1 + p2) / 2.4
        y1 = (p1 - p2) / 2.4
        for j in switched:
            sl = slice(j * 10, (j + 1) * 10)
            inv_v = 1.0 / np.maximum(diag_var[sl], 0.1)
            for b, yb in ((0, y0[sl]), (1, y1[sl])):
                k0 = K[b, 0, sl]
                dk0 = dK[b, 0, sl]
                w_ch = inv_v.copy()
                c_vec = np.array([1.0, 0.0], dtype=np.float64)
                for _ in range(6):
                    sw = np.sqrt(w_ch)[:, None]
                    X = np.stack([(k0 * sw).ravel(), (dk0 * sw).ravel()], axis=1)
                    y_w = (yb * sw).ravel()
                    c_vec, *_ = np.linalg.lstsq(X, y_w, rcond=None)
                    res = yb - (c_vec[0] * k0 + c_vec[1] * dk0)
                    ch_rms = np.sqrt(np.mean(res * res, axis=1))
                    med = float(np.median(ch_rms)) + 1e-6
                    scale = np.minimum(1.0, (1.8 * med) / np.maximum(ch_rms, 1e-6))
                    w_ch = inv_v * (scale ** 2)
                g = float(np.clip(c_vec[0], 0.68, 1.32))
                f = float(np.clip(c_vec[1] / max(g, 1e-6), -0.72, 0.72))
                self._G[b, j] = g
                self._F[b, j] = f

        bank_of = np.arange(50) // 10
        H = self._G[:, bank_of][:, None, :, None] * (K + self._F[:, bank_of][:, None, :, None] * dK)

        # Detrend radar and spatially whiten
        rad = detrend_ma(radar)
        N = rad.shape[1]
        W_rad = W @ rad  # (50, N)

        # Fast FFT cross-correlation with H[0, 0] and H[1, 0]
        def xcorr_template(sig_w, tmpl):
            # sum_ch sum_lag sig_w[ch, t+lag] * tmpl[ch, lag+32]
            L_fft = 1 << int(np.ceil(np.log2(N + 65)))
            S = np.fft.rfft(sig_w, n=L_fft, axis=1)
            T_f = np.fft.rfft(tmpl[:, ::-1], n=L_fft, axis=1)
            cc = np.fft.irfft(np.sum(S * T_f, axis=0), n=L_fft)
            return cc[32 : 32 + N]

        cc0 = xcorr_template(W_rad, H[0, 0])
        cc1 = xcorr_template(W_rad, H[1, 0])
        e0 = float(np.sum(H[0, 0] * (W @ H[0, 0])))
        e1 = float(np.sum(H[1, 0] * (W @ H[1, 0])))

        # Combined beat score: peak of vib0 + max vib1 in [38, 76] samples later
        comb = np.full(N, -1e12, dtype=np.float64)
        for t in range(85, N - 115):
            v0 = cc0[t] / max(e0, 1e-6)
            v1 = float(np.max(cc1[t + 38 : min(N - 32, t + 77)])) / max(e1, 1e-6)
            comb[t] = max(0.0, v0) * np.sqrt(e0) + max(0.0, v1) * np.sqrt(e1)

        # Dynamic programming to pick `count` beats with spacing in [98, 248]
        cnt = int(count)
        if cnt == 1:
            peaks = [int(np.argmax(comb))]
        else:
            # Allow narrower/wider margins for arbitrary smoke count=4
            min_sp = 98 if N > 1200 else 90
            max_sp = 248 if N > 1200 else max(min_sp + 50, N // max(1, cnt - 1))
            dp = np.full((cnt, N), -1e15, dtype=np.float64)
            prev = np.full((cnt, N), -1, dtype=np.int32)
            t_lo = 85 if N > 1200 else 40
            t_hi = N - 115 if N > 1200 else N - 40
            if t_hi <= t_lo:
                peaks = list(np.linspace(40, max(41, N - 40), cnt).astype(int))
            else:
                dp[0, t_lo:t_hi] = comb[t_lo:t_hi]
                for k in range(1, cnt):
                    for t in range(t_lo + k * min_sp, t_hi):
                        lo = max(t_lo, t - max_sp)
                        hi = min(t_hi, t - min_sp + 1)
                        if lo >= hi:
                            continue
                        seg = dp[k - 1, lo:hi]
                        bi = int(np.argmax(seg))
                        if seg[bi] > -1e14:
                            dp[k, t] = seg[bi] + comb[t]
                            prev[k, t] = lo + bi
                end_t = int(np.argmax(dp[cnt - 1]))
                if dp[cnt - 1, end_t] < -1e13:
                    peaks = list(np.linspace(110, max(120, N - 140), cnt).astype(int))
                else:
                    peaks = [0] * cnt
                    cur = end_t
                    for k in range(cnt - 1, -1, -1):
                        peaks[k] = cur
                        cur = int(prev[k, cur])

        # Helper to evaluate fractional shifted template
        def frac_H(b, m, center):
            j = int(np.floor(center))
            f = center - j
            return j, (1.0 - f), f

        def refine_peak(cc_arr, idx):
            if 1 <= idx < len(cc_arr) - 1:
                y_m, y_0, y_p = cc_arr[idx - 1], cc_arr[idx], cc_arr[idx + 1]
                denom = (y_m - 2.0 * y_0 + y_p)
                if denom < -1e-12:
                    delta = 0.5 * (y_m - y_p) / denom
                    return float(idx + np.clip(delta, -0.5, 0.5))
            return float(idx)

        def eval_win(sig, center):
            j = int(np.floor(center))
            f = center - j
            w0 = sig[:, max(0, j - 32) : min(N, j + 33)]
            w1 = sig[:, max(0, j - 31) : min(N, j + 34)]
            if w0.shape[1] != 65 or w1.shape[1] != 65:
                return None
            return (1.0 - f) * w0 + f * w1

        # Precompute whitened templates
        WH = np.einsum("ij,bmjt->bmit", W, H)

        rows = []
        for idx0 in peaks:
            c0 = refine_peak(cc0, idx0)
            s_lo = max(35, int(round(c0)) + 36)
            s_hi = min(N - 36, int(round(c0)) + 78)
            if s_lo >= s_hi:
                rows.append((c0, c0 + 56.0, 1.0, 0.7))
                continue
            idx1 = s_lo + int(np.argmax(cc1[s_lo:s_hi]))
            c1 = refine_peak(cc1, idx1)

            # Extract windows around c0 and c1 and jointly fit (a0, p0, a1, p1)
            win0 = eval_win(rad, c0)
            win1 = eval_win(rad, c1)
            if win0 is None or win1 is None:
                rows.append((c0, c1, 1.0, 0.7))
                continue

            # Fit [H00, H01] to win0
            G0 = np.array([
                [np.sum(H[0, 0] * WH[0, 0]), np.sum(H[0, 0] * WH[0, 1])],
                [np.sum(H[0, 1] * WH[0, 0]), np.sum(H[0, 1] * WH[0, 1])],
            ])
            rhs0 = np.array([np.sum(win0 * WH[0, 0]), np.sum(win0 * WH[0, 1])])
            coef0 = np.linalg.solve(G0 + 1e-6 * np.eye(2), rhs0)
            a0_init = max(0.3, float(coef0[0]))
            p_init = float(np.clip(coef0[1] / max(a0_init, 0.3), -1.0, 1.0))

            # Greedy reflection check in [c0 + 43, c0 + 68]
            # Subtract primary vib0 and initial vib1 from local segment, search for reflected vib0
            seg_lo = max(0, int(np.floor(c0)) - 35)
            seg_hi = min(N, int(np.ceil(c0)) + 115)
            seg = rad[:, seg_lo:seg_hi].copy()

            def sub_pkt(buf, pkt, ctr):
                j = int(np.floor(ctr)) - seg_lo
                f = ctr - np.floor(ctr)
                L_seg = buf.shape[1]
                for jc, w in ((j, 1.0 - f), (j + 1, f)):
                    if w == 0.0:
                        continue
                    a_s = max(0, jc - 32); b_s = min(L_seg, jc + 33)
                    a_p = a_s - (jc - 32); b_p = a_p + (b_s - a_s)
                    if a_s < b_s:
                        buf[:, a_s:b_s] -= w * pkt[:, a_p:b_p]

            sub_pkt(seg, a0_init * (H[0, 0] + p_init * H[0, 1]), c0)
            # Initial fit of vib1 on seg
            # Fit [H10, H11] at c1
            G1 = np.array([
                [np.sum(H[1, 0] * WH[1, 0]), np.sum(H[1, 0] * WH[1, 1])],
                [np.sum(H[1, 1] * WH[1, 0]), np.sum(H[1, 1] * WH[1, 1])],
            ])
            w1_seg = eval_win(rad, c1)
            rhs1 = np.array([np.sum(w1_seg * WH[1, 0]), np.sum(w1_seg * WH[1, 1])])
            coef1 = np.linalg.solve(G1 + 1e-6 * np.eye(2), rhs1)
            a1_init = max(0.2, float(coef1[0]))
            sub_pkt(seg, a1_init * (H[1, 0] + p_init * H[1, 1]), c1)

            # Search for reflection in [c0 + 43, c0 + 68]
            best_r_e = 0.0
            best_r_c = None
            best_r_coef = None
            for d_ref in range(43, 69):
                cr = int(round(c0)) + d_ref
                jr = cr - seg_lo
                if jr - 32 < 0 or jr + 33 > seg.shape[1]:
                    continue
                wr = seg[:, jr - 32 : jr + 33]
                rh = np.array([np.sum(wr * WH[0, 0]), np.sum(wr * WH[0, 1])])
                cf = np.linalg.solve(G0 + 1e-6 * np.eye(2), rh)
                if cf[0] > 0.25:
                    en = float(cf @ rh)
                    if en > best_r_e:
                        best_r_e = en
                        best_r_c = float(cr)
                        best_r_coef = cf

            # If strong reflection found, subtract it from a fresh copy and refit c1, a1, shared p
            rad_clean = rad[:, seg_lo:seg_hi].copy()
            if best_r_c is not None and best_r_e > 120.0:
                a_ref = float(np.clip(best_r_coef[0], 0.32, 0.82))
                p_ref = float(np.clip(best_r_coef[1] / max(a_ref, 0.2), -1.0, 1.0))
                sub_pkt(rad_clean, a_ref * (H[0, 0] + p_ref * H[0, 1]), best_r_c)
                # Re-refine c1 on reflection-subtracted segment
                best_s1 = -1e12
                best_t1 = int(round(c1))
                w_rc = W @ rad_clean
                scores1 = {}
                for t1 in range(max(seg_lo + 32, int(round(c0)) + 36), min(seg_hi - 33, int(round(c0)) + 78)):
                    j1 = t1 - seg_lo
                    sc = float(np.sum(w_rc[:, j1 - 32 : j1 + 33] * (H[1, 0] + p_init * H[1, 1])))
                    scores1[t1] = sc
                    if sc > best_s1:
                        best_s1 = sc
                        best_t1 = t1
                if (best_t1 - 1) in scores1 and (best_t1 + 1) in scores1:
                    ym, y0s, yp = scores1[best_t1 - 1], scores1[best_t1], scores1[best_t1 + 1]
                    den = ym - 2.0 * y0s + yp
                    c1 = float(best_t1 + np.clip(0.5 * (ym - yp) / den, -0.5, 0.5)) if den < -1e-12 else float(best_t1)
                else:
                    c1 = float(best_t1)

            # Joint shared-p estimation over 1D grid on win0 and cleaned win1
            j1f = int(np.floor(c1)) - seg_lo
            f1 = c1 - np.floor(c1)
            if j1f - 32 >= 0 and j1f + 34 <= rad_clean.shape[1]:
                win1_c = (1.0 - f1) * rad_clean[:, j1f - 32 : j1f + 33] + f1 * rad_clean[:, j1f - 31 : j1f + 34]
            else:
                win1_c = win1

            rhs0 = np.array([np.sum(win0 * WH[0, 0]), np.sum(win0 * WH[0, 1])])
            rhs1 = np.array([np.sum(win1_c * WH[1, 0]), np.sum(win1_c * WH[1, 1])])
            p_grid = np.linspace(-1.0, 1.0, 81)
            best_obj = -1e18
            best_tup = (a0_init, a1_init, p_init)
            for p_cand in p_grid:
                v0_norm = G0[0, 0] + 2.0 * p_cand * G0[0, 1] + p_cand * p_cand * G0[1, 1]
                v1_norm = G1[0, 0] + 2.0 * p_cand * G1[0, 1] + p_cand * p_cand * G1[1, 1]
                d0 = rhs0[0] + p_cand * rhs0[1]
                d1 = rhs1[0] + p_cand * rhs1[1]
                a0_c = max(0.1, d0 / max(v0_norm, 1e-9))
                a1_c = max(0.1, d1 / max(v1_norm, 1e-9))
                obj = (d0 * a0_c) + (d1 * a1_c)
                if obj > best_obj:
                    best_obj = obj
                    best_tup = (float(a0_c), float(a1_c), float(p_cand))

            rows.append((c0, c1, best_tup[0], best_tup[1]))
        return (N, rows)
