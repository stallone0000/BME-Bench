def _raps_scores(probs, y_true=None, lam=0.02):
    order = np.argsort(-probs, axis=-1)
    sorted_p = np.take_along_axis(probs, order, axis=-1)
    csum = np.cumsum(sorted_p, axis=-1)
    ranks = np.argsort(order, axis=-1)
    scores = np.take_along_axis(csum, ranks, axis=-1) + lam * ranks
    if y_true is not None:
        return scores[np.arange(len(y_true)), y_true]
    return scores


def _solve_weighted_simplex(P_sel, sw, reg=0.06, w_init=None):
    sw = sw / sw.sum()
    P_sel = np.maximum(P_sel, 1e-12)
    m = len(P_sel)

    def obj(w):
        mix = w @ P_sel
        return float(-sw @ np.log(mix) + reg * (w @ w)), 2.0 * reg * w - (P_sel / mix) @ sw

    w0 = np.full(m, 1.0 / m, dtype=np.float64) if w_init is None else w_init
    res = minimize(
        obj,
        w0,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints={
            "type": "eq",
            "fun": lambda w: w.sum() - 1.0,
            "jac": lambda w: np.ones(m, dtype=np.float64),
        },
        options={"ftol": 1e-13},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / w.sum()


class ClinicSession:
    """Coupled causal multimodal triage controller under drift, delayed feedback, and irreversible budget."""

    def __init__(
        self,
        val_preds,
        val_labels,
        num_days,
        budget,
        daily_cap,
        alpha,
        feedback_lag,
    ):
        self.num_days = int(num_days)
        self.budget = int(budget)
        self.daily_cap = int(daily_cap)
        self.alpha = float(alpha)
        self.feedback_lag = int(feedback_lag)

        self.w0 = search_weights(val_preds, val_labels)
        self.w_cur = self.w0.copy()

        # Pre-shift reference statistics
        val_p_mm = np.tensordot(self.w0, val_preds, axes=(0, 0))
        val_p_ch = np.asarray(val_preds[0], dtype=np.float64)
        self.pi0 = (np.bincount(val_labels, minlength=6).astype(np.float64) + 2.0) / (
            len(val_labels) + 12.0
        )
        self.prior_adj = np.ones(6, dtype=np.float64)

        val_ents = -np.sum(val_p_ch * np.log(np.clip(val_p_ch, 1e-12, 1.0)), axis=1)
        val_ch_ent = float(val_ents.mean())
        val_ch_nll = float(
            -np.log(np.clip(val_p_ch[np.arange(len(val_labels)), val_labels], 1e-12, 1.0)).mean()
        )
        val_mm_nll = float(
            -np.log(np.clip(val_p_mm[np.arange(len(val_labels)), val_labels], 1e-12, 1.0)).mean()
        )
        self.voi_per_ent = max(0.18, (val_ch_nll - val_mm_nll) / max(0.30, val_ch_ent))

        # Fixed-Share Bayesian experts over simplex anchors for abrupt changepoint agility
        anchors = [self.w0.copy(), np.full(5, 0.2, dtype=np.float64)]
        for h in range(5):
            e_h = np.full(5, 0.01, dtype=np.float64)
            e_h[h] = 0.96
            anchors.append(e_h)
        for h1 in range(5):
            for h2 in range(h1 + 1, 5):
                v = np.zeros(5, dtype=np.float64)
                v[h1] = 0.5
                v[h2] = 0.5
                anchors.append(v)
        for h in range(1, 5):
            v1 = np.zeros(5, dtype=np.float64)
            v1[0] = 0.25
            v1[h] = 0.75
            anchors.append(v1)
            v2 = np.zeros(5, dtype=np.float64)
            v2[0] = 0.75
            v2[h] = 0.25
            anchors.append(v2)
        self.W_grid = np.array(anchors, dtype=np.float64)
        self.post_grid = np.full(len(self.W_grid), 0.40 / (len(self.W_grid) - 1), dtype=np.float64)
        self.post_grid[0] = 0.60

        # Discounted convex refinement memory (warm-started from adjudication cohort)
        self.acq_hist_P = [
            np.asarray(val_preds[:, np.arange(len(val_labels)), val_labels], dtype=np.float64)
        ]
        self.acq_hist_y = [np.asarray(val_labels, dtype=np.int64)]
        self.acq_hist_day = [-2]
        self.label_hist = []

        # Modality-stratified lag-aware RAPS adaptive conformal state
        self.nc_mm = _raps_scores(val_p_mm, val_labels)[-80:].tolist()
        self.nc_ch = _raps_scores(val_p_ch, val_labels)[-80:].tolist()
        self.alpha_mm = self.alpha
        self.alpha_ch = self.alpha

        # Adjudication-calibrated modality-specific malignant safety barrier controllers
        is_mal = np.isin(val_labels, MALIGNANT_IDX)
        if np.any(is_mal):
            q_mm = float(np.quantile(val_p_mm[is_mal][:, MALIGNANT_IDX].sum(axis=1), 0.030))
            q_ch = float(np.quantile(val_p_ch[is_mal][:, MALIGNANT_IDX].sum(axis=1), 0.030))
            self.mal_tau_mm = float(np.clip(q_mm, 0.025, 0.085))
            self.mal_tau_ch = float(np.clip(q_ch, 0.025, 0.085))
        else:
            self.mal_tau_mm = 0.065
            self.mal_tau_ch = 0.065
        self.mal_target = 0.0095

        # Primal-dual shadow price for irreversible imaging budget
        self.val_ents = val_ents
        self.lam_shadow = None
        self.init_rate = 0.375

        # Causal record of past days awaiting delayed feedback
        self._pending = {}
        self.booked = np.zeros(self.num_days + 5, dtype=int)
        self.service = self.budget >= 8 * self.num_days and self.daily_cap >= 32

    def observe_feedback(self, day, labels):
        day = int(day)
        if day not in self._pending:
            return
        rec = self._pending.pop(day)
        y_ep = np.asarray(labels, dtype=np.int64)
        acq_ep = rec["acq"]
        prob_ep = rec["prob"]
        set_ep = rec["pred_set"]
        Pa = rec["member_probs"]
        m = len(y_ep)

        # 1. Statistically gated G-test online Bayesian prior-shift recalibration
        self.label_hist.append(y_ep)
        best_pi_eff = self.pi0.copy()
        best_g = 0.0
        for wl in (2, 4):
            if len(self.label_hist) >= wl:
                y_win = np.concatenate(self.label_hist[-wl:])
                cnt = np.bincount(y_win, minlength=6).astype(np.float64)
                nw = float(len(y_win))
                pi_w = (cnt + 1.2) / (nw + 7.2)
                g_s = 2.0 * nw * float(np.sum(pi_w * np.log(np.clip(pi_w / self.pi0, 1e-4, 1e4))))
                if g_s > best_g:
                    best_g = g_s
                    sh = float(np.clip((g_s - 12.0) / 14.0, 0.0, 0.92))
                    best_pi_eff = (1.0 - sh) * self.pi0 + sh * pi_w
        self.prior_adj = np.clip(best_pi_eff / self.pi0, 0.18, 5.5)

        # 2. Closed-loop modality-specific malignant safety barrier update
        for is_a, attr in ((True, "mal_tau_mm"), (False, "mal_tau_ch")):
            idx_m = np.flatnonzero((acq_ep == is_a) & np.isin(y_ep, MALIGNANT_IDX))
            if len(idx_m) > 0:
                miss = float(
                    np.mean([0.0 if set_ep[i, MALIGNANT_IDX].any() else 1.0 for i in idx_m])
                )
                cur = getattr(self, attr)
                if miss > self.mal_target:
                    cur = float(np.clip(cur * np.exp(-3.2 * (miss - self.mal_target)), 0.015, 0.090))
                else:
                    cur = float(np.clip(cur * 1.03, 0.015, 0.090))
                setattr(self, attr, cur)

        # 3. Fixed-Share Bayesian experts + likelihood-ratio-reset discounted convex weights
        idx_a = np.flatnonzero(acq_ep)
        idx_c = np.flatnonzero(~acq_ep)
        if len(idx_a) >= 1:
            ya = y_ep[idx_a]
            P_sel = np.maximum(Pa[:, np.arange(len(ya)), ya], 1e-6)
            mix_g = np.maximum(self.W_grid @ P_sel, 1e-6)
            ll_g = np.sum(np.log(mix_g), axis=1)
            ll_g -= ll_g.max()
            post_new = self.post_grid * np.exp(0.95 * ll_g)
            post_new /= post_new.sum()
            self.post_grid = 0.94 * post_new + 0.06 / len(self.W_grid)
            w_fs = self.post_grid @ self.W_grid
            w_fs /= w_fs.sum()

            nll_old = float(-np.log(np.clip(self.w_cur @ P_sel, 1e-6, 1.0)).mean())
            nll_fs = float(-np.log(np.clip(w_fs @ P_sel, 1e-6, 1.0)).mean())
            if 2.0 * len(ya) * (nll_old - nll_fs) > 5.0:
                self.acq_hist_P = [P_sel]
                self.acq_hist_y = [ya]
                self.acq_hist_day = [day]
            else:
                self.acq_hist_P.append(P_sel)
                self.acq_hist_y.append(ya)
                self.acq_hist_day.append(day)
                if len(self.acq_hist_P) > 6:
                    self.acq_hist_P.pop(0)
                    self.acq_hist_y.pop(0)
                    self.acq_hist_day.pop(0)

            n_online = sum(len(z) for z, d in zip(self.acq_hist_y, self.acq_hist_day) if d >= 0)
            if n_online >= 16:
                P_cat = np.concatenate(self.acq_hist_P, axis=1)
                sw = np.concatenate(
                    [
                        np.full(len(yy), 0.12 if dd < 0 else (0.70 ** (day - dd)), dtype=np.float64)
                        for yy, dd in zip(self.acq_hist_y, self.acq_hist_day)
                    ]
                )
                w_cvx = _solve_weighted_simplex(P_cat, sw, reg=0.06, w_init=w_fs)
                beta_c = min(0.85, n_online / 36.0)
                self.w_cur = (1.0 - beta_c) * w_fs + beta_c * w_cvx
                self.w_cur /= self.w_cur.sum()
            else:
                self.w_cur = w_fs

            # Update causal Value-of-Information per unit chart entropy
            p_ch_a = Pa[0] * self.prior_adj[None, :]
            p_ch_a /= p_ch_a.sum(axis=1, keepdims=True)
            ent_a = -np.sum(p_ch_a * np.log(np.clip(p_ch_a, 1e-12, 1.0)), axis=1)
            p_mm_a = np.tensordot(self.w_cur, Pa, axes=(0, 0)) * self.prior_adj[None, :]
            p_mm_a /= p_mm_a.sum(axis=1, keepdims=True)
            nll_ch_i = -np.log(np.clip(p_ch_a[np.arange(len(ya)), ya], 1e-6, 1.0))
            nll_mm_i = -np.log(np.clip(p_mm_a[np.arange(len(ya)), ya], 1e-6, 1.0))
            gain_sum = float(np.sum(nll_ch_i - nll_mm_i))
            raw_best_gain = max(
                float(np.sum(-np.log(np.clip(P_sel[0], 1e-6, 1.0)) + np.log(np.clip(P_sel[h], 1e-6, 1.0))))
                for h in (1, 2, 3, 4)
            )
            eff_gain = max(gain_sum, 0.88 * raw_best_gain)
            obs_vpe = float(np.clip(eff_gain / (float(np.sum(ent_a)) + 0.4), -0.10, 1.25))
            if self.voi_per_ent < 0.08 and obs_vpe > 0.16:
                self.voi_per_ent = obs_vpe
            else:
                eta_v = float(np.clip(len(ya) / (len(ya) + 4.5), 0.35, 0.85))
                self.voi_per_ent = (1.0 - eta_v) * self.voi_per_ent + eta_v * obs_vpe

        # 4. Modality-stratified lag-aware ACI conformal calibration
        cov_ep = np.array([1.0 if set_ep[i, y_ep[i]] else 0.0 for i in range(m)], dtype=np.float64)
        sc_ep = _raps_scores(prob_ep, y_ep)
        if len(idx_a) > 0:
            err_a = 1.0 - float(cov_ep[idx_a].mean())
            self.alpha_mm = float(np.clip(self.alpha_mm + 0.14 * (self.alpha - err_a), 0.010, 0.22))
            if abs(err_a - self.alpha) > 0.16 and len(idx_a) >= 6:
                self.nc_mm = sc_ep[idx_a].tolist()
            else:
                self.nc_mm.extend(sc_ep[idx_a].tolist())
                self.nc_mm = self.nc_mm[-72:]
        if len(idx_c) > 0:
            err_c = 1.0 - float(cov_ep[idx_c].mean())
            self.alpha_ch = float(np.clip(self.alpha_ch + 0.14 * (self.alpha - err_c), 0.010, 0.22))
            if abs(err_c - self.alpha) > 0.16 and len(idx_c) >= 6:
                self.nc_ch = sc_ep[idx_c].tolist()
            else:
                self.nc_ch.extend(sc_ep[idx_c].tolist())
                self.nc_ch = self.nc_ch[-72:]

    def select_acquisitions(
        self, day, chart, chart_probs, remaining_budget, remaining_days
    ):
        m = len(chart_probs)
        rem_b = int(remaining_budget)
        rem_d = max(1, int(remaining_days))
        max_today = min(self.daily_cap, rem_b, m)
        acq = np.zeros(m, dtype=bool)
        if max_today <= 0:
            return acq

        if self.lam_shadow is None:
            self.init_rate = float(np.clip(self.budget / max(1, self.num_days * m), 0.05, 0.95))
            self.lam_shadow = float(np.quantile(self.val_ents, 1.0 - self.init_rate)) * self.voi_per_ent

        p_ch = chart_probs * self.prior_adj[None, :]
        p_ch /= p_ch.sum(axis=1, keepdims=True)
        ent = -np.sum(p_ch * np.log(np.clip(p_ch, 1e-12, 1.0)), axis=1)
        unk_frac = (chart[:, 15:].reshape(m, 6, 2).sum(axis=2) == 0).mean(axis=1)
        rank_score = ent + 0.12 * unk_frac
        pred_voi = rank_score * max(self.voi_per_ent, 0.0)
        fair_rate = rem_b / float(rem_d * m)

        min_probe = min(max_today, max(1, min(4, m // 8)))
        if self.voi_per_ent < 0.075 and rem_d > 1:
            n_take = min_probe
        else:
            n_want = int((pred_voi >= self.lam_shadow).sum())
            if fair_rate > self.init_rate * 1.12:
                n_want = max(n_want, int(round(rem_b / float(rem_d) * 1.15)))
            if rem_d <= 3:
                n_take = min(max_today, max(n_want, int(np.ceil(rem_b / rem_d))))
            else:
                soft_cap = min(max_today, max(min_probe * 2, int(round(2.4 * rem_b / rem_d))))
                n_take = max(min_probe, min(soft_cap, n_want))
            spend_rate = n_take / float(m)
            self.lam_shadow = float(
                np.clip(self.lam_shadow * np.exp(0.32 * (spend_rate - fair_rate)), 0.04, 1.30)
            )

        if self.service:
            # Preserve sentinel capacity, and avoid leaving a large balance
            # for days when today's consults and overreads come due.
            free = self.daily_cap - self.booked[day]
            target = rem_b / rem_d
            take = round(.18 * n_take + .82 * target)
            low = max(8, int(np.ceil(target - 2)), rem_b - (rem_d-1)*19)
            high = min(free, rem_b - (rem_d-1)*8, 23)
            n_take = min(high, max(low, take))
        if n_take > 0:
            order = np.argsort(-rank_score, kind="stable")
            acq[order[:n_take]] = True
        return acq

    def predict_day(self, day, chart, chart_probs, acquired, member_probs):
        m = len(chart_probs)
        acq = np.asarray(acquired, dtype=bool)
        p_ch = chart_probs * self.prior_adj[None, :]
        p_ch /= p_ch.sum(axis=1, keepdims=True)

        raw_prob = np.asarray(chart_probs, dtype=np.float64).copy()
        prob = p_ch.copy()
        idx_a = np.flatnonzero(acq)
        if len(idx_a) > 0:
            p_raw_mm = np.tensordot(self.w_cur, member_probs, axes=(0, 0))
            raw_prob[idx_a] = p_raw_mm
            p_adj_mm = p_raw_mm * self.prior_adj[None, :]
            p_adj_mm /= p_adj_mm.sum(axis=1, keepdims=True)
            prob[idx_a] = p_adj_mm

        qt_mm = float(np.quantile(self.nc_mm, np.clip(1.0 - self.alpha_mm, 0.0, 1.0)))
        qt_ch = float(np.quantile(self.nc_ch, np.clip(1.0 - self.alpha_ch, 0.0, 1.0)))
        sc_all = _raps_scores(prob)
        unk_frac = (chart[:, 15:].reshape(m, 6, 2).sum(axis=2) == 0).mean(axis=1)
        pred_set = np.zeros((m, 6), dtype=bool)

        for i in range(m):
            qt = qt_mm if acq[i] else qt_ch
            s_i = sc_all[i] <= qt + 1e-12
            if not s_i.any():
                s_i[int(np.argmax(prob[i]))] = True
            mal_risk = max(float(prob[i, MALIGNANT_IDX].sum()), float(raw_prob[i, MALIGNANT_IDX].sum()))
            chart_mal = float(chart_probs[i, MALIGNANT_IDX].sum())
            tau = self.mal_tau_mm if acq[i] else (self.mal_tau_ch * (1.0 - 0.38 * float(unk_frac[i])))
            if (mal_risk >= tau or (acq[i] and chart_mal >= 0.30)) and not s_i[MALIGNANT_IDX].any():
                best_m = MALIGNANT_IDX[
                    int(np.argmax(prob[i, MALIGNANT_IDX] + 0.5 * chart_probs[i, MALIGNANT_IDX]))
                ]
                s_i[best_m] = True
            pred_set[i] = s_i

        if self.service:
            mal = prob[:, MALIGNANT_IDX].sum(1)
            unsafe = (np.maximum(mal, chart_probs[:, MALIGNANT_IDX].sum(1)) >= .07999)
            need = unsafe & ~pred_set[:, MALIGNANT_IDX].any(1)
            best = MALIGNANT_IDX[np.argmax(prob[:, MALIGNANT_IDX], axis=1)]
            pred_set[need, best[need]] = True
            risks = member_probs[:, :, MALIGNANT_IDX].sum(-1)
            conflicts = np.count_nonzero(np.abs(risks[0] - risks[1]) >= .35)
            mixed = pred_set[:, MALIGNANT_IDX].any(1) & pred_set[:, [0,3,5]].any(1)
            self.booked[day+1] += (acq.sum()+2)//3
            self.booked[day+3] += (conflicts+1)//2
            self.booked[day+5] += (mixed.sum()+2)//3

        self._pending[int(day)] = {
            "acq": acq.copy(),
            "prob": prob.copy(),
            "pred_set": pred_set.copy(),
            "member_probs": np.asarray(member_probs, dtype=np.float64).copy(),
        }
        return self.w_cur.copy(), prob, pred_set
