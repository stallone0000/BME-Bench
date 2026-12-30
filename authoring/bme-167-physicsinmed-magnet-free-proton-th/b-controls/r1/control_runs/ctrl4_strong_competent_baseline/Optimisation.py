import numpy as np


class Optimisation:
    prescribed_gy = 10.

    def hard_radiation_criterion(self, dose_map, v95=0.95):
        #THIS IS NOT FULLY DIFFERENTIABLE! PLEAS ONLY USE FOR EVALUATION!
        pre_dose_95 = self.prescribed_gy * v95

        circle_dose_grey = np.ravel(dose_map[self.target_mask])
        sort_circle_dose_grey_index = np.argsort(-circle_dose_grey)
        sort_circle_dose_grey = circle_dose_grey[sort_circle_dose_grey_index]

        healthy_dose_grey = np.ravel(dose_map[~self.target_mask])

        # volume in % that has at least 95% of the prescribed dose. Target 100%
        V95_Tumor = np.sum((circle_dose_grey >= pre_dose_95)) * 100 / len(circle_dose_grey)

        # dose in gy that 95% of the volume has received at least. Target 10 Gy
        D95_Tumor = sort_circle_dose_grey[int(0.95 * len(sort_circle_dose_grey))]

        # maximum of dose received in %. Target: Not bigger than 107%
        D_max_Tumor = np.max(circle_dose_grey) * 100 / self.prescribed_gy

        # maximum of the dose received in gy. Target: As small as possible
        D_max_Healthy = np.max(healthy_dose_grey)

        return V95_Tumor, D95_Tumor, D_max_Tumor, D_max_Healthy

    def otimizing_weights(self, case, beams):
        """Return one shared schedule and pulse intensities."""
        from scipy.optimize import minimize
        gates = case["gates"]
        delay = case["delay"]
        dwell = case["dwell"]
        origin = case["origin"]
        loss = case["loss"]
        live = case["live"]
        stage = case["stage"]
        lab = case["lab"]
        N, G = gates.shape
        R = delay.shape[1]
        S = live.shape[0]
        GR = G * R
        K = N * GR
        t_mask = lab == 0
        d_mask = lab == 1
        Mt = int(np.sum(t_mask))
        Md = int(np.sum(d_mask))

        L0_k = np.repeat((live * (stage == 0)[None, :]).astype(np.float64), GR, axis=1)
        L1_k = np.repeat((live * (stage <= 1)[None, :]).astype(np.float64), GR, axis=1)
        L2_k = np.repeat(live.astype(np.float64), GR, axis=1)
        bt = beams[:, :, t_mask]
        bd = beams[:, :, d_mask]
        loss_k = np.tile(loss[:, None, :], (1, G, 1)).reshape(K)
        has_multi = len(np.unique(stage)) > 1

        def fn_full(x):
            C2 = np.einsum("sk,skv->sv", L2_k * x[None, :], bt)
            B2 = np.einsum("sk,skv->sv", L2_k * x[None, :], bd)
            e2 = C2 - 10.0
            m2 = C2 - C2.mean(axis=0, keepdims=True)
            f = 2.5 * np.mean(e2 ** 2) + 30.0 * np.mean(m2 ** 2) + 0.035 * np.mean(B2 ** 2) + 0.015 * float(np.sum((loss_k * x) ** 2))
            g2 = (5.0 / (S * Mt)) * np.einsum("sv,skv->sk", e2, bt)
            gm = (60.0 / (S * Mt)) * np.einsum("sv,skv->sk", m2, bt)
            gd = (0.07 / (S * Md)) * np.einsum("sv,skv->sk", B2, bd)
            grad = ((g2 + gm + gd) * L2_k).sum(axis=0) + 0.03 * (loss_k ** 2) * x
            if has_multi:
                C0 = np.einsum("sk,skv->sv", L0_k * x[None, :], bt)
                C1 = np.einsum("sk,skv->sv", L1_k * x[None, :], bt)
                e0 = C0 - (10.0 / 3.0)
                e1 = C1 - (20.0 / 3.0)
                f += 2.5 * 0.5 * (np.mean(e0 ** 2) + np.mean(e1 ** 2))
                grad += ((2.5 / (S * Mt)) * np.einsum("sv,skv->sk", e0, bt) * L0_k + (2.5 / (S * Mt)) * np.einsum("sv,skv->sk", e1, bt) * L1_k).sum(axis=0)
            return float(f), grad

        res1 = minimize(fn_full, np.full(K, 0.5 / GR), jac=True, method="L-BFGS-B", bounds=[(0.0, 2.5)] * K, options={"maxiter": 140})
        x_mat = res1.x.reshape(N, GR)
        loc = np.argmax(x_mat, axis=1)
        ids = np.arange(N, dtype=np.int64) * GR + loc

        sel_t = beams[:, ids, :][:, :, t_mask]
        sel_d = beams[:, ids, :][:, :, d_mask]
        L0 = (live * (stage == 0)[None, :]).astype(np.float64)
        L1 = (live * (stage <= 1)[None, :]).astype(np.float64)
        L2 = live.astype(np.float64)
        g_s = loc // R
        r_s = loc % R
        ends = origin + gates[np.arange(N), g_s] + delay[np.arange(N), r_s] + dwell
        losses = loss[np.arange(N), r_s]
        M_paths = []
        for s in range(S):
            ps = np.where(live[s] == 1)[0]
            diff = ends[ps, None] - ends[ps][None, :]
            M = np.tril(np.exp(-np.maximum(diff, 0.0) / 28000.0)) * losses[ps][None, :]
            M_paths.append((ps, M))

        def fn_refit(w):
            C2 = np.einsum("si,siv->sv", L2 * w[None, :], sel_t)
            B2 = np.einsum("si,siv->sv", L2 * w[None, :], sel_d)
            e2 = C2 - 10.0
            m2 = C2 - C2.mean(axis=0, keepdims=True)
            f = 2.5 * np.mean(e2 ** 2) + 30.0 * np.mean(m2 ** 2) + 0.035 * np.mean(B2 ** 2)
            g2 = (5.0 / (S * Mt)) * np.einsum("sv,siv->si", e2, sel_t)
            gm = (60.0 / (S * Mt)) * np.einsum("sv,siv->si", m2, sel_t)
            gd = (0.07 / (S * Md)) * np.einsum("sv,siv->si", B2, sel_d)
            grad = ((g2 + gm + gd) * L2).sum(axis=0)
            if has_multi:
                C0 = np.einsum("si,siv->sv", L0 * w[None, :], sel_t)
                C1 = np.einsum("si,siv->sv", L1 * w[None, :], sel_t)
                e0 = C0 - (10.0 / 3.0)
                e1 = C1 - (20.0 / 3.0)
                f += 2.5 * 0.5 * (np.mean(e0 ** 2) + np.mean(e1 ** 2))
                grad += ((2.5 / (S * Mt)) * np.einsum("sv,siv->si", e0, sel_t) * L0 + (2.5 / (S * Mt)) * np.einsum("sv,siv->si", e1, sel_t) * L1).sum(axis=0)
            for ps, M in M_paths:
                over = np.maximum(M @ w[ps] - 2.75, 0.0)
                if np.any(over > 0):
                    f += 4.0 * float(np.sum(over ** 2))
                    grad[ps] += 8.0 * (M.T @ over)
            return float(f), grad

        w_init = np.clip(x_mat.sum(axis=1), 0.0, 2.5)
        res2 = minimize(fn_refit, w_init, jac=True, method="L-BFGS-B", bounds=[(0.0, 2.5)] * N, options={"maxiter": 200})
        w_q = np.clip(np.round(res2.x * 8.0), 0, 20) / 8.0
        return ids, w_q
