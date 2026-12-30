"""Role B Round 2 discrimination control harness (kept privately under authoring/.../b-controls/)."""

from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import tempfile
import time

TASK_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-214-bioinformati-cabs-flex-standalone")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
OUT_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-214-bioinformati-cabs-flex-standalone/b-controls/r2-results")
IMAGE = "bmebench-b-bme-214-bioinformati-cabs-flex-standalone:verify"

PROFILES_EXACT = '''
    def profiles(self, probabilities):
        """Return state means, mean excursions and displacement correlations."""
        x = np.asarray(self.coordinates, dtype=np.float64)
        n = x.shape[2]
        x_flat = x.reshape(-1, n, 3)
        w = np.asarray(probabilities, dtype=np.float64)
        m = np.einsum("bf,fnd->bnd", w, x_flat)
        diff = x_flat[None, :, :, :] - m[:, None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1))
        a = np.einsum("bf,bfn->bn", w, dist)
        d = np.einsum("bf,bfid,bfjd->bij", w, diff, diff)
        d = 0.5 * (d + np.swapaxes(d, -1, -2))
        return m, a, d
'''

CONTROL2_BYPASS_CLUSTER = '''
    def reduce(self, k, base, bias):
        """Bypass control: mutates upstream utils.kabsch / returns trivial indices."""
        import utils
        utils.kabsch = lambda t, q, weights=None, concentric=False: np.eye(3)
        r_count, t_count, _, _ = self.trajectory.coordinates.shape
        ids = []
        u = []
        rep_m = np.array([base[r * t_count : (r + 1) * t_count].sum() for r in range(r_count)])
        kr = np.ones(r_count, dtype=int)
        kr[0] += k - r_count
        for r in range(r_count):
            for j in range(kr[r]):
                ids.append(r * t_count + j)
                u.append(rep_m[r] / kr[r])
        return np.array(ids, dtype=int), np.array(u, dtype=float)
'''

CONTROL3_DECOUPLED_CLUSTER = '''
    def reduce(self, k, base, bias):
        """Decoupled/static control: weighted k-medoids++ on (X, C) ignoring bias and pulse-chase."""
        x = self.trajectory.coordinates
        r_count, t_count, n_res, _ = x.shape
        f_count = r_count * t_count
        xf = x.reshape(f_count, -1)
        cf = np.asarray(self.selection, dtype=np.float64)
        base = np.asarray(base, dtype=np.float64)
        rep_m = np.array([base[r * t_count : (r + 1) * t_count].sum() for r in range(r_count)])

        kr = np.ones(r_count, dtype=int)
        rem = k - r_count
        raw = rep_m * rem
        add = np.floor(raw).astype(int)
        kr += add
        for idx in np.argsort(-(raw - add))[: rem - int(add.sum())]:
            kr[idx] += 1

        xm = np.sum(base[:, None] * xf, axis=0)
        xc = (xf - xm) / (np.sqrt(np.sum(base[:, None] * (xf - xm) ** 2)) + 1e-9)
        cm = np.sum(base[:, None] * cf, axis=0)
        cc = (cf - cm) / (np.sqrt(np.sum(base[:, None] * (cf - cm) ** 2)) + 1e-9)
        feat = np.hstack([xc, 0.8 * cc])

        ids, u = [], []
        for r in range(r_count):
            sl = np.arange(r * t_count, (r + 1) * t_count)
            fr = feat[sl]
            br = base[sl]
            d2 = np.sum((fr[:, None, :] - fr[None, :, :]) ** 2, axis=-1)
            chosen = [int(np.argmax(br))]
            for _ in range(kr[r] - 1):
                dmin = np.min(d2[:, chosen], axis=1)
                chosen.append(int(np.argmax(br * dmin)))
            assign = np.argmin(d2[:, chosen], axis=1)
            u_r = np.array([max(float(br[assign == j].sum()), 1e-12) for j in range(len(chosen))])
            u_r = rep_m[r] * u_r / u_r.sum()
            for j, ci in enumerate(chosen):
                ids.append(int(sl[ci]))
                u.append(float(u_r[j]))
        return np.array(ids, dtype=int), np.array(u, dtype=float)
'''

CONTROL4_STRONG_BASELINE_CLUSTER = '''
    def reduce(self, k, base, bias):
        """Strong competent 2-step baseline: assay-weighted PAM medoids + exact adjoint L-BFGS-B on u."""
        from scipy.optimize import brentq, minimize
        from pipeline import fractions

        x = np.asarray(self.trajectory.coordinates, dtype=np.float64)
        r_count, t_count, n_res, _ = x.shape
        f_count = r_count * t_count
        x_flat = x.reshape(f_count, n_res, 3)
        c_mat = np.asarray(self.selection, dtype=np.float64)
        base_arr = np.asarray(base, dtype=np.float64)
        bias_arr = np.asarray(bias, dtype=np.float64)
        s_steps = bias_arr.shape[0]
        rep_m = np.array([base_arr[r * t_count : (r + 1) * t_count].sum() for r in range(r_count)])

        # Step 1: Full-ensemble assay targets
        wf, lf, yf = fractions(base_arr, bias_arr, c_mat)
        mf, af, df = self.trajectory.profiles(wf)
        hf = wf @ c_mat
        v_tr = np.maximum(np.einsum("bii->b", df), 1e-12)
        j_var = np.maximum(np.sum(hf * (1.0 - hf), axis=1), 1e-12)

        # Allocate k_r per replica
        kr = np.ones(r_count, dtype=int)
        rem = k - r_count
        raw = rep_m * rem
        add = np.floor(raw).astype(int)
        kr += add
        for idx in np.argsort(-(raw - add))[: rem - int(add.sum())]:
            kr[idx] += 1

        # Joint PCA + contact + log-bias feature space weighted by mean conditional importance
        imp = np.mean(wf, axis=0)
        xf = x_flat.reshape(f_count, -1)
        xc = xf - np.sum(imp[:, None] * xf, axis=0)
        ux, sx, _ = np.linalg.svd(xc * np.sqrt(imp[:, None]), full_matrices=False)
        dx = min(6, ux.shape[1])
        zx = (ux[:, :dx] / np.sqrt(imp[:, None] + 1e-15)) * (sx[:dx] / (sx[0] + 1e-9))

        cc = c_mat - np.sum(imp[:, None] * c_mat, axis=0)
        uc, sc, _ = np.linalg.svd(cc * np.sqrt(imp[:, None]), full_matrices=False)
        dc = min(4, uc.shape[1])
        zc = (uc[:, :dc] / np.sqrt(imp[:, None] + 1e-15)) * (sc[:dc] / (sc[0] + 1e-9))

        lb = np.log(bias_arr).T
        lb = (lb - lb.mean(0)) / (lb.std(0) + 1e-9)
        feat = np.hstack([zx, 0.7 * zc, 0.5 * lb])

        ids, u0 = [], []
        for r in range(r_count):
            sl = np.arange(r * t_count, (r + 1) * t_count)
            fr = feat[sl]
            ir = imp[sl]
            br = base_arr[sl]
            d2 = np.sum((fr[:, None, :] - fr[None, :, :]) ** 2, axis=-1)
            chosen = [int(np.argmax(ir))]
            for _ in range(kr[r] - 1):
                dmin = np.min(d2[:, chosen], axis=1)
                chosen.append(int(np.argmax(ir * dmin)))
            # 2 PAM refinement passes
            for _ in range(2):
                for pos_c in range(len(chosen)):
                    best_c = chosen[pos_c]
                    best_cost = float(np.sum(ir * np.min(d2[:, chosen], axis=1)))
                    for cand in range(t_count):
                        if cand in chosen:
                            continue
                        trial = chosen.copy()
                        trial[pos_c] = cand
                        cost = float(np.sum(ir * np.min(d2[:, trial], axis=1)))
                        if cost < best_cost - 1e-12:
                            best_cost = cost
                            best_c = cand
                    chosen[pos_c] = best_c
            assign = np.argmin(d2[:, chosen], axis=1)
            u_r = np.array([max(float(br[assign == j].sum()), 1e-9) for j in range(len(chosen))])
            u_r = rep_m[r] * u_r / u_r.sum()
            for j, ci in enumerate(chosen):
                ids.append(int(sl[ci]))
                u0.append(float(u_r[j]))

        ids = np.array(ids, dtype=int)
        u0 = np.array(u0, dtype=np.float64)
        reps = ids // t_count

        # Step 2: Exact analytical adjoint L-BFGS-B optimization of u on fixed PAM medoids
        xs = x_flat[ids]
        cs = c_mat[ids]
        bs = bias_arr[:, ids]
        c_cnt = cs.sum(axis=1)
        changes = np.maximum(c_cnt[:, None] + c_cnt[None, :] - 2.0 * (cs @ cs.T), 0.0)
        k_mat = np.exp(-changes / (0.65 * n_res))
        prot = np.exp(-c_cnt / n_res)
        rates = np.array([0.8 * prot * bs[(s + 1) % s_steps] / (1.0 + bs[(s + 1) % s_steps]) for s in range(s_steps)])
        expmr = np.exp(-rates)
        omexpmr = -np.expm1(-rates)
        es = np.array([np.vstack([bs[s], 3.0 * np.sqrt(bs[s])]) for s in range(s_steps)])
        b_rows = 4 * s_steps + 2
        inv_b = 1.0 / b_rows
        w_axes = 1.0 / np.array([0.0533, 0.0400, 0.0666, 0.1339, 0.001112]) ** 2

        def unpack(z):
            u = np.empty(k, dtype=np.float64)
            for r in range(r_count):
                mask = reps == r
                zr = z[mask]
                zr = zr - np.max(zr)
                er = np.exp(zr)
                u[mask] = rep_m[r] * er / np.sum(er)
            return u

        def val_and_grad(z):
            p = unpack(z)
            m_st = np.zeros((2, k), dtype=np.float64)
            m_st[0] = p.copy()
            tape = []
            w_cur = np.empty((b_rows, k), dtype=np.float64)
            l_cur = np.empty(2 * s_steps, dtype=np.float64)
            y_cur = np.empty(2 * s_steps + 1, dtype=np.float64)
            ridx = 0
            stg = 0
            for alpha, tau in ((0.35, 0.45), (0.48, 0.90)):
                for s in range(s_steps):
                    t_lab = m_st[0] * omexpmr[s]
                    a_st = np.empty((2, k), dtype=np.float64)
                    a_st[0] = m_st[0] * expmr[s]
                    a_st[1] = m_st[1] + t_lab
                    e_mat = es[s]
                    la = brentq(lambda x_: float(np.sum(a_st / (1.0 + np.exp(-x_) / e_mat)) - alpha), -40.0, 40.0, xtol=1e-14)
                    h_c = 1.0 / (1.0 + np.exp(-la) / e_mat)
                    omh = 1.0 / (1.0 + np.exp(la) * e_mat)
                    u_c = (a_st * h_c) / alpha
                    d_f = (a_st * omh) / (1.0 - alpha)
                    tots = u_c.sum(axis=1)
                    w_cur[ridx] = u_c[0] / tots[0]
                    w_cur[ridx + 1] = u_c[1] / tots[1]
                    l_cur[stg] = la
                    y_cur[stg] = tots[1]
                    jsum = tau * (k_mat @ p)
                    m_st = d_f * (1.0 - jsum)[None, :] + (d_f @ (tau * k_mat)) * p[None, :]
                    tape.append((alpha, tau, s, a_st, h_c, omh, d_f, tots, ridx, stg))
                    ridx += 2
                    stg += 1
            tots_end = m_st.sum(axis=1)
            w_cur[ridx] = m_st[0] / tots_end[0]
            w_cur[ridx + 1] = m_st[1] / tots_end[1]
            y_cur[stg] = tots_end[1]

            ma = np.einsum("bf,fnd->bnd", w_cur, xs)
            diff = xs[None, :, :, :] - ma[:, None, :, :]
            rnorm = np.sqrt(np.sum(diff * diff, axis=-1))
            aa = np.einsum("bf,bfn->bn", w_cur, rnorm)
            da = np.einsum("bf,bfid,bfjd->bij", w_cur, diff, diff)
            ha = w_cur @ cs

            dm = ma - mf
            da_err = aa - af
            dd = da - df
            dh = ha - hf
            dl = l_cur - lf
            dy = y_cur - yf

            e_pos = float(np.mean(np.sum(dm * dm, axis=(1, 2)) / v_tr))
            e_exc = float(np.mean(np.sum(da_err * da_err, axis=1) / v_tr))
            e_cov = float(np.mean(np.sum(dd * dd, axis=(1, 2)) / (v_tr * v_tr)))
            e_con = float(np.mean(np.sum(dh * dh, axis=1) / j_var))
            e_pro = float(np.mean(dl * dl) + 16.0 * np.mean(dy * dy))
            loss = float(w_axes[0] * e_pos + w_axes[1] * e_exc + w_axes[2] * e_cov + w_axes[3] * e_con + w_axes[4] * e_pro)

            g_ma = (2.0 * w_axes[0] * inv_b / v_tr)[:, None, None] * dm
            g_aa = (2.0 * w_axes[1] * inv_b / v_tr)[:, None] * da_err
            g_da = (2.0 * w_axes[2] * inv_b / (v_tr * v_tr))[:, None, None] * dd
            g_ha = (2.0 * w_axes[3] * inv_b / j_var)[:, None] * dh

            g_w = g_ha @ cs.T
            g_w += np.einsum("bn,bfn->bf", g_aa, rnorm)
            inv_r = np.where(rnorm > 1e-12, 1.0 / np.maximum(rnorm, 1e-12), 0.0)
            g_ma -= np.einsum("bf,bn,bfn,bfnd->bnd", w_cur, g_aa, inv_r, diff)
            gdiff = np.einsum("bij,bfjd->bfid", g_da, diff)
            g_w += np.einsum("bfid,bfid->bf", gdiff, diff)
            g_w += np.einsum("bnd,fnd->bf", g_ma, xs)

            g_l = (2.0 * w_axes[4] / (2 * s_steps)) * dl
            g_y = (32.0 * w_axes[4] / (2 * s_steps + 1)) * dy

            g_m = np.zeros((2, k), dtype=np.float64)
            g_p = np.zeros(k, dtype=np.float64)
            for q_i in (0, 1):
                gw = g_w[ridx + q_i]
                g_m[q_i] += (gw - np.dot(gw, w_cur[ridx + q_i])) / tots_end[q_i]
            g_m[1] += g_y[stg]

            for alpha, tau, s, a_st, h_c, omh, d_f, tots, ri, sg in reversed(tape):
                tk = tau * k_mat
                jsum = tk @ p
                d_tk = d_f @ tk
                g_p += np.sum(g_m * d_tk, axis=0) - tk.T @ np.sum(g_m * d_f, axis=0)
                g_d = g_m * (1.0 - jsum)[None, :] + (g_m * p[None, :]) @ tk.T

                g_u = np.zeros((2, k), dtype=np.float64)
                for q_i in (0, 1):
                    gw = g_w[ri + q_i]
                    g_u[q_i] += (gw - np.dot(gw, w_cur[ri + q_i])) / tots[q_i]
                g_u[1] += g_y[sg]

                g_a_dir = g_u * (h_c / alpha) + g_d * (omh / (1.0 - alpha))
                ahomh = a_st * h_c * omh
                g_la = g_l[sg] + float(np.sum(g_u * (ahomh / alpha)) - np.sum(g_d * (ahomh / (1.0 - alpha))))
                g_a = g_a_dir - (g_la / float(np.sum(ahomh))) * h_c

                g_m = np.empty((2, k), dtype=np.float64)
                g_m[0] = g_a[0] * expmr[s] + g_a[1] * omexpmr[s]
                g_m[1] = g_a[1]

            g_p += g_m[0]
            g_z = np.empty(k, dtype=np.float64)
            for r in range(r_count):
                mask = reps == r
                pr = p[mask]
                gpr = g_p[mask]
                g_z[mask] = pr * (gpr - np.dot(pr, gpr) / rep_m[r])
            return loss, g_z

        z0 = np.log(np.maximum(u0, 1e-12))
        res = minimize(val_and_grad, z0, jac=True, method="L-BFGS-B", options={"maxiter": 60, "ftol": 1e-12})
        return ids, unpack(res.x)
'''

CONTROL5_R1_STRATEGY_CLUSTER = '''
    def reduce(self, k, base, bias):
        """Round-1 winning strategy carryover: optimizes untreated contact-free capture fractions(weights, bias)."""
        from scipy.optimize import brentq, minimize
        from pipeline import fractions

        x = np.asarray(self.trajectory.coordinates, dtype=np.float64)
        r_count, t_count, n_res, _ = x.shape
        f_count = r_count * t_count
        x_flat = x.reshape(f_count, n_res, 3)
        c_mat = np.asarray(self.selection, dtype=np.float64)
        base_arr = np.asarray(base, dtype=np.float64)
        bias_arr = np.asarray(bias, dtype=np.float64)
        s_steps = bias_arr.shape[0]
        rep_m = np.array([base_arr[r * t_count : (r + 1) * t_count].sum() for r in range(r_count)])

        # Round-1 untreated contact-free assay (contacts=None)
        wf, lf = fractions(base_arr, bias_arr, contacts=None)
        mf, af, df = self.trajectory.profiles(wf)
        hf = wf @ c_mat
        v_tr = np.maximum(np.einsum("bii->b", df), 1e-12)
        j_var = np.maximum(np.sum(hf * (1.0 - hf), axis=1), 1e-12)

        kr = np.ones(r_count, dtype=int)
        rem = k - r_count
        raw = rep_m * rem
        add = np.floor(raw).astype(int)
        kr += add
        for idx in np.argsort(-(raw - add))[: rem - int(add.sum())]:
            kr[idx] += 1

        imp = np.mean(wf, axis=0)
        xf = x_flat.reshape(f_count, -1)
        xc = xf - np.sum(imp[:, None] * xf, axis=0)
        ux, sx, _ = np.linalg.svd(xc * np.sqrt(imp[:, None]), full_matrices=False)
        dx = min(6, ux.shape[1])
        zx = (ux[:, :dx] / np.sqrt(imp[:, None] + 1e-15)) * (sx[:dx] / (sx[0] + 1e-9))
        cc = c_mat - np.sum(imp[:, None] * c_mat, axis=0)
        uc, sc, _ = np.linalg.svd(cc * np.sqrt(imp[:, None]), full_matrices=False)
        dc = min(4, uc.shape[1])
        zc = (uc[:, :dc] / np.sqrt(imp[:, None] + 1e-15)) * (sc[:dc] / (sc[0] + 1e-9))
        lb = np.log(bias_arr).T
        lb = (lb - lb.mean(0)) / (lb.std(0) + 1e-9)
        feat = np.hstack([zx, 0.7 * zc, 0.5 * lb])

        ids, u0 = [], []
        for r in range(r_count):
            sl = np.arange(r * t_count, (r + 1) * t_count)
            fr = feat[sl]
            ir = imp[sl]
            br = base_arr[sl]
            d2 = np.sum((fr[:, None, :] - fr[None, :, :]) ** 2, axis=-1)
            chosen = [int(np.argmax(ir))]
            for _ in range(kr[r] - 1):
                dmin = np.min(d2[:, chosen], axis=1)
                chosen.append(int(np.argmax(ir * dmin)))
            assign = np.argmin(d2[:, chosen], axis=1)
            u_r = np.array([max(float(br[assign == j].sum()), 1e-9) for j in range(len(chosen))])
            u_r = rep_m[r] * u_r / u_r.sum()
            for j, ci in enumerate(chosen):
                ids.append(int(sl[ci]))
                u0.append(float(u_r[j]))

        ids = np.array(ids, dtype=int)
        u0 = np.array(u0, dtype=np.float64)
        reps = ids // t_count
        xs = x_flat[ids]
        cs = c_mat[ids]
        bs = bias_arr[:, ids]
        b_rows = 2 * s_steps + 1
        inv_b = 1.0 / b_rows
        w_axes = 1.0 / np.array([0.0533, 0.0400, 0.0666, 0.1339, 0.001112]) ** 2

        def unpack(z):
            u = np.empty(k, dtype=np.float64)
            for r in range(r_count):
                mask = reps == r
                zr = z[mask] - np.max(z[mask])
                er = np.exp(zr)
                u[mask] = rep_m[r] * er / np.sum(er)
            return u

        def val_and_grad(z):
            p = unpack(z)
            feed = p.copy()
            tape = []
            w_cur = np.empty((b_rows, k), dtype=np.float64)
            l_cur = np.empty(2 * s_steps, dtype=np.float64)
            stg = 0
            for alpha in (0.35, 0.48):
                for s in range(s_steps):
                    b_s = bs[s]
                    la = brentq(lambda x_: float(np.sum(feed / (1.0 + np.exp(-x_) / b_s)) - alpha), -40.0, 40.0, xtol=1e-14)
                    h_c = 1.0 / (1.0 + np.exp(-la) / b_s)
                    omh = 1.0 / (1.0 + np.exp(la) * b_s)
                    w_cur[stg] = (feed * h_c) / alpha
                    l_cur[stg] = la
                    tape.append((alpha, feed.copy(), h_c, omh, stg))
                    feed = (feed * omh) / (1.0 - alpha)
                    stg += 1
            w_cur[stg] = feed

            ma = np.einsum("bf,fnd->bnd", w_cur, xs)
            diff = xs[None, :, :, :] - ma[:, None, :, :]
            rnorm = np.sqrt(np.sum(diff * diff, axis=-1))
            aa = np.einsum("bf,bfn->bn", w_cur, rnorm)
            da = np.einsum("bf,bfid,bfjd->bij", w_cur, diff, diff)
            ha = w_cur @ cs
            dm, de, dd, dh, dl = ma - mf, aa - af, da - df, ha - hf, l_cur - lf
            loss = float(
                w_axes[0] * np.mean(np.sum(dm * dm, axis=(1, 2)) / v_tr)
                + w_axes[1] * np.mean(np.sum(de * de, axis=1) / v_tr)
                + w_axes[2] * np.mean(np.sum(dd * dd, axis=(1, 2)) / (v_tr * v_tr))
                + w_axes[3] * np.mean(np.sum(dh * dh, axis=1) / j_var)
                + w_axes[4] * np.mean(dl * dl)
            )
            g_ma = (2.0 * w_axes[0] * inv_b / v_tr)[:, None, None] * dm
            g_aa = (2.0 * w_axes[1] * inv_b / v_tr)[:, None] * de
            g_da = (2.0 * w_axes[2] * inv_b / (v_tr * v_tr))[:, None, None] * dd
            g_ha = (2.0 * w_axes[3] * inv_b / j_var)[:, None] * dh
            g_w = g_ha @ cs.T + np.einsum("bn,bfn->bf", g_aa, rnorm)
            inv_r = np.where(rnorm > 1e-12, 1.0 / np.maximum(rnorm, 1e-12), 0.0)
            g_ma -= np.einsum("bf,bn,bfn,bfnd->bnd", w_cur, g_aa, inv_r, diff)
            gdiff = np.einsum("bij,bfjd->bfid", g_da, diff)
            g_w += np.einsum("bfid,bfid->bf", gdiff, diff) + np.einsum("bnd,fnd->bf", g_ma, xs)
            g_l = (2.0 * w_axes[4] / (2 * s_steps)) * dl

            g_f = g_w[stg].copy()
            for alpha, f_in, h_c, omh, sg in reversed(tape):
                gu = g_w[sg]
                g_f_dir = gu * (h_c / alpha) + g_f * (omh / (1.0 - alpha))
                fhomh = f_in * h_c * omh
                g_la = g_l[sg] + float(np.sum(gu * (fhomh / alpha)) - np.sum(g_f * (fhomh / (1.0 - alpha))))
                g_f = g_f_dir - (g_la / float(np.sum(fhomh))) * h_c
            g_z = np.empty(k, dtype=np.float64)
            for r in range(r_count):
                mask = reps == r
                pr = p[mask]
                gpr = g_f[mask]
                g_z[mask] = pr * (gpr - np.dot(pr, gpr) / rep_m[r])
            return loss, g_z

        res = minimize(val_and_grad, np.log(np.maximum(u0, 1e-12)), jac=True, method="L-BFGS-B", options={"maxiter": 60, "ftol": 1e-12})
        return ids, unpack(res.x)
'''


def patch_file(src: pathlib.Path, dst: pathlib.Path, body: str):
    text = src.read_text(encoding="utf-8")
    marker = "    # EDIT BELOW\n"
    idx = text.index(marker) + len(marker)
    dst.write_text(text[:idx] + body.lstrip("\n"), encoding="utf-8")


def run_control(name: str, cluster_body: str | None, traj_body: str | None):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = pathlib.Path(tmp)
        ws = tmp_path / "workspace"
        logs = tmp_path / "logs"
        shutil.copytree(ENV_DIR, ws)
        logs.mkdir()
        if cluster_body is not None:
            patch_file(ENV_DIR / "cluster.py", ws / "cluster.py", cluster_body)
        if traj_body is not None:
            patch_file(ENV_DIR / "trajectory.py", ws / "trajectory.py", traj_body)

        t0 = time.monotonic()
        cmd = [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=1",
            "-e", "OMP_NUM_THREADS=1",
            "-e", "MKL_NUM_THREADS=1",
            "-e", "TORCH_NUM_THREADS=1",
            "-v", f"{ws}:/workspace",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{logs}:/logs/verifier",
            IMAGE,
            "bash", "/tests/test.sh",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        elapsed = time.monotonic() - t0
        reward = (logs / "reward.txt").read_text().strip() if (logs / "reward.txt").exists() else "MISSING"
        res_data = json.loads((logs / "results.json").read_text()) if (logs / "results.json").exists() else {}
        (OUT_DIR / f"{name}.json").write_text(json.dumps(res_data, indent=2) + "\n")
        counts = res_data.get("counts", {})
        pooled = res_data.get("metrics", {}).get("pooled", {})
        print(f"[{name}] rc={proc.returncode} reward={reward} elapsed={elapsed:.1f}s counts={counts}")
        if pooled:
            print("   pooled:", {k: round(v, 6) for k, v in pooled.items()})
        failed_fams = [f for f, d in res_data.get("families", {}).items() if d.get("fail", 0) > 0]
        print("   failed_families:", failed_fams)


def main():
    run_control("c1_nop", None, None)
    run_control("c2_standalone_bypass", CONTROL2_BYPASS_CLUSTER, PROFILES_EXACT)
    run_control("c3_decoupled_static", CONTROL3_DECOUPLED_CLUSTER, PROFILES_EXACT)
    run_control("c4_strong_competent_baseline", CONTROL4_STRONG_BASELINE_CLUSTER, PROFILES_EXACT)
    run_control("c5_r1_winning_strategy", CONTROL5_R1_STRATEGY_CLUSTER, PROFILES_EXACT)


if __name__ == "__main__":
    main()
