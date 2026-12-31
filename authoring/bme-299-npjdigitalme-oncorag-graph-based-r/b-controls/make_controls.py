"""Generate private wrong-control reranker.py files for Role B discrimination testing."""
from pathlib import Path

ENV_RERANKER = Path(
    "/data/shared/benchmarks/bme-bench/tasks/bme-299-npjdigitalme-oncorag-graph-based-r/environment/reranker.py"
)
OUT_DIR = Path(
    "/data/shared/benchmarks/bme-bench/authoring/bme-299-npjdigitalme-oncorag-graph-based-r/b-controls"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

orig_src = ENV_RERANKER.read_text(encoding="utf-8")
marker = "    def reconcile(self, case):"
PREFIX = orig_src[: orig_src.index(marker)]

# Control 1: nop (untouched starter)
(OUT_DIR / "control1_nop.py").write_text(orig_src, encoding="utf-8")

# Control 2: standalone-bypass (modifies prefix & score(), ignores upstream graph affinity)
bypass_src = '''"""Standalone bypass ignoring upstream graph reranker."""
import numpy as np

class GraphReranker:
    def __init__(self, *args, **kwargs):
        pass

    def score(self, features):
        n = len(features)
        return np.eye(n, dtype=np.float32)

    def reconcile(self, case):
        T, K, _ = case["depth"].shape
        B = T - 1
        P = np.broadcast_to(np.eye(K, dtype=float)[None, :, :], (B, K, K)).copy()
        Y = np.full((B, K, 2), -1, dtype=int)
        for b, genes in enumerate(case["panels"]):
            for j, g in enumerate(genes):
                for m in case["candidates"][g]:
                    if not m["family"] and not m["planned"] and m["call"] != "NA":
                        Y[b, int(m["row"]), j] = int(m["id"])
        return P, Y
'''
(OUT_DIR / "control2_standalone_bypass.py").write_text(bypass_src, encoding="utf-8")

# Control 3: decoupled/naive (valid doubly-stochastic exact S_5 on affinity + centered dates only, NO DNA!)
decoupled_body = '''    def reconcile(self, case):
        import itertools
        import math
        import numpy as np
        from scipy.optimize import linear_sum_assignment
        from scipy.special import logsumexp

        depth = np.asarray(case["depth"], dtype=float)
        day = np.asarray(case["day"], dtype=float)
        aff = np.asarray(case["affinity"], dtype=float)
        T, K, _ = depth.shape
        B = T - 1

        cand_id = np.full((B, K, 2), -1, dtype=int)
        cand_call = np.full((B, K, 2), "NA", dtype=object)
        for b, genes in enumerate(case["panels"]):
            for j, g in enumerate(genes):
                for m in case["candidates"][g]:
                    if not m["family"] and not m["planned"] and m["gene"] == g:
                        r = int(m["row"])
                        cand_id[b, r, j] = int(m["id"])
                        cand_call[b, r, j] = str(m["call"])

        perms = np.array(list(itertools.permutations(range(K))), dtype=int)
        idx_s = np.arange(K)[None, :]

        def exact_marg(W):
            sc = W[idx_s, perms].sum(axis=1)
            sc = sc - logsumexp(sc)
            pr = np.exp(sc)
            Pm = np.zeros((K, K), dtype=float)
            for s in range(K):
                np.add.at(Pm[s], perms[:, s], pr)
            return Pm

        P = np.zeros((B, K, K), dtype=float)
        Y = np.full((B, K, 2), -1, dtype=int)
        reg_day = day[0]
        for b in range(B):
            u = slice((b + 1) * K, (b + 2) * K)
            W = 1.4 * np.log1p(2.2 * aff[u, :K].T) + 1.0 * np.log1p(2.2 * aff[:K, u])
            d_rep = day[b + 1]
            if np.sum(~np.isnan(reg_day)) >= 2 and np.sum(~np.isnan(d_rep)) >= 2:
                delta = float(np.nanmedian(d_rep) - np.nanmedian(reg_day))
                diff = d_rep[None, :] - reg_day[:, None]
                resid = np.where(np.isnan(diff), 0.0, diff - delta)
                W += np.where(np.isnan(diff), 0.0, np.logaddexp(math.log(0.92) - 0.5 * (resid / 14.0) ** 2 - math.log(14.0 * math.sqrt(2 * math.pi)), math.log(0.08 / 200.0)))
            P[b] = exact_marg(W)
            r_ind, c_ind = linear_sum_assignment(-P[b])
            for s, i in zip(r_ind, c_ind):
                if P[b, s, i] >= 0.70:
                    for j in range(2):
                        if cand_call[b, i, j] != "NA" and cand_id[b, i, j] >= 0:
                            Y[b, s, j] = cand_id[b, i, j]
        return P, Y
'''
(OUT_DIR / "control3_decoupled_naive.py").write_text(PREFIX + decoupled_body, encoding="utf-8")

# Control 4A: strong competent classical baseline (matched-scale pairwise DNA vs register + centered dates + affinity + exact S_5 + tuned threshold, NO multi-batch pooling!)
c4a_body = '''    def reconcile(self, case):
        import itertools
        import math
        import numpy as np
        from scipy.optimize import linear_sum_assignment
        from scipy.special import logsumexp

        depth = np.asarray(case["depth"], dtype=float)
        alt = np.asarray(case["alt"], dtype=float)
        ref = depth - alt
        purity = np.asarray(case["purity"], dtype=float)
        day = np.asarray(case["day"], dtype=float)
        aff = np.asarray(case["affinity"], dtype=float)
        T, K, L = depth.shape
        B = T - 1

        cand_id = np.full((B, K, 2), -1, dtype=int)
        cand_call = np.full((B, K, 2), "NA", dtype=object)
        for b, genes in enumerate(case["panels"]):
            for j, g in enumerate(genes):
                for m in case["candidates"][g]:
                    if not m["family"] and not m["planned"] and m["gene"] == g:
                        r = int(m["row"])
                        cand_id[b, r, j] = int(m["id"])
                        cand_call[b, r, j] = str(m["call"])

        perms = np.array(list(itertools.permutations(range(K))), dtype=int)
        idx_s = np.arange(K)[None, :]

        def exact_marg(W):
            sc = W[idx_s, perms].sum(axis=1)
            sc = sc - logsumexp(sc)
            pr = np.exp(sc)
            Pm = np.zeros((K, K), dtype=float)
            for s in range(K):
                np.add.at(Pm[s], perms[:, s], pr)
            return Pm

        eps = 0.015
        q1_0 = np.clip(0.5 * purity[0, :, None] * 0.85 * (1 - eps) + (1 - 0.5 * purity[0, :, None] * 0.85) * eps, 1e-4, 1 - 1e-4)
        ll1_0 = alt[0] * np.log(q1_0) + ref[0] * np.log(1 - q1_0) + math.log(0.45)
        ll0_0 = alt[0] * math.log(eps) + ref[0] * math.log(1 - eps) + math.log(0.55)
        z0 = np.logaddexp(ll1_0, ll0_0)
        lp1_0, lp0_0 = ll1_0 - z0, ll0_0 - z0

        P = np.zeros((B, K, K), dtype=float)
        Y = np.full((B, K, 2), -1, dtype=int)
        reg_day = day[0]

        for b in range(B):
            q1_b = np.clip(0.5 * purity[b + 1, :, None] * 0.85 * (1 - eps) + (1 - 0.5 * purity[b + 1, :, None] * 0.85) * eps, 1e-4, 1 - 1e-4)
            ll1_b = alt[b + 1] * np.log(q1_b) + ref[b + 1] * np.log(1 - q1_b)
            ll0_b = alt[b + 1] * math.log(eps) + ref[b + 1] * math.log(1 - eps)
            W_dna = np.logaddexp(lp1_0[:, None, :] + ll1_b[None, :, :], lp0_0[:, None, :] + ll0_b[None, :, :]).sum(axis=2)

            d_rep = day[b + 1]
            if np.sum(~np.isnan(reg_day)) >= 2 and np.sum(~np.isnan(d_rep)) >= 2:
                delta = float(np.nanmedian(d_rep) - np.nanmedian(reg_day))
                diff = d_rep[None, :] - reg_day[:, None]
                resid = np.where(np.isnan(diff), 0.0, diff - delta)
                W_date = np.where(np.isnan(diff), 0.0, np.logaddexp(math.log(0.92) - 0.5 * (resid / 14.0) ** 2 - math.log(14.0 * math.sqrt(2 * math.pi)), math.log(0.08 / 200.0)))
            else:
                W_date = np.zeros((K, K))

            u = slice((b + 1) * K, (b + 2) * K)
            W_aff = 1.4 * np.log1p(2.2 * aff[u, :K].T) + 1.0 * np.log1p(2.2 * aff[:K, u])
            P[b] = exact_marg(W_dna + W_date + W_aff)
            r_ind, c_ind = linear_sum_assignment(-P[b])
            for s, i in zip(r_ind, c_ind):
                if P[b, s, i] >= 0.72:
                    for j in range(2):
                        if cand_call[b, i, j] != "NA" and cand_id[b, i, j] >= 0:
                            Y[b, s, j] = cand_id[b, i, j]
        return P, Y
'''
(OUT_DIR / "control4a_strong_pairwise.py").write_text(PREFIX + c4a_body, encoding="utf-8")

# Control 4B: ultra-strong baseline (joint multi-batch EM + exact S_5 + matched-scale raw robust date + fixed threshold 0.75, NO batch date offset / NO NA-risk)
c4b_body = '''    def reconcile(self, case):
        import itertools
        import math
        import numpy as np
        from scipy.optimize import linear_sum_assignment
        from scipy.special import logsumexp

        depth = np.asarray(case["depth"], dtype=float)
        alt = np.asarray(case["alt"], dtype=float)
        ref = depth - alt
        purity = np.asarray(case["purity"], dtype=float)
        day = np.asarray(case["day"], dtype=float)
        aff = np.asarray(case["affinity"], dtype=float)
        T, K, L = depth.shape
        B = T - 1

        cand_id = np.full((B, K, 2), -1, dtype=int)
        cand_call = np.full((B, K, 2), "NA", dtype=object)
        for b, genes in enumerate(case["panels"]):
            for j, g in enumerate(genes):
                for m in case["candidates"][g]:
                    if not m["family"] and not m["planned"] and m["gene"] == g:
                        r = int(m["row"])
                        cand_id[b, r, j] = int(m["id"])
                        cand_call[b, r, j] = str(m["call"])

        perms = np.array(list(itertools.permutations(range(K))), dtype=int)
        idx_s = np.arange(K)[None, :]

        def exact_marg(W):
            sc = W[idx_s, perms].sum(axis=1)
            sc = sc - logsumexp(sc)
            pr = np.exp(sc)
            Pm = np.zeros((K, K), dtype=float)
            for s in range(K):
                np.add.at(Pm[s], perms[:, s], pr)
            return Pm

        W_aff_reg = np.zeros((B, K, K), dtype=float)
        for b in range(B):
            u = slice((b + 1) * K, (b + 2) * K)
            W_aff_reg[b] = 1.4 * np.log1p(2.2 * aff[u, :K].T) + 1.0 * np.log1p(2.2 * aff[:K, u])

        reg_day = day[0]
        W_date_raw = np.zeros((B, K, K), dtype=float)
        for b in range(B):
            diff = day[b + 1][None, :] - reg_day[:, None]
            resid = np.where(np.isnan(diff), 0.0, diff)
            W_date_raw[b] = np.where(np.isnan(diff), 0.0, np.logaddexp(math.log(0.90) - 0.5 * (resid / 14.0) ** 2 - math.log(14.0 * math.sqrt(2 * math.pi)), math.log(0.10 / 200.0)))

        c_grid = np.array([0.0, 0.85], dtype=float)
        log_c_prior = np.log(np.array([0.55, 0.45], dtype=float))
        eps = 0.015
        vaf = 0.5 * purity[:, :, None, None] * c_grid[None, None, None, :]
        q = np.clip(vaf * (1.0 - eps) + (1.0 - vaf) * eps, 1e-4, 1.0 - 1e-4)
        ll_slice = 0.85 * (alt[:, :, :, None] * np.log(q) + ref[:, :, :, None] * np.log(1.0 - q))

        P = np.zeros((B, K, K), dtype=float)
        for b in range(B):
            P[b] = exact_marg(W_aff_reg[b] + W_date_raw[b])

        for _ in range(6):
            P_new = np.zeros_like(P)
            for b in range(B):
                lg_lo = np.broadcast_to(log_c_prior[None, None, :], (K, L, 2)).copy()
                lg_lo += ll_slice[0]
                for b2 in range(B):
                    if b2 != b:
                        lg_lo += np.einsum("si,ilg->slg", P[b2], ll_slice[b2 + 1])
                lg_lo -= logsumexp(lg_lo, axis=2, keepdims=True)
                W_dna = logsumexp(lg_lo[:, None, :, :] + ll_slice[b + 1][None, :, :, :], axis=3).sum(axis=2)
                P_new[b] = exact_marg(W_dna + W_aff_reg[b] + W_date_raw[b])
            P = 0.7 * P_new + 0.3 * P

        Y = np.full((B, K, 2), -1, dtype=int)
        for b in range(B):
            r_ind, c_ind = linear_sum_assignment(-P[b])
            for s, i in zip(r_ind, c_ind):
                if P[b, s, i] >= 0.75:
                    for j in range(2):
                        if cand_call[b, i, j] != "NA" and cand_id[b, i, j] >= 0:
                            Y[b, s, j] = cand_id[b, i, j]
        return P, Y
'''
(OUT_DIR / "control4b_strong_joint_no_offset.py").write_text(PREFIX + c4b_body, encoding="utf-8")

# Control 4C: full joint EM + date offsets + batch error + cross-batch affinity + exact S_5 + adaptive date scale, NO selective abstention (MAP release all non-NA)
c4c_body = '''    def reconcile(self, case):
        import itertools
        import math
        import numpy as np
        from scipy.optimize import linear_sum_assignment
        from scipy.special import logsumexp

        depth = np.asarray(case["depth"], dtype=float)
        alt = np.asarray(case["alt"], dtype=float)
        ref = depth - alt
        purity = np.asarray(case["purity"], dtype=float)
        day = np.asarray(case["day"], dtype=float)
        aff = np.asarray(case["affinity"], dtype=float)
        T, K, L = depth.shape
        B = T - 1

        cand_id = np.full((B, K, 2), -1, dtype=int)
        cand_call = np.full((B, K, 2), "NA", dtype=object)
        for b, genes in enumerate(case["panels"]):
            for j, g in enumerate(genes):
                for m in case["candidates"][g]:
                    if not m["family"] and not m["planned"] and m["gene"] == g:
                        r = int(m["row"])
                        cand_id[b, r, j] = int(m["id"])
                        cand_call[b, r, j] = str(m["call"])

        perms = np.array(list(itertools.permutations(range(K))), dtype=int)
        idx_s = np.arange(K)[None, :]

        def exact_marg(W):
            sc = W[idx_s, perms].sum(axis=1)
            sc = sc - logsumexp(sc)
            pr = np.exp(sc)
            Pm = np.zeros((K, K), dtype=float)
            for s in range(K):
                np.add.at(Pm[s], perms[:, s], pr)
            return Pm

        W_aff_reg = np.zeros((B, K, K), dtype=float)
        for b in range(B):
            u = slice((b + 1) * K, (b + 2) * K)
            W_aff_reg[b] = 1.4 * np.log1p(2.2 * aff[u, :K].T) + 1.0 * np.log1p(2.2 * aff[:K, u])

        aff_bb = np.zeros((B, B, K, K), dtype=float)
        for b1 in range(B):
            s1 = slice((b1 + 1) * K, (b1 + 2) * K)
            for b2 in range(B):
                if b1 == b2:
                    continue
                s2 = slice((b2 + 1) * K, (b2 + 2) * K)
                aff_bb[b1, b2] = 0.5 * (np.log1p(2.0 * aff[s1, s2]) + np.log1p(2.0 * aff[s2, s1].T))

        reg_day = day[0]
        reg_std = float(np.nanstd(reg_day)) if np.sum(~np.isnan(reg_day)) >= 2 else 14.0
        sigma_d = max(5.0, min(25.0, 0.35 * reg_std if np.isfinite(reg_std) and reg_std > 0 else 14.0))

        def date_w(b, P_prev=None):
            d_rep = day[b + 1]
            if np.sum(~np.isnan(reg_day)) < 2 or np.sum(~np.isnan(d_rep)) < 2:
                return np.zeros((K, K), dtype=float)
            diff = d_rep[None, :] - reg_day[:, None]
            if P_prev is None:
                delta = float(np.nanmedian(d_rep) - np.nanmedian(reg_day))
            else:
                vals, wts = [], []
                for s in range(K):
                    for i in range(K):
                        if not np.isnan(diff[s, i]) and P_prev[s, i] > 0.05:
                            vals.append(diff[s, i]); wts.append(P_prev[s, i])
                if vals:
                    order = np.argsort(vals)
                    vals, wts = np.array(vals)[order], np.array(wts)[order]
                    cw = np.cumsum(wts)
                    delta = float(vals[np.searchsorted(cw, 0.5 * cw[-1])])
                else:
                    delta = float(np.nanmedian(d_rep) - np.nanmedian(reg_day))
            resid = np.where(np.isnan(diff), 0.0, diff - delta)
            ll = np.logaddexp(math.log(0.92) - 0.5 * (resid / sigma_d) ** 2 - math.log(sigma_d * math.sqrt(2 * math.pi)), math.log(0.08 / 200.0))
            return np.where(np.isnan(diff), 0.0, ll)

        P = np.zeros((B, K, K), dtype=float)
        for b in range(B):
            P[b] = exact_marg(W_aff_reg[b] + date_w(b, None))

        c_grid = np.array([0.0, 0.55, 0.90], dtype=float)
        log_c_prior = np.log(np.array([0.55, 0.15, 0.30], dtype=float))
        eps_tl = np.full((T, L), 0.014, dtype=float)

        def comp_ll(earr):
            vaf = 0.5 * purity[:, :, None, None] * c_grid[None, None, None, :]
            e = earr[:, None, :, None]
            q = np.clip(vaf * (1.0 - e) + (1.0 - vaf) * e, 1e-4, 1.0 - 1e-4)
            return 0.85 * (alt[:, :, :, None] * np.log(q) + ref[:, :, :, None] * np.log(1.0 - q))

        for _ in range(8):
            ll_s = comp_ll(eps_tl)
            lg = np.broadcast_to(log_c_prior[None, None, :], (K, L, 3)).copy() + ll_s[0]
            for b in range(B):
                lg += np.einsum("si,ilg->slg", P[b], ll_s[b + 1])
            lg -= logsumexp(lg, axis=2, keepdims=True)
            gam = np.exp(lg)
            for t in range(T):
                p_abs = gam[:, :, 0] if t == 0 else (P[t - 1].T @ gam[:, :, 0])
                eps_tl[t] = np.clip((0.45 + (p_abs * alt[t]).sum(axis=0)) / (35.0 + (p_abs * depth[t]).sum(axis=0)), 0.005, 0.15)
            ll_s = comp_ll(eps_tl)
            P_new = np.zeros_like(P)
            for b in range(B):
                lg_lo = np.broadcast_to(log_c_prior[None, None, :], (K, L, 3)).copy() + ll_s[0]
                for b2 in range(B):
                    if b2 != b:
                        lg_lo += np.einsum("si,ilg->slg", P[b2], ll_s[b2 + 1])
                lg_lo -= logsumexp(lg_lo, axis=2, keepdims=True)
                W_dna = logsumexp(lg_lo[:, None, :, :] + ll_s[b + 1][None, :, :, :], axis=3).sum(axis=2)
                W_ac = np.zeros((K, K), dtype=float)
                for b2 in range(B):
                    if b2 != b:
                        W_ac += P[b2] @ aff_bb[b2, b]
                P_new[b] = exact_marg(W_dna + W_aff_reg[b] + (0.45 / max(1, B - 1)) * W_ac + date_w(b, P[b]))
            P = 0.7 * P_new + 0.3 * P

        P = np.clip(P, 0.0, 1.0)
        Y = np.full((B, K, 2), -1, dtype=int)
        for b in range(B):
            r_ind, c_ind = linear_sum_assignment(-P[b])
            for s, i in zip(r_ind, c_ind):
                for j in range(2):
                    if cand_call[b, i, j] != "NA" and cand_id[b, i, j] >= 0:
                        Y[b, s, j] = cand_id[b, i, j]
        return P, Y
'''
(OUT_DIR / "control4c_strong_joint_no_abstain.py").write_text(PREFIX + c4c_body, encoding="utf-8")

# Independent adaptive principled reference solver
principled_body = c4c_body.replace(
'''        for b in range(B):
            r_ind, c_ind = linear_sum_assignment(-P[b])
            for s, i in zip(r_ind, c_ind):
                for j in range(2):
                    if cand_call[b, i, j] != "NA" and cand_id[b, i, j] >= 0:
                        Y[b, s, j] = cand_id[b, i, j]''',
'''        for b in range(B):
            is_na = (cand_call[b] == "NA")
            P_na = P[b] @ is_na.astype(float)
            util = np.zeros((K, K, 2), dtype=float)
            do_rel = np.zeros((K, K, 2), dtype=bool)
            for s in range(K):
                for i in range(K):
                    p_si = P[b, s, i]
                    for j in range(2):
                        c = cand_call[b, i, j]
                        if c == "NA" or cand_id[b, i, j] < 0:
                            continue
                        u = 1.0 * p_si - 2.5 * (1.0 - p_si) - 3.0 * P_na[s, j]
                        if u > 0.0:
                            util[s, i, j] = u
                            do_rel[s, i, j] = True
            r_ind, c_ind = linear_sum_assignment(-util.sum(axis=2))
            for s, i in zip(r_ind, c_ind):
                for j in range(2):
                    if do_rel[s, i, j]:
                        Y[b, s, j] = cand_id[b, i, j]'''
)
(OUT_DIR / "blind_principled_reference.py").write_text(PREFIX + principled_body, encoding="utf-8")
print("Updated 6 control/reference files in", OUT_DIR)
