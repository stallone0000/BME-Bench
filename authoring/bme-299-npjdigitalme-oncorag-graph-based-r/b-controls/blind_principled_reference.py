"""Context reranking for linked molecular reports."""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

class GraphReranker:
    """Construct a small graph from reranked sentences and diffuse relevance scores."""

    def __init__(
        self,
        max_sentences: int = 128,
        similarity_threshold: float = 0.01,
        max_neighbors: int = 12,
        num_layers: int = 2,
        alpha: float = 0.6,
    ) -> None:
        self.max_sentences = max_sentences
        self.similarity_threshold = similarity_threshold
        self.max_neighbors = max_neighbors
        self.num_layers = max(1, num_layers)
        self.alpha = alpha

    def score(self, features):
        adjacency = self._build_adjacency(features)
        propagated = self._propagate(features, adjacency)
        return propagated @ features.T

    def _build_adjacency(self, features: NDArray[np.float32]) -> NDArray[np.float32]:
        if features.size == 0:
            return np.zeros((0, 0), dtype=np.float32)

        norms = np.linalg.norm(features, axis=1, keepdims=True) + 1e-8
        normalized = features / norms
        similarity = normalized @ normalized.T
        np.fill_diagonal(similarity, 0.0)

        if self.similarity_threshold > 0.0:
            similarity[similarity < self.similarity_threshold] = 0.0

        n = similarity.shape[0]
        if self.max_neighbors and self.max_neighbors < n:
            for i in range(n):
                row = similarity[i]
                if np.count_nonzero(row) <= self.max_neighbors:
                    continue
                keep_idx = np.argpartition(row, -self.max_neighbors)[-self.max_neighbors :]
                mask = np.ones_like(row, dtype=bool)
                mask[keep_idx] = False
                similarity[i][mask] = 0.0

        # Symmetrize to encourage mutual influence.
        similarity = np.maximum(similarity, similarity.T)
        np.fill_diagonal(similarity, 1.0)

        row_sum = similarity.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1.0
        return similarity / row_sum

    def _propagate(self, features: NDArray[np.float32], adjacency: NDArray[np.float32]) -> NDArray[np.float32]:
        propagated = features.copy()
        base = features.copy()
        for _ in range(self.num_layers):
            propagated = adjacency @ propagated
            propagated = self.alpha * propagated + (1.0 - self.alpha) * base
            propagated = np.maximum(propagated, 0.0)
        return propagated

    def reconcile(self, case):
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
                        Y[b, s, j] = cand_id[b, i, j]
        return P, Y
