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
