"""Control 6: very strong decoupled-support NNLS baseline.
Uses the exact cleared-partition-function linear moment equations and scipy.optimize.nnls
independently on each RNA row and ATAC column to score edges, selects the shared 192-edge
support from the sum of independent weights (respecting min-degree >= 4), and refits exact
NNLS moment-matching weights on that shared support -- WITHOUT jointly coupled backward pruning.
"""
import numpy as np
import torch
from scipy.optimize import nnls
from backbone import GaussianDiffusion


def _row_matrix(src, dst, scale, idx):
    z = np.exp(scale * src[:, idx, None] * dst)
    z /= z.mean(axis=1, keepdims=True)
    m = (dst * z).mean(axis=1, keepdims=True)
    v = ((dst - m) ** 2 * z).mean(axis=1, keepdims=True)
    n = dst.shape[1]
    return np.vstack((z * (dst - m), 0.74 * z * ((dst - m) ** 2 - v), np.ones(n)))


class Profile(GaussianDiffusion):
    def path(self, clean, noise, steps):
        x = clean.expand(len(steps), -1)
        y = self.q_sample(x, steps, noise.expand_as(x))
        return torch.nn.functional.layer_norm(y, (y.shape[-1],), eps=1e-8)

    def plan(self, block, rna, atac, degree):
        T, N = rna.shape
        if T != 5:
            i = torch.arange(N)
            return ((i[:, None] - i) % N < degree).double().repeat(2, 1, 1) / degree

        cR = float(torch.dot(block.q_rna.weight.reshape(-1), block.k_atac.weight.reshape(-1)) / 8.0)
        cA = float(torch.dot(block.q_atac.weight.reshape(-1), block.k_rna.weight.reshape(-1)) / 8.0)
        x = rna.detach().cpu().numpy()
        y = atac.detach().cpu().numpy()

        mats_r = [_row_matrix(x, y, cR, i) for i in range(N)]
        mats_a = [_row_matrix(y, x, cA, j) for j in range(N)]
        rhs = np.zeros(mats_r[0].shape[0], dtype=np.float64)
        rhs[-1] = 1.0

        # Independent sparse NNLS on full support for each direction (decoupled!)
        score = np.zeros((N, N), dtype=np.float64)
        for i in range(N):
            w, _ = nnls(mats_r[i], rhs)
            if w.sum() > 0:
                w = w / w.sum()
            score[i, :] += w
        for j in range(N):
            w, _ = nnls(mats_a[j], rhs)
            if w.sum() > 0:
                w = w / w.sum()
            score[:, j] += w

        # Build shared support of size N * degree with min_deg >= 4 using decoupled score
        S = np.zeros((N, N), dtype=bool)
        for i in range(N):
            S[i, np.argsort(-score[i], kind="mergesort")[:4]] = True
        for j in range(N):
            cur = np.where(S[:, j])[0]
            if len(cur) < 4:
                rem = [int(i) for i in np.argsort(-score[:, j], kind="mergesort") if not S[i, j]]
                for i in rem[: 4 - len(cur)]:
                    S[i, j] = True

        target = N * degree
        need = target - int(S.sum())
        if need > 0:
            cand = [(-score[i, j], i, j) for i in range(N) for j in range(N) if not S[i, j]]
            cand.sort()
            for _, i, j in cand[:need]:
                S[i, j] = True

        # Refit exact cleared-partition NNLS weights on the shared support S
        W = np.zeros((2, N, N), dtype=np.float64)
        for i in range(N):
            ids = np.flatnonzero(S[i])
            w, _ = nnls(mats_r[i][:, ids], rhs)
            w = np.maximum(w, 1e-5)
            W[0, i, ids] = w / w.sum()
        for j in range(N):
            ids = np.flatnonzero(S[:, j])
            w, _ = nnls(mats_a[j][:, ids], rhs)
            w = np.maximum(w, 1e-5)
            W[1, ids, j] = w / w.sum()
        return torch.from_numpy(W)
