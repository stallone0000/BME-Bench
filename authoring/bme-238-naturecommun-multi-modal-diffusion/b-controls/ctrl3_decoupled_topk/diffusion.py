"""Control 3: decoupled attention top-k support with uniform weights."""
import numpy as np
import torch
from backbone import GaussianDiffusion


class Profile(GaussianDiffusion):
    def path(self, clean, noise, steps):
        x = clean.expand(len(steps), -1)
        y = self.q_sample(x, steps, noise.expand_as(x))
        return torch.nn.functional.layer_norm(y, (y.shape[-1],), eps=1e-8)

    def plan(self, block, rna, atac, degree):
        n = rna.shape[-1]
        min_deg = 4 if n >= 12 else min(degree, n)
        _, _, _, _, pr, pa = block._forward(rna.unsqueeze(1), atac.unsqueeze(1))
        sc = (pr.mean(dim=0) + pa.mean(dim=0).transpose(0, 1)).detach().cpu().numpy()

        S = np.zeros((n, n), dtype=bool)
        for i in range(n):
            S[i, np.argsort(-sc[i], kind="mergesort")[:min_deg]] = True
        for j in range(n):
            cur = np.where(S[:, j])[0]
            if len(cur) < min_deg:
                order = np.argsort(-sc[:, j], kind="mergesort")
                rem = [int(i) for i in order if not S[i, j]]
                for i in rem[: min_deg - len(cur)]:
                    S[i, j] = True

        target = n * degree
        cur_nnz = int(S.sum())
        if cur_nnz < target:
            cand = [(-sc[i, j], i, j) for i in range(n) for j in range(n) if not S[i, j]]
            cand.sort()
            for _, i, j in cand[: target - cur_nnz]:
                S[i, j] = True

        W = np.zeros((2, n, n), dtype=np.float64)
        for i in range(n):
            cols = np.where(S[i])[0]
            W[0, i, cols] = 1.0 / len(cols)
        for j in range(n):
            rows = np.where(S[:, j])[0]
            W[1, rows, j] = 1.0 / len(rows)
        return torch.from_numpy(W)
