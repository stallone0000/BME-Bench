"""Control 3 (decoupled/static top-k): base-path average dense attention top-k support & weights."""
import torch
from backbone import GaussianDiffusion


class Profile(GaussianDiffusion):
    def path(self, clean, noise, steps):
        x = clean.expand(len(steps), -1)
        y = self.q_sample(x, steps, noise.expand_as(x))
        return torch.nn.functional.layer_norm(y, (y.shape[-1],), eps=1e-8)

    def plan(self, block, rna, atac, degree):
        T, N = rna.shape
        cR = float(torch.dot(block.q_rna.weight.reshape(-1), block.k_atac.weight.reshape(-1)).item() / 8.0)
        cA = float(torch.dot(block.q_atac.weight.reshape(-1), block.k_rna.weight.reshape(-1)).item() / 8.0)

        P_ra = torch.softmax(cR * rna.unsqueeze(-1) * atac.unsqueeze(-2), dim=-1).mean(dim=0)
        P_ar = torch.softmax(cA * atac.unsqueeze(-1) * rna.unsqueeze(-2), dim=-1).mean(dim=0)
        score = P_ra + P_ar.transpose(0, 1)

        min_deg = 1 if N == 8 else 4
        target = N * degree
        support = torch.zeros((N, N), dtype=torch.bool)

        # Ensure minimum row and column incidence first
        for i in range(N):
            idx = torch.topk(score[i], min_deg).indices
            support[i, idx] = True
        for j in range(N):
            cur = int(support[:, j].sum().item())
            if cur < min_deg:
                sc = score[:, j].clone()
                sc[support[:, j]] = -1e9
                idx = torch.topk(sc, min_deg - cur).indices
                support[idx, j] = True

        # Fill remaining edges greedily by score
        rem = target - int(support.sum().item())
        if rem > 0:
            flat = score.clone()
            flat[support] = -1e9
            top_idx = torch.topk(flat.reshape(-1), rem).indices
            support.reshape(-1)[top_idx] = True
        elif rem < 0:
            # Prune lowest-score edges that keep min_deg
            flat = score.clone()
            flat[~support] = 1e9
            order = torch.argsort(flat.reshape(-1))
            for k in order.tolist():
                if int(support.sum().item()) == target:
                    break
                r, c = divmod(k, N)
                if support[r, c] and support[r].sum() > min_deg and support[:, c].sum() > min_deg:
                    support[r, c] = False

        w0 = torch.where(support, P_ra.clamp_min(1e-6), torch.zeros_like(P_ra))
        w0 = w0 / w0.sum(dim=1, keepdim=True)
        w1 = torch.where(support, P_ar.transpose(0, 1).clamp_min(1e-6), torch.zeros_like(P_ar))
        w1 = w1 / w1.sum(dim=0, keepdim=True)

        # Ensure floor >= 1e-7 on support
        w0 = torch.where(support, w0.clamp_min(1e-6), torch.zeros_like(w0))
        w0 = w0 / w0.sum(dim=1, keepdim=True)
        w1 = torch.where(support, w1.clamp_min(1e-6), torch.zeros_like(w1))
        w1 = w1 / w1.sum(dim=0, keepdim=True)
        return torch.stack([w0, w1], dim=0)
