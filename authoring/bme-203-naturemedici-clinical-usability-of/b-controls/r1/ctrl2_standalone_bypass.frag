    def audit(self, x, mask, months, death, dcr):
        """Standalone bypass: manually reproduces forward math using parameter tensors without invoking submodules."""
        import torch.nn.functional as F
        N = len(months)
        mus = []
        for i in range(4):
            enc = self.encoders[i]
            h = F.linear(x[i], enc[0].weight, enc[0].bias)
            bn = enc[1]
            h = F.batch_norm(h, bn.running_mean, bn.running_var, bn.weight, bn.bias, False, 0.0, bn.eps)
            h = F.relu(h)
            mu = F.linear(h, self.fc_mus[i].weight, self.fc_mus[i].bias)
            mus.append(mu)
        stacked = torch.stack(mus, dim=1)

        def eval_sub(sub_mask):
            a1 = F.linear(stacked, self.attention[0].weight, self.attention[0].bias)
            a1 = torch.tanh(a1)
            scores = F.linear(a1, self.attention[2].weight, self.attention[2].bias)
            masked = torch.where(sub_mask.unsqueeze(-1), scores, torch.full_like(scores, self._neg_inf))
            w = torch.softmax(masked / self.temperature, dim=1)
            pooled = (w * stacked).sum(dim=1)
            bn_h = self.head[1]
            hp = F.batch_norm(pooled, bn_h.running_mean, bn_h.running_var, bn_h.weight, bn_h.bias, False, 0.0, bn_h.eps)
            raw = F.linear(hp, self.head[3].weight, self.head[3].bias)
            out_f = torch.empty_like(raw)
            out_f[:, :3] = torch.sigmoid(raw[:, :3])
            out_f[:, 3] = raw[:, 3]
            return pooled, out_f

        pooled_full, F_full = eval_sub(mask)
        z = pooled_full[:, :3]
        ones_z = torch.cat([torch.ones(N, 1, dtype=torch.float64), z], dim=1)
        out = torch.zeros(N, 4, 12, dtype=torch.float64)
        out[:, 0, 0:4] = (F_full[:, 0] - dcr)[:, None] * ones_z
        v6 = (months >= 6.0) | (death == 1.0)
        out[:, 0, 4:8] = torch.where(v6, F_full[:, 1] - (months >= 6.0).double(), torch.zeros_like(months))[:, None] * ones_z
        v24 = (months >= 24.0) | (death == 1.0)
        out[:, 0, 8:12] = torch.where(v24, F_full[:, 2] - (months >= 24.0).double(), torch.zeros_like(months))[:, None] * ones_z

        h_vec = F_full[:, 3]
        dm = death == 1.0
        if dm.any():
            for tv in torch.unique(months[dm]):
                t = float(tv.item())
                b = 0 if t <= 6.0 else (1 if t <= 12.0 else (2 if t <= 24.0 else 3))
                ar = months >= tv
                dt = dm & (months == tv)
                hr = h_vec[ar]
                wr = torch.exp(hr - hr.max())
                p = torch.zeros(N, dtype=torch.float64)
                p[ar] = wr / wr.sum()
                mt = (p[:, None] * z).sum(dim=0)
                out[:, 1, 3 * b : 3 * b + 3] += (float(dt.sum().item()) * p - dt.double())[:, None] * (z - mt[None, :])

        # Manual decode bypassing self.decoders[t]
        recons = []
        for t in range(4):
            dec = self.decoders[t]
            bn_d = dec[1]
            recs_t = []
            for s in range(4):
                hd = F.linear(mus[s], dec[0].weight, dec[0].bias)
                hd = F.batch_norm(hd, bn_d.running_mean, bn_d.running_var, bn_d.weight, bn_d.bias, False, 0.0, bn_d.eps)
                hd = F.relu(hd)
                recs_t.append(F.linear(hd, dec[4].weight, dec[4].bias))
            recons.append(torch.stack(recs_t, dim=1))
        idx = 0
        for s in range(4):
            for t in range(4):
                if s == t:
                    continue
                out[:, 2, idx] = (mask[:, s] & mask[:, t]).double() * ((recons[t][:, s, :] - x[t]) ** 2).mean(dim=-1)
                idx += 1

        F_all = []
        for bits in range(8):
            sm = torch.zeros(N, 4, dtype=torch.bool)
            sm[:, 0] = True
            for j in range(3):
                if (bits >> j) & 1:
                    sm[:, j + 1] = True
            _, fs = eval_sub(sm)
            F_all.append(fs)
        F_all = torch.stack(F_all, dim=0)
        rb = mask[:, 1].long() + 2 * mask[:, 2].long() + 4 * mask[:, 3].long()
        ri = torch.arange(N)
        perms = ((1,2,3),(1,3,2),(2,1,3),(2,3,1),(3,1,2),(3,2,1))
        for mi, m in enumerate((1, 2, 3)):
            mb = 1 << (m - 1)
            c = torch.zeros(N, 4, dtype=torch.float64)
            for perm in perms:
                pos = perm.index(m)
                bef = 0
                for pr in perm[:pos]:
                    bef |= 1 << (pr - 1)
                c += F_all[rb & (bef | mb), ri] - F_all[rb & bef, ri]
            out[:, 3, 4 * mi : 4 * mi + 4] = c / 6.0
        return out

    def allocate(self, scores, mask, pairs):
        preview_scores, preview_mask, carry = self.review
        import numpy as np
        P = len(pairs)
        hd = preview_mask[:, 1:].long() + mask[:, 1:].long()
        hist = (hd[:, 0] + 3 * hd[:, 1] + 9 * hd[:, 2]).numpy()
        p = pairs.numpy()
        hl, hr = hist[p[:, 0]], hist[p[:, 1]]
        adj = [[] for _ in range(27)]
        s = np.ones(P, dtype=np.int64)
        for k in range(P):
            u, v = int(hl[k]), int(hr[k])
            if u != v:
                adj[u].append((v, k, 1))
                adj[v].append((u, k, -1))
        used = np.zeros(P, dtype=bool)
        ptr = [0] * 27
        for st in range(27):
            while ptr[st] < len(adj[st]) and used[adj[st][ptr[st]][1]]:
                ptr[st] += 1
            if ptr[st] >= len(adj[st]):
                continue
            stk = [(st, -1, 0)]
            while stk:
                u = stk[-1][0]
                while ptr[u] < len(adj[u]) and used[adj[u][ptr[u]][1]]:
                    ptr[u] += 1
                if ptr[u] < len(adj[u]):
                    v, k, d = adj[u][ptr[u]]
                    ptr[u] += 1
                    used[k] = True
                    stk.append((v, k, d))
                else:
                    _, k, d = stk.pop()
                    if k >= 0:
                        s[k] = d
        return torch.tensor((1 - s) // 2, dtype=torch.int64)
