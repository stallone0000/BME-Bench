"""Control 3: Decoupled/naive — exact audit through model hooks, exact Eulerian mask balance,
but optimizes ONLY Block 0 (endpoint calibration) and ignores cross-block coupling & B-projected scales."""
    def audit(self, x, mask, months, death, dcr):
        from itertools import permutations
        N = mask.shape[0]
        mus, _ = self.encode_all(x)
        stacked = torch.stack(mus, dim=1)
        def eval_sub(sm):
            w = self._masked_attention_scores(stacked, sm, apply_softmax=True)
            pooled = (w * stacked).sum(dim=1)
            logits = self.head(pooled)
            outF = logits.clone()
            outF[:, :3] = torch.sigmoid(logits[:, :3])
            return pooled, outF
        pooled, F_obs = eval_sub(mask)
        z = pooled[:, :3]; h_val = F_obs[:, 3]
        out = torch.zeros((N, 4, 12), dtype=torch.float64)
        basis = torch.cat([torch.ones((N, 1), dtype=torch.float64), z], dim=1)
        out[:, 0, 0:4] = (F_obs[:, 0] - dcr).unsqueeze(1) * basis
        db = death > 0.5
        for il, lm in enumerate((6.0, 24.0), start=1):
            surv = months >= lm; obs = surv | ((months < lm) & db)
            out[:, 0, 4*il:4*il+4] = torch.where(obs, F_obs[:, il] - surv.double(), torch.zeros_like(dcr)).unsqueeze(1) * basis
        for t in torch.unique(months[db]):
            tv = float(t.item())
            band = 0 if tv <= 6.0 else (1 if tv <= 12.0 else (2 if tv <= 24.0 else 3))
            ar = months >= t; dt_mask = db & (months == t)
            hr = h_val[ar]; wr = torch.exp(hr - hr.max())
            p = torch.zeros(N, dtype=torch.float64); p[ar] = wr / wr.sum()
            mt = (p.unsqueeze(1) * z).sum(dim=0)
            out[:, 1, 3*band:3*band+3] += (float(dt_mask.sum().item()) * p - dt_mask.double()).unsqueeze(1) * (z - mt.unsqueeze(0))
        recons = self.decode_all(mus)
        col = 0
        for s in range(4):
            for t in range(4):
                if s == t: continue
                mse = ((recons[t][:, s, :] - x[t]) ** 2).mean(dim=1)
                out[:, 2, col] = torch.where(mask[:, s] & mask[:, t], mse, torch.zeros_like(mse))
                col += 1
        F_tab = torch.empty((8, N, 4), dtype=torch.float64)
        for bits in range(8):
            sm = torch.zeros((N, 4), dtype=torch.bool); sm[:, 0] = True
            for b in range(3):
                if bits & (1 << b): sm[:, b + 1] = True
            F_tab[bits] = eval_sub(sm)[1]
        rb = mask[:, 1].long() + 2 * mask[:, 2].long() + 4 * mask[:, 3].long()
        rows = torch.arange(N)
        for mi, m in enumerate((1, 2, 3)):
            mb = 1 << (m - 1)
            acc = torch.zeros((N, 4), dtype=torch.float64)
            for perm in permutations((1, 2, 3)):
                bef = 0
                for q in perm:
                    if q == m: break
                    bef |= 1 << (q - 1)
                acc += F_tab[rb & (bef | mb), rows] - F_tab[rb & bef, rows]
            out[:, 3, 4*mi:4*mi+4] = acc / 6.0
        return out

    def allocate(self, scores, mask, pairs):
        import numpy as np
        aud = scores.numpy(); mask_np = mask.numpy(); pairs_np = pairs.numpy()
        P = pairs_np.shape[0]
        # Decoupled: optimize only Block 0 (12 cols) without projecting out B or balancing Blocks 1-3!
        D0 = aud[pairs_np[:, 0], 0, :] - aud[pairs_np[:, 1], 0, :]
        denom = np.maximum(np.sum(D0 * D0, axis=0), 1e-16)
        V = D0 / np.sqrt(denom)[None, :]
        code = mask_np[:, 1].astype(int) + 2*mask_np[:, 2].astype(int) + 4*mask_np[:, 3].astype(int)
        u = code[pairs_np[:, 0]]; v = code[pairs_np[:, 1]]
        adj = [[] for _ in range(8)]; b = np.zeros(P, dtype=np.int64); used = np.zeros(P, dtype=bool)
        for k in range(P):
            if u[k] == v[k]: used[k] = True
            else: adj[u[k]].append((v[k], k, 0)); adj[v[k]].append((u[k], k, 1))
        ptr = [0]*8
        for st in range(8):
            stk = [st]
            while stk:
                cur = stk[-1]
                while ptr[cur] < len(adj[cur]) and used[adj[cur][ptr[cur]][1]]: ptr[cur] += 1
                if ptr[cur] < len(adj[cur]):
                    nx, ek, ori = adj[cur][ptr[cur]]; ptr[cur] += 1; used[ek] = True; b[ek] = ori; stk.append(nx)
                else: stk.pop()
        s = 1.0 - 2.0 * b; g = s @ V
        self_loops = np.where(u == v)[0]
        for _ in range(20):
            imp = False
            for k in self_loops:
                dv = (-2.0 * s[k]) * V[k]
                if 2.0 * float(np.dot(g, dv)) + float(np.dot(dv, dv)) < -1e-12:
                    s[k] = -s[k]; b[k] = 1 - b[k]; g = g + dv; imp = True
            if not imp: break
        return torch.from_numpy(b)
