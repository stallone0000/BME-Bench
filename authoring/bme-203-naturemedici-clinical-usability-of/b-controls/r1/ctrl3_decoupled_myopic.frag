    def audit(self, x, mask, months, death, dcr):
        N = len(months)
        mus, _ = self.encode_all(x)
        stacked = torch.stack(mus, dim=1)

        def eval_sub(sub_mask):
            w = self._masked_attention_scores(stacked, sub_mask, apply_softmax=True)
            pooled = (w * stacked).sum(dim=1)
            raw = self.head(pooled)
            F_out = torch.empty_like(raw)
            F_out[:, :3] = torch.sigmoid(raw[:, :3])
            F_out[:, 3] = raw[:, 3]
            return pooled, F_out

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

        recons = self.decode_all(mus)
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
        """Decoupled/myopic control: conserves 27 histories but optimizes ONLY final cut (Channel 0) ignoring Channel 1 and carry."""
        import numpy as np
        preview_scores, preview_mask, carry = self.review
        P = len(pairs)
        hd = preview_mask[:, 1:].long() + mask[:, 1:].long()
        hist = (hd[:, 0] + 3 * hd[:, 1] + 9 * hd[:, 2]).numpy()
        p = pairs.numpy()
        hl, hr = hist[p[:, 0]], hist[p[:, 1]]
        B = np.zeros((P, 27), dtype=np.float64)
        B[np.arange(P), hl] += 1.0
        B[np.arange(P), hr] -= 1.0
        Ub, sb, _ = np.linalg.svd(B, full_matrices=False)
        Ur = Ub[:, : int(np.sum(sb > 1e-10))]

        # Only Channel 0 (ignores Channel 1 and ignores carry!)
        sc = scores.numpy()
        D0 = (sc[p[:, 0]] - sc[p[:, 1]]).reshape(P, 48)
        D0p = D0 - Ur @ (Ur.T @ D0)
        E0 = np.maximum(np.sum(D0p ** 2, axis=0), 1e-16)
        U0 = D0p / np.sqrt(E0)[None, :]

        # Eulerian init + self-loops & 2-cycles on Channel 0 only
        adj = [[] for _ in range(27)]
        s = np.ones(P, dtype=np.float64)
        for k in range(P):
            u, v = int(hl[k]), int(hr[k])
            if u != v:
                adj[u].append((v, k, 1.0))
                adj[v].append((u, k, -1.0))
        used = np.zeros(P, dtype=bool)
        ptr = [0] * 27
        for st in range(27):
            while ptr[st] < len(adj[st]) and used[adj[st][ptr[st]][1]]:
                ptr[st] += 1
            if ptr[st] >= len(adj[st]):
                continue
            stk = [(st, -1, 0.0)]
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

        L = s @ U0
        loops = [k for k in range(P) if hl[k] == hr[k]]
        for _ in range(15):
            imp = False
            for k in loops:
                dL = -2.0 * s[k] * U0[k]
                if np.dot(L + dL, L + dL) < np.dot(L, L) - 1e-12:
                    s[k] = -s[k]
                    L = L + dL
                    imp = True
            if not imp:
                break
        return torch.tensor(((1.0 - s) / 2.0).round().astype(np.int64), dtype=torch.int64)
