"""Control 4: Strong competent classical baseline — exact audit via model hooks, exact SVD
B-projection and survival-floored E_final scales, 8 Eulerian restarts + full greedy local search
over all self-loops, all 2-cycles on parallel arcs, and all 2-loop pairs (the exact caliber a
competent solver builds in 30-50 turns without deeper multi-cycle/discrepancy optimization)."""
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
        A = aud.reshape(aud.shape[0], 48)
        left = pairs_np[:, 0]; right = pairs_np[:, 1]
        D = A[left] - A[right]
        code = mask_np[:, 1].astype(np.int64) + 2*mask_np[:, 2].astype(np.int64) + 4*mask_np[:, 3].astype(np.int64)
        u = code[left]; v = code[right]
        B = np.zeros((P, 8), dtype=np.float64)
        B[np.arange(P), u] += 1.0; B[np.arange(P), v] -= 1.0
        U, sv, _ = np.linalg.svd(B, full_matrices=False)
        rank = int(np.sum(sv > 1e-12 * sv[0])) if (len(sv) and sv[0] > 0) else 0
        R = D - U[:, :rank] @ (U[:, :rank].T @ D) if rank > 0 else D.copy()
        E = np.sum(R * R, axis=0).reshape(4, 12)
        Ef = E.copy()
        for r in range(3):
            fl = 0.4 * float(np.mean(E[1, [r, 3+r, 6+r, 9+r]]))
            for band in range(4):
                Ef[1, 3*band + r] = max(Ef[1, 3*band + r], fl)
        Ef = np.maximum(Ef, 1e-16)
        V = R / np.sqrt(Ef.reshape(48))[None, :]
        G = V @ V.T
        diag = np.diag(G)
        self_loops = np.where(u == v)[0]
        non_loops = np.where(u != v)[0]

        rng = np.random.default_rng(2026)
        best_b = None; best_obj = float("inf")
        for _restart in range(8):
            adj = [[] for _ in range(8)]
            b = np.zeros(P, dtype=np.int64); used = np.zeros(P, dtype=bool)
            for k in range(P):
                if u[k] == v[k]:
                    b[k] = int(rng.integers(0, 2)); used[k] = True
                else:
                    adj[u[k]].append((v[k], k, 0)); adj[v[k]].append((u[k], k, 1))
            for nd in range(8): rng.shuffle(adj[nd])
            ptr = [0]*8
            for st in range(8):
                stk = [st]
                while stk:
                    cur = stk[-1]
                    while ptr[cur] < len(adj[cur]) and used[adj[cur][ptr[cur]][1]]: ptr[cur] += 1
                    if ptr[cur] < len(adj[cur]):
                        nx, ek, ori = adj[cur][ptr[cur]]; ptr[cur] += 1; used[ek] = True; b[ek] = ori; stk.append(nx)
                    else: stk.pop()

            s = 1.0 - 2.0 * b
            g = s @ V; h = G @ s
            dir_e = [[[] for _ in range(8)] for _ in range(8)]
            for k in non_loops:
                if b[k] == 0: dir_e[u[k]][v[k]].append(int(k))
                else: dir_e[v[k]][u[k]].append(int(k))

            def do_flip(edges):
                nonlocal g, h
                for k in edges:
                    of = u[k] if b[k] == 0 else v[k]
                    ot = v[k] if b[k] == 0 else u[k]
                    if of != ot:
                        dir_e[of][ot].remove(k); dir_e[ot][of].append(k)
                    ds = -2.0 * s[k]
                    s[k] = -s[k]; b[k] = 1 - b[k]
                    g = g + ds * V[k]; h = h + ds * G[k]

            for _ in range(60):
                best_d = -1e-12; best_mv = None
                if len(self_loops) > 0:
                    d1 = 4.0 * (-s[self_loops] * h[self_loops] + diag[self_loops])
                    idx = int(np.argmin(d1))
                    if d1[idx] < best_d:
                        best_d = float(d1[idx]); best_mv = [int(self_loops[idx])]
                for a in range(8):
                    for c in range(a + 1, 8):
                        if dir_e[a][c] and dir_e[c][a]:
                            e1 = np.array(dir_e[a][c], dtype=np.int64)
                            e2 = np.array(dir_e[c][a], dtype=np.int64)
                            d1 = 4.0 * (-s[e1] * h[e1] + diag[e1])
                            d2 = 4.0 * (-s[e2] * h[e2] + diag[e2])
                            mat = d1[:, None] + d2[None, :] + 8.0 * (s[e1][:, None] * s[e2][None, :]) * G[np.ix_(e1, e2)]
                            idx = int(np.argmin(mat))
                            i1, i2 = divmod(idx, len(e2))
                            if mat[i1, i2] < best_d:
                                best_d = float(mat[i1, i2]); best_mv = [int(e1[i1]), int(e2[i2])]
                if len(self_loops) >= 2:
                    sl = self_loops
                    d1 = 4.0 * (-s[sl] * h[sl] + diag[sl])
                    s_sl = s[sl]
                    mat = d1[:, None] + d1[None, :] + 8.0 * (s_sl[:, None] * s_sl[None, :]) * G[np.ix_(sl, sl)]
                    np.fill_diagonal(mat, 1e9)
                    idx = int(np.argmin(mat))
                    i1, i2 = divmod(idx, len(sl))
                    if mat[i1, i2] < best_d:
                        best_d = float(mat[i1, i2]); best_mv = [int(sl[i1]), int(sl[i2])]
                if best_mv is not None:
                    do_flip(best_mv)
                else:
                    break

            obj = float(np.dot(g, g))
            if obj < best_obj:
                best_obj = obj; best_b = b.copy()
        return torch.from_numpy(best_b)
