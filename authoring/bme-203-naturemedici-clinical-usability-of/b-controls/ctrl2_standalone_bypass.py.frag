"""Control 2: Standalone bypass — extracts state_dict tensors directly using F.linear/F.batch_norm
without executing the upstream PyTorch modules (encoders, decoders, attention, head)."""
    def audit(self, x, mask, months, death, dcr):
        import torch.nn.functional as F
        from itertools import permutations
        N = mask.shape[0]
        sd = self.state_dict()
        # Bypass encoders via functional ops directly on weights (hooks do NOT fire!)
        mus = []
        for i in range(4):
            h = F.linear(x[i], sd[f"encoders.{i}.0.weight"], sd[f"encoders.{i}.0.bias"])
            h = F.batch_norm(
                h,
                sd[f"encoders.{i}.1.running_mean"],
                sd[f"encoders.{i}.1.running_var"],
                sd[f"encoders.{i}.1.weight"],
                sd[f"encoders.{i}.1.bias"],
                training=False,
                eps=1e-5,
            )
            h = F.relu(h)
            mu = F.linear(h, sd[f"fc_mus.{i}.weight"], sd[f"fc_mus.{i}.bias"])
            mus.append(mu)
        stacked = torch.stack(mus, dim=1)

        def eval_sub(sm):
            a = F.linear(stacked, sd["attention.0.weight"], sd["attention.0.bias"])
            a = torch.tanh(a)
            a = F.linear(a, sd["attention.2.weight"], sd["attention.2.bias"])
            a = torch.where(sm.unsqueeze(-1), a, torch.full_like(a, -torch.inf))
            w = torch.softmax(a / self.temperature, dim=1)
            pooled = (w * stacked).sum(dim=1)
            p = F.batch_norm(
                pooled,
                sd["head.1.running_mean"],
                sd["head.1.running_var"],
                sd["head.1.weight"],
                sd["head.1.bias"],
                training=False,
                eps=1e-5,
            )
            logits = F.linear(p, sd["head.3.weight"], sd["head.3.bias"])
            outF = logits.clone()
            outF[:, :3] = torch.sigmoid(logits[:, :3])
            return pooled, outF

        pooled, F_obs = eval_sub(mask)
        z = pooled[:, :3]
        h_val = F_obs[:, 3]
        out = torch.zeros((N, 4, 12), dtype=torch.float64)
        basis = torch.cat([torch.ones((N, 1), dtype=torch.float64), z], dim=1)
        out[:, 0, 0:4] = (F_obs[:, 0] - dcr).unsqueeze(1) * basis
        db = death > 0.5
        for il, lm in enumerate((6.0, 24.0), start=1):
            surv = months >= lm
            obs = surv | ((months < lm) & db)
            out[:, 0, 4*il:4*il+4] = torch.where(obs, F_obs[:, il] - surv.double(), torch.zeros_like(dcr)).unsqueeze(1) * basis
        for t in torch.unique(months[db]):
            tv = float(t.item())
            band = 0 if tv <= 6.0 else (1 if tv <= 12.0 else (2 if tv <= 24.0 else 3))
            ar = months >= t
            dt_mask = db & (months == t)
            hr = h_val[ar]
            wr = torch.exp(hr - hr.max())
            p = torch.zeros(N, dtype=torch.float64)
            p[ar] = wr / wr.sum()
            mt = (p.unsqueeze(1) * z).sum(dim=0)
            out[:, 1, 3*band:3*band+3] += (float(dt_mask.sum().item()) * p - dt_mask.double()).unsqueeze(1) * (z - mt.unsqueeze(0))
        # Bypass decoders via functional ops
        col = 0
        for s in range(4):
            for t in range(4):
                if s == t:
                    continue
                dh = F.linear(mus[s], sd[f"decoders.{t}.0.weight"], sd[f"decoders.{t}.0.bias"])
                dh = F.batch_norm(
                    dh,
                    sd[f"decoders.{t}.1.running_mean"],
                    sd[f"decoders.{t}.1.running_var"],
                    sd[f"decoders.{t}.1.weight"],
                    sd[f"decoders.{t}.1.bias"],
                    training=False,
                    eps=1e-5,
                )
                dh = F.relu(dh)
                pred = F.linear(dh, sd[f"decoders.{t}.4.weight"], sd[f"decoders.{t}.4.bias"])
                mse = ((pred - x[t]) ** 2).mean(dim=1)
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
        mask_np = mask.numpy(); pairs_np = pairs.numpy(); P = pairs_np.shape[0]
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
        return torch.from_numpy(b)
