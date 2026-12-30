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
        """Strong competent baseline: exact 27-history Eulerian init + multi-restart C++ directed-cycle local search (1/2/3/4-cycles + minimax reweighting)."""
        import ctypes
        import numpy as np
        from pathlib import Path

        preview_scores, preview_mask, carry = self.review
        P = len(pairs)
        hd = preview_mask[:, 1:].long() + mask[:, 1:].long()
        hist = (hd[:, 0] + 3 * hd[:, 1] + 9 * hd[:, 2]).numpy()
        p = pairs.numpy()
        hl = np.ascontiguousarray(hist[p[:, 0]], dtype=np.int32)
        hr = np.ascontiguousarray(hist[p[:, 1]], dtype=np.int32)

        B = np.zeros((P, 27), dtype=np.float64)
        B[np.arange(P), hl] += 1.0
        B[np.arange(P), hr] -= 1.0
        Ub, sb, _ = np.linalg.svd(B, full_matrices=False)
        Ur = Ub[:, : int(np.sum(sb > 1e-10))]

        ch0 = scores.numpy()
        ch1 = (scores - preview_scores).numpy()
        chans = np.stack([ch0, ch1], axis=0)
        D = chans[:, p[:, 0], :, :] - chans[:, p[:, 1], :, :]
        D_flat = D.transpose(1, 0, 2, 3).reshape(P, 96)
        D_perp = D_flat - Ur @ (Ur.T @ D_flat)
        E = np.sum(D_perp ** 2, axis=0).reshape(2, 4, 12)
        for ch in range(2):
            for c in range(3):
                cols = (c, 3 + c, 6 + c, 9 + c)
                fl = 0.4 * 0.25 * sum(E[ch, 1, col] for col in cols)
                for col in cols:
                    if E[ch, 1, col] < fl:
                        E[ch, 1, col] = fl
        E = np.maximum(E, 1e-16)
        U = np.ascontiguousarray(D_perp / np.sqrt(E).reshape(1, 96), dtype=np.float64)
        C = np.ascontiguousarray(carry.numpy().reshape(96), dtype=np.float64)
        out_b = np.zeros(P, dtype=np.int64)

        lib = ctypes.CDLL(str(Path(__file__).resolve().parent / "ctrl5_search.so"))
        lib.solve_strong_baseline.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.solve_strong_baseline(
            P,
            hl.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            hr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            U.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            C.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_b.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )
        return torch.from_numpy(out_b)
