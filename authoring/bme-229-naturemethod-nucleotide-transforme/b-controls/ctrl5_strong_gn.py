"""Control 5: Strong competent baseline + post-hoc Gauss-Newton projection onto exact bias manifold."""
COMPILER_BODY = """        import torch
        from tokenizers import KmersTokenizer

        k = panel.capacity
        n_tok = panel.tokens.shape[1]
        dna = panel.dna
        toks, _ = KmersTokenizer().tokenize(dna)
        spans = [None]
        pos = 0
        for tok in toks[1:]:
            spans.append((pos, pos + len(tok)))
            pos += len(tok)

        mem = torch.zeros((n_tok, 4), dtype=torch.float64)
        for t in range(1, n_tok):
            s, e = spans[t]
            for g, (a, b) in enumerate(panel.intervals):
                if max(s, a) < min(e, b):
                    mem[t, g] = 1.0

        with torch.no_grad():
            dense = panel.model(panel.tokens)
            z_d = dense["embeddings"]
            y_d = dense["logits"]
            a1 = dense["attention_map_1"]
            a2 = dense["attention_map_2"]
            m_d = torch.stack([a1 @ mem, a2 @ mem], dim=0)
            non_mask = panel.tokens[1:] != 2
            dz_d = (z_d[1:] - z_d[0:1])[non_mask]
            bz_d = torch.stack([z_d[0:1].mean(dim=(0, 1)), z_d[1:4].mean(dim=(0, 1))], dim=0)
            bm_d = torch.stack([m_d[:, 0:1].mean(dim=(1, 2, 3)), m_d[:, 1:4].mean(dim=(1, 2, 3))], dim=0)

            mass = a1.mean(dim=(0, 1, 2)) + a2.mean(dim=(0, 1, 2))
            mask_freq = (panel.tokens[1:] == 2).to(torch.float64).mean(dim=0)
            x0 = panel.model.table[panel.tokens[0]] + panel.model.pos[:n_tok]
            x0_c = x0 - x0.mean(dim=0, keepdim=True)
            lev = (x0_c ** 2).sum(dim=-1)
            lev = lev / lev.mean().clamp_min(1e-8)
            importance = mass / mass.mean().clamp_min(1e-8) + 0.6 * mask_freq + 0.25 * lev

            chosen = [0]
            used = {0}
            for g in range(4):
                in_g = [t for t in range(1, n_tok) if mem[t, g] > 0.5 and t not in used]
                in_g.sort(key=lambda t: float(importance[t]), reverse=True)
                for t in in_g[:2]:
                    if len(chosen) < k:
                        chosen.append(t)
                        used.add(t)
            rem = [t for t in range(1, n_tok) if t not in used]
            rem.sort(key=lambda t: float(importance[t]), reverse=True)
            for t in rem:
                if len(chosen) >= k:
                    break
                chosen.append(t)
                used.add(t)
            ids = torch.tensor(sorted(chosen), dtype=torch.int64)

        if k < 10:
            return (ids, torch.zeros((2, 3, k), dtype=torch.float64))

        mem_ids = mem[ids]
        u = torch.zeros((2, 3, k), dtype=torch.float64, requires_grad=True)

        opt = torch.optim.LBFGS(
            [u], lr=1.0, max_iter=35, history_size=20, line_search_fn="strong_wolfe"
        )
        def closure():
            opt.zero_grad()
            bias = 5.0 * torch.tanh(u)
            cand = panel.model(panel.tokens, ids, bias)
            z_c = cand["embeddings"]
            y_c = cand["logits"]
            m_c = torch.stack(
                [cand["attention_map_1"] @ mem_ids, cand["attention_map_2"] @ mem_ids], dim=0
            )
            st = torch.sqrt(torch.mean((z_c - z_d) ** 2) + 1e-18)
            dz_c = (z_c[1:] - z_c[0:1])[non_mask]
            rsp = torch.sqrt(torch.mean((dz_c - dz_d) ** 2) + 1e-18)
            occ = torch.sqrt(torch.mean((m_c - m_d) ** 2) + 1e-18)
            y_err = torch.sqrt(torch.mean((y_c - y_d) ** 2) + 1e-18)
            rd = 0.5 * (y_err + rsp)
            bz_c = torch.stack([z_c[0:1].mean(dim=(0, 1)), z_c[1:4].mean(dim=(0, 1))], dim=0)
            bm_c = torch.stack([m_c[:, 0:1].mean(dim=(1, 2, 3)), m_c[:, 1:4].mean(dim=(1, 2, 3))], dim=0)
            sb2 = torch.mean((bz_c - bz_d) ** 2)
            ob2 = torch.mean((bm_c - bm_d) ** 2)
            loss = (
                (st / 0.142) ** 2
                + (rsp / 0.094) ** 2
                + (occ / 0.060) ** 2
                + (rd / 0.093) ** 2
                + 1e4 * (sb2 + ob2)
            )
            loss.backward()
            return loss
        opt.step(closure)

        # Post-hoc damped Gauss-Newton projection onto exact 50 bias constraints
        bias = (5.0 * torch.tanh(u.detach())).clamp(-5.0, 5.0)
        for _ in range(8):
            b = bias.detach().clone().requires_grad_(True)
            cand = panel.model(panel.tokens, ids, b)
            z_c = cand["embeddings"]
            m_c = torch.stack(
                [cand["attention_map_1"] @ mem_ids, cand["attention_map_2"] @ mem_ids], dim=0
            )
            bz_c = torch.stack([z_c[0:1].mean(dim=(0, 1)), z_c[1:4].mean(dim=(0, 1))], dim=0)
            bm_c = torch.stack([m_c[:, 0:1].mean(dim=(1, 2, 3)), m_c[:, 1:4].mean(dim=(1, 2, 3))], dim=0)
            dbz = bz_c - bz_d
            dbm = bm_c - bm_d
            if max(float(torch.sqrt(torch.mean(dbz.detach() ** 2))), float(torch.sqrt(torch.mean(dbm.detach() ** 2)))) < 1e-10:
                break
            c = torch.cat([dbz[:, :-1].reshape(-1), dbm.reshape(-1)])
            jac = []
            for idx in range(c.numel()):
                g = torch.autograd.grad(c[idx], b, retain_graph=(idx < c.numel() - 1))[0]
                jac.append(g.reshape(-1))
            J = torch.stack(jac, dim=0)
            A = J @ J.T + 1e-11 * torch.eye(c.numel(), dtype=torch.float64)
            lam = torch.linalg.solve(A, c.detach())
            db = -(J.T @ lam).reshape_as(bias)
            c_norm = float(c.detach().norm())
            step = 1.0
            for _ in range(8):
                cand_b = (bias + step * db).clamp(-5.0, 5.0)
                with torch.no_grad():
                    c2_out = panel.model(panel.tokens, ids, cand_b)
                    z2 = c2_out["embeddings"]
                    m2 = torch.stack([c2_out["attention_map_1"] @ mem_ids, c2_out["attention_map_2"] @ mem_ids], dim=0)
                    dbz2 = torch.stack([z2[0:1].mean(dim=(0, 1)), z2[1:4].mean(dim=(0, 1))], dim=0) - bz_d
                    dbm2 = torch.stack([m2[:, 0:1].mean(dim=(1, 2, 3)), m2[:, 1:4].mean(dim=(1, 2, 3))], dim=0) - bm_d
                    c2_norm = float(torch.cat([dbz2[:, :-1].reshape(-1), dbm2.reshape(-1)]).norm())
                if c2_norm < c_norm:
                    bias = cand_b
                    break
                step *= 0.5
            else:
                break

        return (ids, bias.detach().clone())
"""
