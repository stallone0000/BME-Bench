"""Control 6: Ultra-strong OMP key selection + 4-stage penalty continuation L-BFGS (no Jacobian conservation)."""
COMPILER_BODY = """        import torch
        from tokenizers import KmersTokenizer

        k = panel.capacity
        tok = panel.tokens
        n_tok = tok.shape[1]
        model = panel.model

        with torch.no_grad():
            dense = model(tok)
            length = torch.where((tok[0] >= 3) & (tok[0] < 4099), 6, 1)
            length[0] = 0
            end = length.cumsum(0)[:, None]
            a_iv, b_iv = torch.tensor(panel.intervals).T
            f = ((end > a_iv) & (end - length[:, None] < b_iv)).double()
            att = torch.stack([dense["attention_map_1"], dense["attention_map_2"]])
            tracks = att @ f
            z_d = dense["embeddings"]
            mask = tok == 2
            x0 = model.table[tok] + model.pos[:n_tok]
            W = model.head._final_fc
            gram_w = W @ W.T / W.size(1)
            y_d = norm(F.gelu(z_d[mask] @ model.head._fc1))

            # Joint Gram-matrix OMP key selection
            x = x0
            grams = []
            for i, layer in enumerate(model.layers):
                m = layer.sa_layer
                v = m._linear_projection(norm(x), m.v).transpose(1, 2)
                v = torch.cat((v, 4.0 * f.expand(4, 3, -1, -1), torch.ones_like(v[..., :1])), -1)
                cols = (att[i].unsqueeze(-1) * v.unsqueeze(2)).permute(1, 0, 2, 4, 3).flatten(1, 3)
                grams.append(cols.mT @ cols)
                x = layer(x, None, None)["embeddings"]
            G = torch.cat(grams)
            rhs = G.sum(-1)
            diag = G.diagonal(dim1=1, dim2=2)
            ids = torch.tensor([0], dtype=torch.int64)
            for step in range(1, k + 1):
                M = G[:, ids][:, :, ids]
                beta = torch.linalg.solve(M + 1e-5 * torch.eye(step, dtype=torch.float64), rhs[:, ids, None]).squeeze(-1).clamp_min(0.02)
                if step < k:
                    res = rhs - (G[:, :, ids] @ beta[..., None]).squeeze(-1)
                    sc = (res.clamp_min(0.0).square() / diag.pow(0.85)).sum(0)
                    sc[ids] = -torch.inf
                    ids = torch.cat([ids, sc.argmax().reshape(1)])
            ids, order = ids.sort()
            init_b = beta[:, order].log().reshape(2, 3, -1)
            init_b = (init_b - init_b.mean(-1, keepdim=True)).clamp(-4.5, 4.5)

        if k < 10:
            return (ids, init_b.to(torch.float64))

        # 4-stage penalty continuation with strong-Wolfe L-BFGS (no exact Jacobian conservation)
        u = torch.atanh((init_b / 5.0).clamp(-0.98, 0.98)).detach().clone().requires_grad_(True)
        f_ids = f[ids]
        non_mask = ~mask[1:]

        for pen, iters in [(1e2, 25), (1e4, 25), (1e6, 25), (1e8, 25)]:
            opt = torch.optim.LBFGS(
                [u], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe"
            )
            def closure():
                opt.zero_grad()
                bias = 5.0 * torch.tanh(u)
                x = x0
                mass = []
                for i, layer in enumerate(model.layers):
                    un = norm(x)
                    m = layer.sa_layer
                    q = m._linear_projection(un, m.q).transpose(1, 2)
                    kk = m._linear_projection(un[:, ids], m.k).transpose(1, 2)
                    vv = m._linear_projection(un[:, ids], m.v).transpose(1, 2)
                    prob = ((q @ kk.transpose(-1, -2)) / (6.0 ** 0.5) + bias[i, :, None, :]).softmax(-1)
                    mass.append(prob @ f_ids)
                    x = x + (prob @ vv).transpose(1, 2).reshape_as(x) @ m.out
                    x = x + layer.mlp(x)
                un = norm(x)
                e = un - z_d
                d = (e[1:] - e[:1])[non_mask]
                r = norm(F.gelu(un[mask] @ model.head._fc1)) - y_d
                res = torch.stack(mass) - tracks
                ce = torch.stack([e[0].mean(0), e[1:].mean((0, 1))])
                ca = torch.stack([res[:, 0].mean((1, 2)), res[:, 1:].mean((1, 2, 3))])
                loss = (
                    e.square().mean() / (0.1 ** 2)
                    + d.square().mean() / (0.08 ** 2)
                    + res.square().mean() / (0.055 ** 2)
                    + (r @ gram_w * r).sum(1).mean() / (0.08 ** 2)
                    + pen * (ce.square().mean() + ca.square().mean())
                )
                loss.backward()
                return loss
            opt.step(closure)

        with torch.no_grad():
            bias = (5.0 * torch.tanh(u)).clamp(-5.0, 5.0)
        return (ids, bias.detach().clone())
"""
