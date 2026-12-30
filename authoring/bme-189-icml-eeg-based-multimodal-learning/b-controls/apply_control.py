"""Apply a named Role-B control patch to /workspace inside a fresh container, then run /tests/test.sh."""
import ast
import pathlib
import sys

WORKSPACE = pathlib.Path("/workspace")

MID_POINT_BODY = '''
        k = self.k.to(dtype=torch.float64, device=x.device)
        x64 = x.to(dtype=torch.float64)
        squeeze_m = False
        if w is None:
            P = x64.shape[-2]
            wn = torch.full((*x64.shape[:-2], 1, P), 1.0 / P, dtype=torch.float64, device=x64.device)
            squeeze_m = True
        else:
            wn = w.to(dtype=torch.float64, device=x64.device)
            wn = wn / wn.sum(dim=-1, keepdim=True)
        avg = torch.matmul(wn, x64)
        denom = (-self.inner(avg, avg, keepdim=True)).clamp_min(1e-30).sqrt()
        p = k.sqrt() * avg / denom
        x_flip = x64.clone()
        x_flip[..., 0].neg_()
        for _ in range(100):
            ip = torch.matmul(p, x_flip.transpose(-1, -2))
            c = (-ip / k).clamp_min(1.0)
            theta = torch.acosh(c)
            small = theta < 1e-5
            t2 = theta * theta
            ratio = torch.where(
                small,
                1.0 - t2 / 6.0 + 7.0 * t2 * t2 / 360.0,
                theta / torch.sinh(theta.clamp_min(1e-5)),
            )
            v = torch.matmul(wn * ratio, x64)
            v_norm = (-self.inner(v, v, keepdim=True)).clamp_min(1e-30).sqrt()
            p_new = k.sqrt() * v / v_norm
            if (p_new - p).abs().max().item() < 1e-13:
                p = p_new
                break
            p = p_new
        if squeeze_m:
            p = p.squeeze(-2)
        return p
'''

SIMILARITY_BODY = '''
        k = self.manifold.k.to(dtype=inner_products.dtype, device=inner_products.device)
        c = (-inner_products / k).clamp_min(1.0)
        d = torch.acosh(c)
        return -k * (d * d)
'''

HELPER_MODULE = '''"""Local helper module for Role B independent controls."""
import numpy as np


def exact_posterior(case, approx_mode="exact"):
    waves = case["waves"]
    y = case["y"]
    gain = case["gain"]
    mask = case["mask"]
    delay = case["delay"]
    mix = case["mix"]
    cov = case["cov"]
    retain = case["retain"]
    p0 = case["p0"]
    renew = case["renew"]
    dwell = case["dwell"]
    init = case["init"]
    source = case["source"]
    h0 = case["h0"]
    contact = case["contact"]

    if approx_mode == "decoupled_static":
        cov_d = np.zeros_like(cov)
        for h in range(4):
            cov_d[h] = np.diag(np.diag(cov[h]))
        cov = cov_d
        dwell = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (5, 1))

    B, T = mask.shape
    src_pair = np.empty((4, 3, 9, 100), dtype=np.float64)
    for h in range(4):
        for m in range(3):
            d = int(delay[h, m])
            for u in range(3):
                for v in range(3):
                    idx = 3 * u + v
                    src_pair[h, m, idx, :d] = waves[m, u, 100 - d:]
                    src_pair[h, m, idx, d:] = waves[m, v, :100 - d]

    e_idx = np.arange(729)
    ci, cj = e_idx // 27, e_idx % 27
    p0_idx = 3 * (ci // 9) + (cj // 9)
    p1_idx = 3 * ((ci // 3) % 3) + ((cj // 3) % 3)
    p2_idx = 3 * (ci % 3) + (cj % 3)

    obs_info = {}
    for mv in range(8):
        obs_ch = [o for o in range(3) if (mv >> o) & 1]
        if not obs_ch:
            obs_info[mv] = None
            continue
        obs_idx = np.concatenate([np.arange(100 * o, 100 * o + 100) for o in obs_ch])
        n_obs = len(obs_idx)
        logdet = np.empty(4)
        phi_inv = np.empty((4, 3, 9, n_obs))
        gram = np.empty((4, 3, 3, 9, 9))
        chol_L = np.empty((4, n_obs, n_obs))
        for h in range(4):
            C_sub = cov[h][np.ix_(obs_idx, obs_idx)]
            L = np.linalg.cholesky(C_sub)
            chol_L[h] = L
            logdet[h] = 2.0 * np.log(np.diag(L)).sum()
            phis = []
            for m in range(3):
                phi_m = (mix[h, obs_ch, m][None, :, None] * src_pair[h, m, :, None, :]).reshape(9, n_obs)
                phis.append(phi_m)
                z = np.linalg.solve(L, phi_m.T)
                phi_inv[h, m] = np.linalg.solve(L.T, z).T
            for m1 in range(3):
                for m2 in range(3):
                    gram[h, m1, m2] = phis[m1] @ phi_inv[h, m2].T
        obs_info[mv] = (obs_idx, n_obs, logdet, chol_L, phi_inv, gram)

    log_retain = np.log(np.clip(retain, 1e-300, 1.0))
    L_log = np.empty((B, T, 4, 729))
    y_flat = y.reshape(B, T, 300)
    for mv in range(8):
        pos = np.argwhere(mask == mv)
        if len(pos) == 0:
            continue
        bs, ts = pos[:, 0], pos[:, 1]
        if mv == 0:
            L_log[bs, ts] = log_retain[:, 0][None, :, None]
            continue
        obs_idx, n_obs, logdet, chol_L, phi_inv, gram = obs_info[mv]
        y_sel = y_flat[bs, ts][:, obs_idx]
        g_sel = gain[bs, ts]
        const = -0.5 * n_obs * np.log(2.0 * np.pi)
        out = np.empty((len(bs), 4, 729))
        for h in range(4):
            z = np.linalg.solve(chol_L[h], y_sel.T)
            y_quad = np.sum(z * z, axis=0)
            lin0 = g_sel[:, 0:1] * (y_sel @ phi_inv[h, 0].T)
            lin1 = g_sel[:, 1:2] * (y_sel @ phi_inv[h, 1].T)
            lin2 = g_sel[:, 2:3] * (y_sel @ phi_inv[h, 2].T)
            d0 = (g_sel[:, 0:1] ** 2) * np.diag(gram[h, 0, 0])[None, :]
            d1 = (g_sel[:, 1:2] ** 2) * np.diag(gram[h, 1, 1])[None, :]
            d2 = (g_sel[:, 2:3] ** 2) * np.diag(gram[h, 2, 2])[None, :]
            c01 = (2.0 * g_sel[:, 0] * g_sel[:, 1])[:, None] * gram[h, 0, 1][p0_idx, p1_idx][None, :]
            c02 = (2.0 * g_sel[:, 0] * g_sel[:, 2])[:, None] * gram[h, 0, 2][p0_idx, p2_idx][None, :]
            c12 = (2.0 * g_sel[:, 1] * g_sel[:, 2])[:, None] * gram[h, 1, 2][p1_idx, p2_idx][None, :]
            q_form = (y_quad[:, None] - 2.0 * (lin0[:, p0_idx] + lin1[:, p1_idx] + lin2[:, p2_idx])
                      + d0[:, p0_idx] + d1[:, p1_idx] + d2[:, p2_idx] + c01 + c02 + c12)
            out[:, h, :] = log_retain[h, mv] + const - 0.5 * logdet[h] - 0.5 * q_form
        L_log[bs, ts] = out

    L_max = L_log.max(axis=(2, 3), keepdims=True)
    L_prob = np.exp(L_log - L_max).reshape(B, T, 4, 27, 27)
    T_mr = np.zeros((5, 4, 5, 4))
    for s in range(5):
        for r_idx in range(1, 4):
            T_mr[s, r_idx, s, r_idx - 1] = 1.0
        for s_next in range(5):
            T_mr[s, 0, s_next, :] = renew[s, s_next] * dwell[s_next, :]
    T_mr_flat = T_mr.reshape(20, 20)

    tilde_alphas = np.empty((T, B, 5, 4, 4, 27))
    scales = np.empty((T, B))
    h_init = np.einsum("h,shk->sk", h0, contact)
    ta0 = p0[:, None, None, None] * dwell[:, :, None, None] * h_init[:, None, :, None] * init[:, None, None, :]
    ta = np.broadcast_to(ta0[None], (B, 5, 4, 4, 27)).copy()

    for t in range(T):
        tilde_alphas[t] = ta
        W_t = source[None, :, None, :, :] * L_prob[:, t, None, :, :, :]
        alpha = np.einsum("bsrhi,bshij->bsrhj", ta, W_t)
        sc = alpha.sum(axis=(1, 2, 3, 4))
        scales[t] = sc
        alpha /= sc[:, None, None, None, None]
        if t < T - 1:
            a_mr = np.einsum("bmhj,mn->bnhj", alpha.reshape(B, 20, 4, 27), T_mr_flat).reshape(B, 5, 4, 4, 27)
            ta = np.einsum("bsrhi,shk->bsrki", a_mr, contact)

    q = np.empty((B, T, 729))
    beta = np.ones((B, 5, 4, 4, 27))
    for t in range(T - 1, -1, -1):
        W_t = source[None, :, None, :, :] * L_prob[:, t, None, :, :, :]
        M_t = np.einsum("bsrhi,bsrhj->bshij", tilde_alphas[t], beta)
        edge_unnorm = np.einsum("bshij,bshij->bij", M_t, W_t).reshape(B, 729)
        edge_unnorm /= edge_unnorm.sum(axis=1, keepdims=True)
        q[:, t, :] = edge_unnorm
        if t > 0:
            tb = np.einsum("bshij,bsrhj->bsrhi", W_t, beta)
            hb = np.einsum("shk,bsrki->bsrhi", contact, tb)
            beta = np.einsum("mn,bnhi->bmhi", T_mr_flat, hb.reshape(B, 20, 4, 27)).reshape(B, 5, 4, 4, 27)
            beta /= scales[t][:, None, None, None, None]
    return q


def _tables(case, bank):
    waves = case["waves"]
    A, Z, R = bank
    k_fus = 1.0 / float(np.mean(case["curvature"]))
    r = np.sqrt(k_fus)
    s = Z[:, 1:]
    n = np.linalg.norm(s, axis=-1, keepdims=True)
    L = np.where(n > 0.0, s * (r * np.arcsinh(n / r) / np.maximum(n, 1e-30)), 0.0)
    e_idx = np.arange(729)
    ci, cj = e_idx // 27, e_idx % 27
    F_wave = np.empty((3, 729, 100))
    F_wave[0] = waves[0, cj // 9]
    F_wave[1] = waves[1, (cj // 3) % 3]
    F_wave[2] = waves[2, cj % 3]
    ms = np.array([np.mean(waves[m] ** 2) for m in range(3)])
    J = np.stack([
        ((ci // 9) != (cj // 9)).astype(np.float64),
        (((ci // 3) % 3) != ((cj // 3) % 3)).astype(np.float64),
        ((ci % 3) != (cj % 3)).astype(np.float64),
    ], axis=-1)
    A_flat = A.reshape(729, -1)
    return dict(F_wave=F_wave, ms=ms, J=J, A=A_flat, L=L, R=R,
                V_A=float(np.var(A_flat, axis=0, ddof=0).mean()),
                V_L=float(np.var(L, axis=0, ddof=0).mean()),
                V_R=float(np.var(R, axis=0, ddof=0).mean()))


def run_control(case, bank, mode):
    B, T = case["mask"].shape
    tabs = _tables(case, bank)
    q = exact_posterior(case, approx_mode="decoupled_static" if mode == "decoupled_static" else "exact")
    weights = dict(wave=1.0 / 0.205, gap=1.4 / 0.0336, change=1.0 / 0.0185,
                   routing=1.1 / 0.0485, latent=1.0 / 0.0353, readout=1.0 / 0.0309)
    s_chg = np.sqrt(weights["change"] / 3.0)
    s_rot = np.sqrt(weights["routing"] / (36.0 * tabs["V_A"]))
    s_lat = np.sqrt(weights["latent"] / (8.0 * tabs["V_L"]))
    s_rdo = np.sqrt(weights["readout"] / (5.0 * tabs["V_R"]))
    Phi_e = np.concatenate([tabs["J"] * s_chg, tabs["A"] * s_rot, tabs["L"] * s_lat, tabs["R"] * s_rdo], axis=1)
    G_e = Phi_e @ Phi_e.T
    N_e = np.diag(G_e)
    W27 = [tabs["F_wave"][m, :27] for m in range(3)]
    G_w = [((W27[m] @ W27[m].T) / (100.0 * tabs["ms"][m])) for m in range(3)]
    N_w = [np.diag(G_w[m]) for m in range(3)]
    total_miss = sum(int(np.sum(((case["mask"] >> m) & 1) == 0)) for m in range(3))
    gap_mult = (B * T * 3.0) / max(total_miss, 1)
    q_mat = q.reshape(B, T, 27, 27)
    node_marg = np.zeros((B, T + 1, 27))
    node_marg[:, 0] = q_mat[:, 0].sum(axis=2)
    node_marg[:, 1:] = q_mat.sum(axis=2)
    dot_e = (q @ Phi_e) @ Phi_e.T
    dot_w = [node_marg[:, 1:] @ G_w[m] for m in range(3)]

    tracks = np.empty((B, T + 1, 2), dtype=np.int64)

    if mode == "single_track":
        for b in range(B):
            dp = np.zeros(27)
            back = np.empty((T, 27), dtype=np.int32)
            for t in range(T):
                mv = int(case["mask"][b, t])
                lw = [weights["wave"] / 3.0 + (weights["gap"] * gap_mult / 3.0 if not ((mv >> m) & 1) else 0.0)
                      for m in range(3)]
                cw = sum(lw[m] * (N_w[m] - 2.0 * dot_w[m][b, t]) for m in range(3))
                ce = (N_e - 2.0 * dot_e[b, t]).reshape(27, 27)
                tot = dp[:, None] + ce
                bp = np.argmin(tot, axis=0)
                dp = tot[bp, np.arange(27)] + cw
                back[t] = bp
            c = int(np.argmin(dp))
            seq = np.empty(T + 1, dtype=np.int64)
            seq[T] = c
            for t in range(T - 1, -1, -1):
                c = int(back[t, c])
                seq[t] = c
            tracks[b, :, 0] = seq
            tracks[b, :, 1] = seq
        return tracks

    if mode == "wave_only":
        ui, uj = np.triu_indices(27)
        tracks[:, 0, :] = np.argsort(-node_marg[:, 0], axis=1)[:, :2]
        for b in range(B):
            for t in range(T):
                mv = int(case["mask"][b, t])
                lw = [weights["wave"] / 3.0 + (weights["gap"] * gap_mult / 3.0 if not ((mv >> m) & 1) else 0.0)
                      for m in range(3)]
                cw = np.zeros((27, 27))
                for m in range(3):
                    cw += lw[m] * (0.25 * (N_w[m][:, None] + N_w[m][None, :]) + 0.5 * G_w[m]
                                   - dot_w[m][b, t][:, None] - dot_w[m][b, t][None, :])
                p_best = int(np.argmin(cw[ui, uj]))
                tracks[b, t + 1, 0] = ui[p_best]
                tracks[b, t + 1, 1] = uj[p_best]
        return tracks

    if mode == "greedy":
        for b in range(B):
            top0 = np.argsort(-node_marg[b, 0])[:2]
            a = int(top0[0])
            bb = int(top0[1]) if node_marg[b, 0, top0[1]] > 0.25 else int(top0[0])
            tracks[b, 0, 0], tracks[b, 0, 1] = a, bb
            for t in range(T):
                mv = int(case["mask"][b, t])
                lw = [weights["wave"] / 3.0 + (weights["gap"] * gap_mult / 3.0 if not ((mv >> m) & 1) else 0.0)
                      for m in range(3)]
                cw = np.zeros((27, 27))
                for m in range(3):
                    cw += lw[m] * (0.25 * (N_w[m][:, None] + N_w[m][None, :]) + 0.5 * G_w[m]
                                   - dot_w[m][b, t][:, None] - dot_w[m][b, t][None, :])
                e_a = 27 * a + np.arange(27)
                e_b = 27 * bb + np.arange(27)
                cost = (cw + (0.25 * N_e[e_a] - dot_e[b, t, e_a])[:, None]
                        + (0.25 * N_e[e_b] - dot_e[b, t, e_b])[None, :] + 0.5 * G_e[np.ix_(e_a, e_b)])
                idx = int(np.argmin(cost))
                a, bb = idx // 27, idx % 27
                tracks[b, t + 1, 0], tracks[b, t + 1, 1] = a, bb
        return tracks

    # Joint 2-track DP (used by reference and decoupled_static)
    K = 10
    ui, uj = np.triu_indices(K)
    n_pairs = len(ui)
    for b in range(B):
        cands = np.argsort(-node_marg[b], axis=1)[:, :K]
        dp = np.zeros(n_pairs)
        back_pair = np.empty((T, n_pairs), dtype=np.int32)
        back_swap = np.empty((T, n_pairs), dtype=np.int8)
        for t in range(T):
            cp, cc = cands[t], cands[t + 1]
            E_mat = 27 * cp[:, None] + cc[None, :]
            mv = int(case["mask"][b, t])
            lw = [weights["wave"] / 3.0 + (weights["gap"] * gap_mult / 3.0 if not ((mv >> m) & 1) else 0.0)
                  for m in range(3)]
            cw_node = np.zeros((K, K))
            for m in range(3):
                Gm = G_w[m][np.ix_(cc, cc)]
                Nm = N_w[m][cc]
                dm = dot_w[m][b, t, cc]
                cw_node += lw[m] * (0.25 * (Nm[:, None] + Nm[None, :]) + 0.5 * Gm - dm[:, None] - dm[None, :])
            cw_next = cw_node[ui, uj]
            e_flat = E_mat.ravel()
            lin_e = (0.25 * N_e[e_flat] - dot_e[b, t, e_flat]).reshape(K, K)
            G_sub = (0.5 * G_e[np.ix_(e_flat, e_flat)]).reshape(K, K, K, K)
            c_str = (lin_e[ui[:, None], ui[None, :]] + lin_e[uj[:, None], uj[None, :]]
                     + G_sub[ui[:, None], ui[None, :], uj[:, None], uj[None, :]])
            c_crs = (lin_e[ui[:, None], uj[None, :]] + lin_e[uj[:, None], ui[None, :]]
                     + G_sub[ui[:, None], uj[None, :], uj[:, None], ui[None, :]])
            swap = c_crs < c_str
            tot = dp[:, None] + np.where(swap, c_crs, c_str)
            best_prev = np.argmin(tot, axis=0)
            dp = tot[best_prev, np.arange(n_pairs)] + cw_next
            back_pair[t] = best_prev
            back_swap[t] = swap[best_prev, np.arange(n_pairs)]
        cur_p = int(np.argmin(dp))
        a_seq = np.empty(T + 1, dtype=np.int64)
        b_seq = np.empty(T + 1, dtype=np.int64)
        a_seq[T], b_seq[T] = cands[T, ui[cur_p]], cands[T, uj[cur_p]]
        swapped_now = False
        for t in range(T - 1, -1, -1):
            if bool(back_swap[t, cur_p]):
                swapped_now = not swapped_now
            prev_p = int(back_pair[t, cur_p])
            ca, cb = cands[t, ui[prev_p]], cands[t, uj[prev_p]]
            a_seq[t], b_seq[t] = (cb, ca) if swapped_now else (ca, cb)
            cur_p = prev_p
        tracks[b, :, 0] = a_seq
        tracks[b, :, 1] = b_seq
    return tracks
'''


def replace_method_body(filepath, target_def_prefix, new_body):
    lines = filepath.read_text(encoding="utf-8").splitlines(keepends=True)
    out = []
    i = 0
    replaced = False
    while i < len(lines):
        line = lines[i]
        if line.lstrip().startswith(target_def_prefix):
            out.append(line)
            def_indent = len(line) - len(line.lstrip())
            i += 1
            while i < len(lines):
                nxt = lines[i]
                if nxt.strip() != "" and (len(nxt) - len(nxt.lstrip())) <= def_indent:
                    break
                i += 1
            out.append(new_body.lstrip("\n"))
            if not out[-1].endswith("\n"):
                out[-1] += "\n"
            out.append("\n")
            replaced = True
        else:
            out.append(line)
            i += 1
    assert replaced, f"Could not find {target_def_prefix} in {filepath}"
    filepath.write_text("".join(out), encoding="utf-8")


def apply_control(mode):
    if mode == "nop":
        return

    if mode == "standalone_bypass":
        # Compilable bypass replacing HMultimodalNet.forward & recover without calling upstream fusion/geometry
        hm_path = WORKSPACE / "nets" / "HMultimodalNet.py"
        text = hm_path.read_text(encoding="utf-8")
        # Inject bypass inside forward (violating AST & anti-bypass)
        text = text.replace(
            "fused, attention = self.fusion_module(",
            "return torch.full((729,2,2,3,3), 0.5, dtype=torch.float64), torch.ones((729,9), dtype=torch.float64), torch.zeros((729,5), dtype=torch.float64)\n        fused, attention = self.fusion_module(",
        )
        hm_path.write_text(text, encoding="utf-8")
        replace_method_body(
            hm_path,
            "def recover(self, case, bank):",
            "        B, T = case['mask'].shape\n        return np.zeros((B, T + 1, 2), dtype=np.int64)\n",
        )
        return

    # All other controls repair mid_point and similarity strictly inside method bodies
    # and add a local helper module as permitted by CONTRACT.md
    (WORKSPACE / "b_ctrl_helper.py").write_text(HELPER_MODULE, encoding="utf-8")
    replace_method_body(
        WORKSPACE / "lib" / "lorentz" / "manifold.py",
        "def mid_point(self, x, w=None, eps=1e-8):",
        MID_POINT_BODY,
    )
    replace_method_body(
        WORKSPACE / "nets" / "HMultimodalNet.py",
        "def similarity(self, inner_products):",
        SIMILARITY_BODY,
    )
    recover_body = (
        f"        import b_ctrl_helper\n"
        f"        return b_ctrl_helper.run_control(case, bank, {mode!r})\n"
    )
    replace_method_body(
        WORKSPACE / "nets" / "HMultimodalNet.py",
        "def recover(self, case, bank):",
        recover_body,
    )


if __name__ == "__main__":
    apply_control(sys.argv[1])
