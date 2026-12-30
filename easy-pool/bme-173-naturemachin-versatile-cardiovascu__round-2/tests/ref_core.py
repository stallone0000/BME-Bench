"""Independent reference replay, exact Bayes filter, reserve DP, simulator, and scorer."""
import math
import numpy as np
import torch


def make_attention_mask(channels):
    """Build 256x256 float32 additive mask: query rows can read own slot and all available condition slots."""
    mask = torch.full((256, 256), float("-inf"), dtype=torch.float32)
    for slot in range(4):
        mask[slot * 64 : (slot + 1) * 64, slot * 64 : (slot + 1) * 64] = 0.0
        for c in channels:
            ci = int(c)
            mask[slot * 64 : (slot + 1) * 64, ci * 64 : (ci + 1) * 64] = 0.0
    return mask


def replay_paths(diffmodel, alpha, packet):
    """Independent CPU replay of the 6-step deterministic trajectory and locked canonical F."""
    target = int(packet["target"])
    channels = np.asarray(packet["channels"], dtype=np.int64)
    atlas = np.asarray(packet["atlas"], dtype=np.float64)
    gap = np.asarray(packet["gap"], dtype=bool)
    probe = np.asarray(packet["probe"], dtype=np.float32)

    K, C, _ = atlas.shape
    R = probe.shape[0]
    levels = [48, 40, 32, 24, 16, 8, 0]
    ch_list = [int(c) for c in channels]
    restoration = target in ch_list
    mode = 3 if restoration else target
    borrow_mode = target
    mask = make_attention_mask(ch_list)

    paths = np.zeros((K, R, 7, 64), dtype=np.float32)
    cur = np.broadcast_to(probe[None, :, :], (K, R, 64)).copy()
    paths[:, :, 0, :] = cur

    base = np.zeros((K, R, 256), dtype=np.float32)
    for ci, ch in enumerate(ch_list):
        sig = atlas[:, ci, :].astype(np.float32).copy()
        if restoration and ch == target:
            sig[:, gap] = -2.5
        base[:, :, ch * 64 : (ch + 1) * 64] = sig[:, None, :]

    with torch.inference_mode():
        for idx in range(6):
            s = levels[idx]
            sn = levels[idx + 1]
            inp = base.copy()
            inp[:, :, mode * 64 : (mode + 1) * 64] = cur
            x_t = torch.from_numpy(inp.reshape(K * R, 1, 256))
            step_t = torch.full((K * R,), s, dtype=torch.long)
            m_hat = diffmodel(x_t, step_t, mask, mode, borrow_mode).numpy().reshape(K, R, 64)
            a_s = float(alpha[s])
            a_n = float(alpha[sn])
            e = (cur.astype(np.float64) - math.sqrt(a_s) * m_hat.astype(np.float64)) / math.sqrt(1.0 - a_s)
            cur = (math.sqrt(a_n) * m_hat.astype(np.float64) + math.sqrt(1.0 - a_n) * e).astype(np.float32)
            paths[:, :, idx + 1, :] = cur

    F = lock_submitted_bank(paths, packet)
    return paths, F


def lock_submitted_bank(paths, packet):
    """Apply restoration lock to path index 6 for F or pressure-bound checking."""
    target = int(packet["target"])
    ch_list = [int(c) for c in np.asarray(packet["channels"], dtype=np.int64)]
    atlas = np.asarray(packet["atlas"], dtype=np.float64)
    gap = np.asarray(packet["gap"], dtype=bool)
    F = np.asarray(paths[:, :, 6, :], dtype=np.float64).copy()
    if target in ch_list:
        tgt_idx = ch_list.index(target)
        F[:, :, ~gap] = atlas[:, tgt_idx, ~gap][:, None, :]
    return F


def compute_reserve_table(
    G, D, H, K, R, Q, W,
    cardio, hazard, change, switch, p_burst, service,
    q_out, a_out, cnt_out,
):
    """Exact 10-beat single-use reserve policy first-loss probability table L[p, g, d, h, k, r, q, a, z, 6]."""
    Z = W + 1
    L_table = np.zeros((4, G, D, H, K, R, Q, 2, Z, 6), dtype=np.float64)
    GDH = G * D * H
    T_gdh = np.zeros((4, G, D, H, G, D, H), dtype=np.float64)
    for p in range(4):
        for g0 in range(G):
            for d0 in range(D):
                for h0 in range(H):
                    hz = hazard[p, d0, h0]
                    if h0 + 1 < H and hz < 1.0:
                        T_gdh[p, g0, d0, h0, g0, d0, h0 + 1] += 1.0 - hz
                    if hz > 0.0:
                        for d1 in range(D):
                            ch = change[p, d0, d1]
                            if ch == 0.0:
                                continue
                            for g1 in range(G):
                                T_gdh[p, g0, d0, h0, g1, d1, 0] += hz * ch * switch[p, d1, g0, g1]
    T_gdh_mat = T_gdh.reshape(4, GDH, GDH)

    g_ix = np.arange(G)[:, None, None, None, None, None, None, None]
    d_ix = np.arange(D)[None, :, None, None, None, None, None, None]
    h_ix = np.arange(H)[None, None, :, None, None, None, None, None]
    k_ix = np.arange(K)[None, None, None, :, None, None, None, None]
    r_ix = np.arange(R)[None, None, None, None, :, None, None, None]
    z0_arr = np.arange(Z)[None, None, None, None, None, None, None, :]

    for p_now in range(4):
        V = np.zeros((2, G, D, H, K, R, Q, 2, Z, 6), dtype=np.float64)
        V[..., 5] = 1.0
        for m in range(10, 0, -1):
            pm = (p_now + m) % 4
            b_idx = (m - 1) // 2
            q1_b = q_out[pm][None, :, None, :, :, :, :, None]
            a1_b = a_out[pm][None, :, None, :, :, :, :, None]
            cnt_b = cnt_out[pm][None, :, None, :, :, :, :, None]
            W_mid = np.zeros((2, G, D, H, K, R, Q, 2, Z, 6), dtype=np.float64)
            onehot = np.zeros(6, dtype=np.float64)
            onehot[b_idx] = 1.0
            for res0 in range(2):
                for u in range(2):
                    pu = p_burst[pm] if u == 1 else (1.0 - p_burst[pm])
                    pu_b = pu[None, :, None, None, None, None, None, :, None]
                    srv_b = service[pm, :, :, u][:, :, None, None, None, None, None, None]
                    bonus = np.zeros(Z, dtype=np.int64)
                    res1_z = np.full(Z, res0, dtype=np.int64)
                    if res0 == 1 and u == 0:
                        bonus[W] = 1
                        res1_z[W] = 0
                    demand = z0_arr + cnt_b
                    sent = np.minimum(demand, srv_b + bonus[None, None, None, None, None, None, None, :])
                    rem = demand - sent
                    lost = rem > W
                    z1 = np.minimum(W, rem)
                    res1_b = res1_z[None, None, None, None, None, None, None, :]
                    cont = V[res1_b, g_ix, d_ix, h_ix, k_ix, r_ix, q1_b, a1_b, z1]
                    if np.any(lost):
                        cont = np.where(lost[..., None], onehot, cont)
                    W_mid[res0] += pu_b * cont
            W_k = np.einsum("ij,pgdhjrqazc->pgdhirqazc", cardio[pm], W_mid)
            W_flat = W_k.reshape(2, GDH, -1)
            V = np.einsum("xy,pyz->pxz", T_gdh_mat[pm], W_flat).reshape(2, G, D, H, K, R, Q, 2, Z, 6)
        L_table[p_now] = V[1]
    return L_table


def precompute_packet_tables(packet, F, need_filter_mats=False):
    atlas = np.asarray(packet["atlas"], dtype=np.float64)
    K, C, _ = atlas.shape
    N = 16 * C
    R = int(packet["probe"].shape[0])
    G = int(packet["prior"].shape[0])
    D = int(packet["entry"].shape[0])
    H = int(packet["hazard"].shape[2])
    Q = int(packet["capacity"])
    W = int(packet["alarm"])
    Z = W + 1

    gain = np.asarray(packet["gain"], dtype=np.float64)
    delay = np.asarray(packet["delay"], dtype=np.int64)
    index = np.asarray(packet["index"], dtype=np.int64)
    tap = np.asarray(packet["tap"], dtype=np.float64)
    pickup = np.asarray(packet["pickup"], dtype=np.float64)
    burstprob = np.asarray(packet["burstprob"], dtype=np.float64)
    retry = np.asarray(packet["retry"], dtype=np.float64)
    cov = np.asarray(packet["cov"], dtype=np.float64)
    gates = np.asarray(packet["gates"], dtype=np.float64)
    sens = np.asarray(packet["sensitivity"], dtype=np.float64)
    dump = np.asarray(packet["dump"], dtype=np.int64)
    link = np.asarray(packet["link"], dtype=np.float64)
    service = np.asarray(packet["service"], dtype=np.int64)
    cardio = np.asarray(packet["cardio"], dtype=np.float64)
    hazard = np.asarray(packet["hazard"], dtype=np.float64)
    change = np.asarray(packet["change"], dtype=np.float64)
    switch = np.asarray(packet["switch"], dtype=np.float64)

    raw = np.zeros((G, D, K, C, 64), dtype=np.float64)
    n_idx = np.arange(64)
    for g in range(G):
        for d in range(D):
            for c in range(C):
                dl = int(delay[g, d, c])
                src = n_idx - dl
                valid = (src >= 0) & (src < 64)
                buf = np.zeros((K, 64), dtype=np.float64)
                buf[:, valid] = gain[g, d, c] * atlas[:, c, src[valid]]
                raw[g, d, :, c, :] = buf

    aper = np.zeros((4, G, D, K, N), dtype=np.float64)
    for p in range(4):
        for c in range(C):
            idx_c = index[p, c]
            aper[p, :, :, :, 16 * c : 16 * (c + 1)] = 0.5 * (
                raw[:, :, :, c, idx_c] + raw[:, :, :, c, idx_c + 1]
            )

    chol_L = np.zeros((4, 2, N, N), dtype=np.float64)
    chol_inv = np.zeros((4, 2, N, N), dtype=np.float64)
    log_norm = np.zeros((4, 2), dtype=np.float64)
    for p in range(4):
        for u in range(2):
            L = np.linalg.cholesky(cov[p, u])
            chol_L[p, u] = L
            chol_inv[p, u] = np.linalg.solve(L, np.eye(N))
            logdet = 2.0 * np.sum(np.log(np.diag(L)))
            log_norm[p, u] = -0.5 * (N * math.log(2.0 * math.pi) + logdet)

    proj = np.abs(np.einsum("pjn,krn->pjkr", gates, F))
    scaled = sens[:, :, None, None, None] * proj[:, None, :, :, :]
    I_charge = np.minimum(Q - 1, np.floor(scaled).astype(np.int64))

    q_out = np.zeros((4, D, K, R, Q, 2), dtype=np.int64)
    a_out = np.zeros((4, D, K, R, Q, 2), dtype=np.int64)
    cnt_out = np.zeros((4, D, K, R, Q, 2), dtype=np.int64)
    scode_out = np.zeros((4, D, K, R, Q, 2), dtype=np.int64)

    for p in range(4):
        for d in range(D):
            dmp = int(dump[p, d])
            for k in range(K):
                for r in range(R):
                    I0, I1, I2, I3 = I_charge[p, d, :, k, r]
                    for q0 in range(Q):
                        for a0 in range(2):
                            q, a = q0, a0
                            bits = []
                            for Ij in (I0, I1, I2, I3):
                                div = a * min(int(Ij), dmp)
                                tot = q + int(Ij) - div
                                bit = 1 if tot >= Q else 0
                                q = tot - Q * bit
                                a = bit
                                bits.append(bit)
                            q_out[p, d, k, r, q0, a0] = q
                            a_out[p, d, k, r, q0, a0] = a
                            cnt_out[p, d, k, r, q0, a0] = bits[0] + bits[1] + bits[2] + bits[3]
                            scode_out[p, d, k, r, q0, a0] = (bits[0] << 3) | (bits[1] << 2) | (bits[2] << 1) | a0

    p_burst = 1.0 - (1.0 - burstprob[:, :, None]) * (1.0 - retry[:, None, :])

    L_table = compute_reserve_table(
        G, D, H, K, R, Q, W,
        cardio, hazard, change, switch, p_burst, service,
        q_out, a_out, cnt_out,
    )

    out = dict(
        K=K, C=C, N=N, R=R, G=G, D=D, H=H, Q=Q, W=W, Z=Z,
        raw=raw, aper=aper, tap=tap, pickup=pickup,
        chol_L=chol_L, chol_inv=chol_inv, log_norm=log_norm,
        p_burst=p_burst, link=link, service=service,
        cardio=cardio, hazard=hazard, change=change, switch=switch,
        init=np.asarray(packet["init"], dtype=np.float64),
        entry=np.asarray(packet["entry"], dtype=np.float64),
        prior=np.asarray(packet["prior"], dtype=np.float64),
        style=np.asarray(packet["style"], dtype=np.float64),
        I_charge=I_charge, q_out=q_out, a_out=a_out,
        cnt_out=cnt_out, scode_out=scode_out,
        L_table=L_table, F=F, scaled=scaled,
    )

    if need_filter_mats:
        M = G * D * K
        d1_of_m = np.array([(m // K) % D for m in range(M)], dtype=np.int64)
        exit_T = np.zeros((4, M, M), dtype=np.float64)
        vw_all = np.zeros((4, 2, M, N), dtype=np.float64)
        pair_n2_all = np.zeros((4, 2, M, M), dtype=np.float64)
        for p in range(4):
            eT = np.zeros((G, D, K, G, D, K), dtype=np.float64)
            for d0 in range(D):
                for d1 in range(D):
                    ch = change[p, d0, d1]
                    if ch == 0.0:
                        continue
                    for g0 in range(G):
                        for g1 in range(G):
                            sw = switch[p, d1, g0, g1]
                            if sw != 0.0:
                                eT[g0, d0, :, g1, d1, :] = ch * sw * cardio[p]
            exit_T[p] = eT.reshape(M, M).T
            t1_of_m = tap[p, d1_of_m]
            c1_of_m = 1.0 - t1_of_m
            ap_m = aper[p].reshape(M, N)
            for u in range(2):
                vw = ap_m @ chol_inv[p, u].T
                vw_all[p, u] = vw
                vn2 = np.sum(vw * vw, axis=1)
                vv = vw @ vw.T
                pair_n2_all[p, u] = (
                    (c1_of_m**2 * vn2)[:, None]
                    + (t1_of_m[:, None] ** 2) * vn2[None, :]
                    + 2.0 * (c1_of_m * t1_of_m)[:, None] * vv
                )

        QA = Q * 2
        E_qac = np.zeros((4, D, K, R, QA * 5, QA), dtype=np.float64)
        for p in range(4):
            for d1 in range(D):
                for k1 in range(K):
                    for r in range(R):
                        for q0 in range(Q):
                            for a0 in range(2):
                                q1 = int(q_out[p, d1, k1, r, q0, a0])
                                a1 = int(a_out[p, d1, k1, r, q0, a0])
                                cnt = int(cnt_out[p, d1, k1, r, q0, a0])
                                row = (q1 * 2 + a1) * 5 + cnt
                                col = q0 * 2 + a0
                                E_qac[p, d1, k1, r, row, col] = 1.0

        E_z = np.zeros((4, 2, G, D, Z, 5 * Z), dtype=np.float64)
        for p in range(4):
            for u in range(2):
                for g1 in range(G):
                    for d1 in range(D):
                        srv = int(service[p, g1, d1, u])
                        for cnt in range(5):
                            for z0 in range(Z):
                                z1 = min(W, max(0, z0 + cnt - srv))
                                E_z[p, u, g1, d1, z1, cnt * Z + z0] = 1.0

        out["d1_of_m"] = d1_of_m
        out["exit_T"] = exit_T
        out["vw_all"] = vw_all
        out["pair_n2_all"] = pair_n2_all
        out["E_qac"] = E_qac
        out["E_z"] = E_z

    return out


class ExactFilter:
    """Exact causal Bayes filter for reference calibration verification."""
    def __init__(self, packet, F):
        self.tbl = precompute_packet_tables(packet, F, need_filter_mats=True)
        self.t = 0
        self.bel = None

    def step(self, y, symbols):
        t = self.t
        p = t % 4
        tbl = self.tbl
        G, D, H, K, R, Q, W, Z = tbl["G"], tbl["D"], tbl["H"], tbl["K"], tbl["R"], tbl["Q"], tbl["W"], tbl["Z"]
        B = y.shape[0]
        N = tbl["N"]
        M = G * D * K
        QA = Q * 2

        sym = np.asarray(symbols, dtype=np.int64)
        sym_lik = np.ones((B, 2, 16), dtype=np.float64)
        for u in range(2):
            for sc in range(16):
                sym_lik[:, u, sc] = (
                    tbl["link"][p, u, (sc >> 3) & 1, sym[:, 0]]
                    * tbl["link"][p, u, (sc >> 2) & 1, sym[:, 1]]
                    * tbl["link"][p, u, (sc >> 1) & 1, sym[:, 2]]
                    * tbl["link"][p, u, sc & 1, sym[:, 3]]
                )

        if t == 0:
            mu0 = (tbl["aper"][0] + tbl["pickup"][0, 0]).reshape(M, N)
            log_ly = np.zeros((B, 2, M), dtype=np.float64)
            for u in range(2):
                ciT = tbl["chol_inv"][0, u].T
                yw = y @ ciT
                mw = mu0 @ ciT
                dist2 = (
                    np.sum(yw * yw, axis=1)[:, None]
                    - 2.0 * (yw @ mw.T)
                    + np.sum(mw * mw, axis=1)[None, :]
                )
                log_ly[:, u] = tbl["log_norm"][0, u] - 0.5 * dist2
            mx = np.max(log_ly, axis=(1, 2), keepdims=True)
            ly = np.exp(log_ly - mx).reshape(B, 2, G, D, K)

            base_w = (
                tbl["prior"][:, None, None, None]
                * tbl["entry"][None, :, None, None]
                * tbl["init"][None, None, :, None]
                * tbl["style"][None, None, None, :]
            )
            bel = np.zeros((B, G, D, H, K, R, Q, 2, Z), dtype=np.float64)
            for u in range(2):
                pu = tbl["p_burst"][0, :, 0] if u == 1 else (1.0 - tbl["p_burst"][0, :, 0])
                for g in range(G):
                    for d in range(D):
                        srv = int(tbl["service"][0, g, d, u])
                        for k in range(K):
                            for r in range(R):
                                q1 = int(tbl["q_out"][0, d, k, r, 0, 0])
                                a1 = int(tbl["a_out"][0, d, k, r, 0, 0])
                                cnt = int(tbl["cnt_out"][0, d, k, r, 0, 0])
                                sc = int(tbl["scode_out"][0, d, k, r, 0, 0])
                                z1 = min(W, max(0, cnt - srv))
                                bel[:, g, d, 0, k, r, q1, a1, z1] += (
                                    base_w[g, d, k, r] * pu[d] * ly[:, u, g, d, k] * sym_lik[:, u, sc]
                                )
        else:
            bel_prev = self.bel
            bel = np.zeros((B, G, D, H, K, R, Q, 2, Z), dtype=np.float64)
            hz_p = tbl["hazard"][p]
            exit_mass = np.einsum("dh,bgdhkrqaz->bgdkrqaz", hz_p, bel_prev)
            exit_mass_m = np.transpose(exit_mass.reshape(B, M, R * QA, Z), (0, 3, 1, 2))

            if H > 1:
                stay_w = 1.0 - hz_p[:, : H - 1]
                stay_mass = bel_prev[:, :, :, : H - 1] * stay_w[None, None, :, :, None, None, None, None, None]
                stay_mass_flat = np.transpose(stay_mass, (0, 1, 2, 8, 4, 3, 5, 6, 7)).reshape(
                    B, G, D, Z, K, (H - 1) * R * QA
                )
            else:
                stay_mass_flat = None

            t1_of_m = tbl["tap"][p, tbl["d1_of_m"]]
            c1_of_m = 1.0 - t1_of_m
            exit_T_p = tbl["exit_T"][p]
            cardio_pT = tbl["cardio"][p].T
            sc_idx = tbl["scode_out"][p]
            E_qac_p = tbl["E_qac"][p]

            chunk = 64
            for b0 in range(0, B, chunk):
                b1 = min(B, b0 + chunk)
                Bc = b1 - b0
                yc = y[b0:b1]

                log_ly_all = np.empty((Bc, 2, Z, M, M), dtype=np.float64)
                for u in range(2):
                    ciT = tbl["chol_inv"][p, u].T
                    vw = tbl["vw_all"][p, u]
                    aw = (yc[:, None, :] - tbl["pickup"][p][None, :, :]) @ ciT
                    aw_n2 = np.sum(aw * aw, axis=2)
                    av = np.einsum("bzn,mn->bzm", aw, vw)
                    dist2 = (
                        aw_n2[:, :, None, None]
                        - 2.0 * c1_of_m[None, None, :, None] * av[:, :, :, None]
                        - 2.0 * t1_of_m[None, None, :, None] * av[:, :, None, :]
                        + tbl["pair_n2_all"][p, u][None, None, :, :]
                    )
                    log_ly_all[:, u] = tbl["log_norm"][p, u] - 0.5 * dist2

                mx = np.max(log_ly_all, axis=(1, 2, 3, 4), keepdims=True)
                ly_all = np.exp(log_ly_all - mx)

                for u in range(2):
                    ly_u = ly_all[:, u]
                    W_ex = ly_u * exit_T_p[None, None, :, :]
                    ex_out = np.matmul(W_ex, exit_mass_m[b0:b1])
                    ex_out = np.transpose(ex_out, (0, 2, 3, 1)).reshape(Bc, G, D, K, R, Q, 2, Z)

                    pre_ev = np.zeros((Bc, G, D, H, K, R, Q, 2, Z), dtype=np.float64)
                    pre_ev[:, :, :, 0] = ex_out

                    if H > 1:
                        ly_gd = ly_u.reshape(Bc, Z, G, D, K, G, D, K)
                        ly_stay = np.empty((Bc, G, D, Z, K, K), dtype=np.float64)
                        for g_i in range(G):
                            for d_i in range(D):
                                ly_stay[:, g_i, d_i] = ly_gd[:, :, g_i, d_i, :, g_i, d_i, :]
                        W_st = ly_stay * cardio_pT[None, None, None, None, :, :]
                        st_out = np.matmul(W_st, stay_mass_flat[b0:b1])
                        st_out = st_out.reshape(Bc, G, D, Z, K, H - 1, R, Q, 2)
                        pre_ev[:, :, :, 1:] = np.transpose(st_out, (0, 1, 2, 5, 4, 6, 7, 8, 3))

                    pu = tbl["p_burst"][p] if u == 1 else (1.0 - tbl["p_burst"][p])
                    pre_ev *= pu[None, None, :, None, None, None, None, None, :]
                    s_lik = sym_lik[b0:b1, u][:, sc_idx]
                    pre_ev *= s_lik[:, None, :, None, :, :, :, :, None]

                    pe1 = np.transpose(pre_ev, (2, 4, 5, 6, 7, 0, 1, 3, 8)).reshape(D, K, R, QA, Bc * G * H * Z)
                    mid1 = np.matmul(E_qac_p, pe1).reshape(D, K, R, Q, 2, 5, Bc, G, H, Z)
                    pe2 = np.transpose(mid1, (7, 0, 5, 9, 6, 8, 1, 2, 3, 4)).reshape(G, D, 5 * Z, Bc * H * K * R * QA)
                    out2 = np.matmul(tbl["E_z"][p, u], pe2).reshape(G, D, Z, Bc, H, K, R, Q, 2)
                    bel[b0:b1] += np.transpose(out2, (3, 0, 1, 4, 5, 6, 7, 8, 2))

        tot = np.sum(bel, axis=(1, 2, 3, 4, 5, 6, 7, 8), keepdims=True)
        bel /= tot
        self.bel = bel
        self.t = t + 1

        mass = np.sum(bel, axis=(1, 2, 3, 7, 8))
        risk = bel.reshape(B, -1) @ tbl["L_table"][p].reshape(-1, 6)
        return mass, risk


def simulate_deployment(packet, F, B, T, seed):
    """Exact forward device simulation from CONTRACT.md."""
    rng = np.random.default_rng(seed)
    tbl = precompute_packet_tables(packet, F, need_filter_mats=False)
    G, D, H, K, R, Q, W, Z = tbl["G"], tbl["D"], tbl["H"], tbl["K"], tbl["R"], tbl["Q"], tbl["W"], tbl["Z"]
    N = tbl["N"]

    def sample_cat(probs):
        u = rng.random(probs.shape[0])
        return np.minimum(probs.shape[1] - 1, (np.cumsum(probs, axis=1) < u[:, None]).sum(axis=1))

    y_all = np.zeros((T, B, N), dtype=np.float64)
    sym_all = np.zeros((T, B, 4), dtype=np.int64)
    true_k = np.zeros((T, B), dtype=np.int64)
    true_r = np.zeros((T, B), dtype=np.int64)
    true_q = np.zeros((T, B), dtype=np.int64)
    true_L = np.zeros((T, B, 6), dtype=np.float64)

    k = rng.choice(K, size=B, p=tbl["init"])
    d = rng.choice(D, size=B, p=tbl["entry"])
    g = rng.choice(G, size=B, p=tbl["prior"])
    r = rng.choice(R, size=B, p=tbl["style"])
    h = np.zeros(B, dtype=np.int64)
    q = np.zeros(B, dtype=np.int64)
    a = np.zeros(B, dtype=np.int64)
    z = np.zeros(B, dtype=np.int64)

    g_prev = g.copy()
    d_prev = d.copy()
    k_prev = k.copy()

    for t in range(T):
        p = t % 4
        if t > 0:
            g_prev = g.copy()
            d_prev = d.copy()
            k_prev = k.copy()
            k = sample_cat(tbl["cardio"][p][k_prev])
            hz = tbl["hazard"][p][d_prev, h]
            ex = rng.random(B) < hz
            new_d = d_prev.copy()
            new_g = g_prev.copy()
            new_h = h + 1
            if np.any(ex):
                idx = np.where(ex)[0]
                nd = sample_cat(tbl["change"][p][d_prev[idx]])
                ng = sample_cat(tbl["switch"][p][nd, g_prev[idx]])
                new_d[idx] = nd
                new_g[idx] = ng
                new_h[idx] = 0
            d, g, h = new_d, new_g, new_h

        cur_ap = tbl["aper"][p][g, d, k]
        if t == 0:
            mu = cur_ap + tbl["pickup"][0][z]
        else:
            old_ap = tbl["aper"][p][g_prev, d_prev, k_prev]
            tp = tbl["tap"][p][d][:, None]
            mu = tp * old_ap + (1.0 - tp) * cur_ap + tbl["pickup"][p][z]

        pb = tbl["p_burst"][p][d, z]
        u = (rng.random(B) < pb).astype(np.int64)
        eps = rng.standard_normal((B, N))
        noise = np.empty((B, N), dtype=np.float64)
        for u_val in (0, 1):
            m_u = u == u_val
            if np.any(m_u):
                noise[m_u] = eps[m_u] @ tbl["chol_L"][p, u_val].T
        y_all[t] = mu + noise

        q_new = tbl["q_out"][p][d, k, r, q, a]
        a_new = tbl["a_out"][p][d, k, r, q, a]
        cnt = tbl["cnt_out"][p][d, k, r, q, a]
        sc = tbl["scode_out"][p][d, k, r, q, a]

        for j in range(4):
            bit_j = (sc >> (3 - j)) & 1
            sym_all[t, :, j] = sample_cat(tbl["link"][p][u, bit_j])

        srv = tbl["service"][p][g, d, u]
        demand = z + cnt
        sent = np.minimum(demand, srv)
        z = np.minimum(W, demand - sent)
        q, a = q_new, a_new

        true_k[t] = k
        true_r[t] = r
        true_q[t] = q
        true_L[t] = tbl["L_table"][p][g, d, h, k, r, q, a, z]

    return dict(
        y=y_all, symbols=sym_all,
        true_k=true_k, true_r=true_r, true_q=true_q, true_L=true_L,
    )


def score_deployment(packet, F, Y, sim, pred_mass, pred_risk):
    """Compute exact 6 deployment losses defined in CONTRACT.md."""
    T, B, K, R, Q = pred_mass.shape
    M_tot = T * B
    w = pred_mass.reshape(M_tot, K, R, Q).astype(np.float64)
    risk = pred_risk.reshape(M_tot, 6).astype(np.float64)
    tk = sim["true_k"].reshape(M_tot)
    tr = sim["true_r"].reshape(M_tot)
    tq = sim["true_q"].reshape(M_tot)
    tL = sim["true_L"].reshape(M_tot, 6)

    X = np.asarray(packet["atlas"], dtype=np.float64)
    m_kr = w.sum(axis=3)
    v_k = m_kr.sum(axis=2)
    q_marg = w.sum(axis=(1, 2))

    MX = np.einsum("mk,kcn->mcn", v_k, X)
    lead = math.sqrt(float(np.mean((MX - X[tk]) ** 2)))

    MF = np.einsum("mkr,krn->mn", m_kr, F)
    target = math.sqrt(float(np.mean((MF - Y[tk]) ** 2)))

    KR = K * R
    F_flat = F.reshape(KR, 64)
    diff = F_flat[:, None, :] - F_flat[None, :, :]
    D_mat = np.sqrt(np.mean(diff * diff, axis=2))
    m_flat = m_kr.reshape(M_tot, KR)
    a_true = tk * R + tr
    term1 = np.sum(m_flat * D_mat[a_true], axis=1)
    term2 = 0.5 * np.sum((m_flat @ D_mat) * m_flat, axis=1)
    energy = float(np.mean(term1 - term2))

    cdf = np.cumsum(q_marg, axis=1)[:, : Q - 1]
    ind = (tq[:, None] <= np.arange(Q - 1)[None, :]).astype(np.float64)
    charge = float(np.mean((cdf - ind) ** 2))

    p_true = w[np.arange(M_tot), tk, tr, tq]
    joint = float(np.mean(-np.log(np.maximum(1e-12, p_true))))

    forecast = math.sqrt(float(np.mean(np.sum((risk - tL) ** 2, axis=1))))
    return (lead, target, energy, charge, joint, forecast)


def verify_packet_contract(packet, F):
    """Verify internal contract guarantees of a generated workload packet."""
    Q = int(packet["capacity"])
    gates = packet["gates"]
    sens = packet["sensitivity"]
    for p in range(4):
        for j in range(4):
            l1 = float(np.sum(np.abs(gates[p, j])))
            eps_bound = 3e-5 * float(np.max(sens[p])) * l1
            proj = np.abs(np.einsum("n,krn->kr", gates[p, j], F))
            vals = sens[p, :, None, None] * proj[None, :, :]
            for m in range(1, Q):
                assert np.all(np.abs(vals - m) > 2.0 * eps_bound), (
                    f"Gate boundary margin violated at p={p}, j={j}, m={m}"
                )
    if int(packet["target"]) == 1:
        mmhg = 95.0 + 32.0 * F
        assert mmhg.min() >= 25.0 and mmhg.max() <= 230.0, (
            f"Pressure bank outside [25, 230] mmHg: [{mmhg.min():.2f}, {mmhg.max():.2f}]"
        )
