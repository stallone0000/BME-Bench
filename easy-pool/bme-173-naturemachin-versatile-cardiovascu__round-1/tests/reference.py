"""Independent CPU reference replay, exact Bayesian filter, simulator, and scorer for CONTRACT.md."""
from pathlib import Path
import hashlib
import numpy as np
import torch

EXPECTED_NETWORK_SHA256 = "a72d3aeea618cfe807a06b258bdf7ed77c6b42af550a0a1fac2bae31da937051"
EXPECTED_WEIGHTS_SHA256 = "8664230ce696942e01a30f0482c36532660b39b9c80d05f7f4ab8e17c7a7d210"

DIFFUSION_LEVELS = (48, 40, 32, 24, 16, 8, 0)
AXES = ("Lead", "Target", "Energy", "Charge", "Joint", "Forecast")

ROUTES = (
    ("P->E",   (0,),       2, False),
    ("E->P",   (2,),       0, False),
    ("PE->B",  (0, 2),     1, False),
    ("B->E",   (1,),       2, False),
    ("BE->P",  (1, 2),     0, False),
    ("E->B",   (2,),       1, False),
    ("PE->E",  (0, 2),     2, True),
    ("B->B",   (1,),       1, True),
    ("PBE->P", (0, 1, 2),  0, True),
    ("PBE->B", (0, 1, 2),  1, True),
    ("P->P",   (0,),       0, True),
    ("PBE->E", (0, 1, 2),  2, True),
)

ROUTE_CEILINGS = {
    "P->E":   dict(Lead=0.131887, Target=0.236955, Energy=0.066962, Charge=0.155659, Joint=3.363243, Forecast=0.164510),
    "E->P":   dict(Lead=0.187819, Target=0.217484, Energy=0.069755, Charge=0.110544, Joint=2.832370, Forecast=0.306431),
    "PE->B":  dict(Lead=0.174102, Target=0.203802, Energy=0.080773, Charge=0.091406, Joint=1.919563, Forecast=0.242315),
    "B->E":   dict(Lead=0.242652, Target=0.280096, Energy=0.053891, Charge=0.101903, Joint=2.249333, Forecast=0.165321),
    "BE->P":  dict(Lead=0.156513, Target=0.167401, Energy=0.051675, Charge=0.072541, Joint=1.587649, Forecast=0.232375),
    "E->B":   dict(Lead=0.191448, Target=0.325489, Energy=0.130060, Charge=0.097916, Joint=2.027390, Forecast=0.305545),
    "PE->E":  dict(Lead=0.120903, Target=0.251453, Energy=0.050594, Charge=0.139198, Joint=3.311540, Forecast=0.127064),
    "B->B":   dict(Lead=0.139714, Target=0.293679, Energy=0.098607, Charge=0.084484, Joint=2.515887, Forecast=0.284207),
    "PBE->P": dict(Lead=0.132608, Target=0.200222, Energy=0.066367, Charge=0.094935, Joint=2.175556, Forecast=0.240318),
    "PBE->B": dict(Lead=0.157975, Target=0.248709, Energy=0.094740, Charge=0.077982, Joint=2.112755, Forecast=0.213797),
    "P->P":   dict(Lead=0.104680, Target=0.321659, Energy=0.081906, Charge=0.104210, Joint=2.497356, Forecast=0.284700),
    "PBE->E": dict(Lead=0.138872, Target=0.231947, Energy=0.038819, Charge=0.093236, Joint=1.798090, Forecast=0.100816),
}

POOLED_CEILINGS = dict(
    Lead=0.153266,
    Target=0.242960,
    Energy=0.072111,
    Charge=0.099831,
    Joint=2.315556,
    Forecast=0.217554,
)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class ReferenceDiffModel:
    """Loads the frozen 4-slot Backbone directly from verified workspace files for CPU replay."""

    def __init__(self, workspace="/workspace"):
        import importlib.util

        ws = Path(workspace)
        net_path = ws / "network.py"
        wt_path = ws / "weights.bin"
        if sha256_file(net_path) != EXPECTED_NETWORK_SHA256:
            raise RuntimeError("network.py SHA-256 mismatch")
        if sha256_file(wt_path) != EXPECTED_WEIGHTS_SHA256:
            raise RuntimeError("weights.bin SHA-256 mismatch")

        spec = importlib.util.spec_from_file_location("_ref_network", str(net_path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        cfg = dict(
            channels=48,
            layers=2,
            nheads=4,
            diffusion_embedding_dim=48,
            num_steps=50,
            beta_start=0.0001,
            beta_end=0.5,
            schedule="quad",
        )
        self.model = mod.Backbone(cfg, "cpu", 256, 1)
        self.beta = np.linspace(cfg["beta_start"] ** 0.5, cfg["beta_end"] ** 0.5, cfg["num_steps"]) ** 2
        self.alpha = np.cumprod(1.0 - self.beta)

        raw = np.fromfile(wt_path, "<f4")
        pos = 0
        with torch.no_grad():
            for v in self.model.state_dict().values():
                end = pos + v.numel()
                v.copy_(torch.from_numpy(raw[pos:end]).view_as(v))
                pos = end
        if pos != raw.size:
            raise RuntimeError("weights.bin size mismatch")
        self.model.eval()

    @staticmethod
    def build_mask(channels):
        allowed = np.zeros((4, 4), dtype=bool)
        for q in range(4):
            allowed[q, q] = True
            for c in channels:
                allowed[q, int(c)] = True
        full = np.repeat(np.repeat(allowed, 64, axis=0), 64, axis=1)
        m = torch.full((256, 256), float("-inf"), dtype=torch.float32)
        m[torch.from_numpy(full)] = 0.0
        return m

    def replay(self, target, channels, atlas, gap, probe):
        K = int(atlas.shape[0])
        R = int(probe.shape[0])
        ch_list = [int(c) for c in channels]
        restore = int(target) in ch_list
        mode = 3 if restore else int(target)
        mask = self.build_mask(ch_list)

        x = torch.zeros((K * R, 1, 256), dtype=torch.float32)
        for ci, c in enumerate(ch_list):
            vals = atlas[:, ci, :].copy()
            if restore and c == int(target):
                vals[:, gap] = -2.5
            x[:, 0, c * 64:(c + 1) * 64] = torch.from_numpy(np.repeat(vals, R, axis=0).astype(np.float32))

        cur = torch.from_numpy(np.tile(probe.astype(np.float32), (K, 1)))
        paths = np.zeros((K, R, 7, 64), dtype=np.float32)
        paths[:, :, 0, :] = cur.numpy().reshape(K, R, 64)

        with torch.inference_mode():
            for i in range(6):
                s = DIFFUSION_LEVELS[i]
                sn = DIFFUSION_LEVELS[i + 1]
                x[:, 0, mode * 64:(mode + 1) * 64] = cur
                step_t = torch.full((K * R,), s, dtype=torch.long)
                m = self.model(x, step_t, mask, mode, int(target))[:, 0, :]
                a_s = float(self.alpha[s])
                a_sn = float(self.alpha[sn])
                e = (cur - (a_s ** 0.5) * m) / ((1.0 - a_s) ** 0.5)
                cur = (a_sn ** 0.5) * m + ((1.0 - a_sn) ** 0.5) * e
                paths[:, :, i + 1, :] = cur.numpy().reshape(K, R, 64)

        F = lock_bank(paths, target, ch_list, atlas, gap)
        return paths, F


def lock_bank(paths, target, channels, atlas, gap):
    ch_list = [int(c) for c in channels]
    F = paths[:, :, 6, :].astype(np.float64).copy()
    if int(target) in ch_list:
        t_ci = ch_list.index(int(target))
        F[:, :, ~gap] = atlas[:, None, t_ci, ~gap]
    return F


def compute_raw_buffers(atlas, gain, delay):
    G, D, C = gain.shape
    K = atlas.shape[0]
    raw = np.zeros((G, D, K, C, 64), dtype=np.float64)
    idx_base = np.arange(64)
    for g in range(G):
        for d in range(D):
            for c in range(C):
                dl = int(delay[g, d, c])
                src = idx_base - dl
                valid = (src >= 0) & (src < 64)
                if np.any(valid):
                    buf = np.zeros((K, 64), dtype=np.float64)
                    buf[:, valid] = gain[g, d, c] * atlas[:, c, src[valid]]
                    raw[g, d, :, c, :] = buf
    return raw


def compute_aperture(raw, index):
    G, D, K, C, _ = raw.shape
    ap = np.zeros((4, G, D, K, C, 16), dtype=np.float64)
    for p in range(4):
        for c in range(C):
            ix = index[p, c]
            ap[p, :, :, :, c, :] = 0.5 * (raw[:, :, :, c, ix] + raw[:, :, :, c, ix + 1])
    return ap.reshape(4, G, D, K, C * 16)


def compute_event_tables(F, gates, sensitivity, Q):
    K, R, _ = F.shape
    D = sensitivity.shape[1]
    proj = np.abs(np.einsum("pjn,krn->pjkr", gates, F))
    scaled = sensitivity[:, :, None, None, None] * np.transpose(proj, (0, 2, 3, 1))[:, None, :, :, :]
    dep = np.minimum(Q - 1, np.floor(scaled)).astype(np.int64)
    bits = np.zeros((4, D, K, R, Q, 4), dtype=np.int64)
    q_cur = np.broadcast_to(np.arange(Q, dtype=np.int64)[None, None, None, None, :], (4, D, K, R, Q)).copy()
    for j in range(4):
        tot = q_cur + dep[:, :, :, :, j:j + 1]
        bits[:, :, :, :, :, j] = tot // Q
        q_cur = tot % Q
    return bits, q_cur, bits.sum(axis=-1)


def verify_deposit_margin(F, gates, sensitivity, Q, eps=3e-5):
    for p in range(4):
        for j in range(4):
            l1 = float(np.sum(np.abs(gates[p, j])))
            proj = np.abs(np.einsum("n,krn->kr", gates[p, j], F))
            for d in range(sensitivity.shape[1]):
                sens = float(sensitivity[p, d])
                val = sens * proj
                dv = sens * eps * l1
                lo = np.minimum(Q - 1, np.floor(np.maximum(0.0, val - dv)))
                hi = np.minimum(Q - 1, np.floor(val + dv))
                if np.any(lo != hi):
                    return False
    return True


def build_gdh_transition(hazard, change, switch):
    _, D, H = hazard.shape
    G = switch.shape[2]
    T = np.zeros((4, G, D, H, G, D, H), dtype=np.float64)
    for p in range(4):
        for d0 in range(D):
            for h0 in range(H):
                hz = hazard[p, d0, h0]
                if h0 + 1 < H:
                    for g0 in range(G):
                        T[p, g0, d0, h0, g0, d0, h0 + 1] += 1.0 - hz
                for d1 in range(D):
                    ch = change[p, d0, d1]
                    if ch > 0.0:
                        for g0 in range(G):
                            for g1 in range(G):
                                T[p, g0, d0, h0, g1, d1, 0] += hz * ch * switch[p, d1, g0, g1]
    return T


def compute_risk_table(T_gdh, cardio, next_q, pulse_count, alarm):
    _, G, D, H, _, _, _ = T_gdh.shape
    _, K, _ = cardio.shape
    _, _, _, R, Q = next_q.shape
    hit = (pulse_count >= alarm).astype(np.float64)
    T_d1 = T_gdh.sum(axis=(4, 6))
    f = np.zeros((5, 4, G, D, H, K, R, Q), dtype=np.float64)
    for pt in range(4):
        p1 = (pt + 1) % 4
        hk = np.einsum("ij,djrl->dirl", cardio[p1], hit[p1])
        f[0, pt] = np.einsum("abce,eirl->abcirl", T_d1[p1], hk)
    d_ix = np.arange(D)[:, None, None, None]
    k_ix = np.arange(K)[None, :, None, None]
    r_ix = np.arange(R)[None, None, :, None]
    for m in range(1, 5):
        for pt in range(4):
            p1 = (pt + 1) % 4
            nxt = next_q[p1]
            f_prev = f[m - 1, p1]
            gathered = np.transpose(f_prev, (1, 3, 4, 5, 0, 2))[d_ix, k_ix, r_ix, nxt]
            gathered = np.transpose(gathered, (4, 0, 5, 1, 2, 3))
            surv = (1.0 - hit[p1])[None, :, None, :, :, :] * gathered
            sk = np.einsum("ij,abcjrl->abcirl", cardio[p1], surv)
            f[m, pt] = np.einsum("abcdef,defirl->abcirl", T_gdh[p1], sk)
    risk_tbl = np.zeros((4, G, D, H, K, R, Q, 6), dtype=np.float64)
    for m in range(5):
        risk_tbl[..., m] = f[m]
    risk_tbl[..., 5] = np.clip(1.0 - risk_tbl[..., :5].sum(axis=-1), 0.0, 1.0)
    return risk_tbl


class ExactReferenceFilter:
    """Zero-underflow exact Bayesian filter and 5-step risk forecaster."""

    def __init__(self, pkt, F):
        self.pkt = pkt
        self.G, self.D, self.C = pkt["gain"].shape
        self.K = pkt["atlas"].shape[0]
        self.R = pkt["probe"].shape[0]
        self.H = pkt["hazard"].shape[2]
        self.Q = int(pkt["capacity"])
        self.N = self.C * 16
        self.M = self.G * self.D * self.K

        raw = compute_raw_buffers(pkt["atlas"], pkt["gain"], pkt["delay"])
        self.ap = compute_aperture(raw, pkt["index"])
        self.bits, self.next_q, self.pulse_count = compute_event_tables(
            F, pkt["gates"], pkt["sensitivity"], self.Q
        )
        self.T_gdh = build_gdh_transition(pkt["hazard"], pkt["change"], pkt["switch"])
        self.risk_tbl = compute_risk_table(
            self.T_gdh, pkt["cardio"], self.next_q, self.pulse_count, int(pkt["alarm"])
        )

        self.L_inv = np.zeros((4, 2, self.N, self.N), dtype=np.float64)
        self.const_u = np.zeros((4, 2), dtype=np.float64)
        self.w_ap = np.zeros((4, 2, self.G, self.D, self.K, self.N), dtype=np.float64)
        for p in range(4):
            for u in range(2):
                L = np.linalg.cholesky(pkt["cov"][p, u])
                Linv = np.linalg.inv(L)
                self.L_inv[p, u] = Linv
                self.const_u[p, u] = -0.5 * (self.N * np.log(2.0 * np.pi) + 2.0 * np.sum(np.log(np.diag(L))))
                self.w_ap[p, u] = np.einsum("ij,gdkj->gdki", Linv, self.ap[p])
        self.norm2 = np.sum(self.w_ap * self.w_ap, axis=-1)

        self.q_scatter = np.zeros((4, self.D, self.K, self.R, self.Q, self.Q), dtype=np.float64)
        p_ix, d_ix, k_ix, r_ix, q_ix = np.indices((4, self.D, self.K, self.R, self.Q))
        self.q_scatter[p_ix, d_ix, k_ix, r_ix, q_ix, self.next_q] = 1.0

        self.stay_cross = np.zeros((4, 2, self.G, self.D, self.K, self.K), dtype=np.float64)
        self.exit_cross = np.zeros((4, 2, self.D, self.M, self.G * self.K), dtype=np.float64)
        self.exit_wt = np.zeros((4, self.D, self.M, self.G * self.K), dtype=np.float64)
        for p in range(4):
            tap = pkt["tap"][p]
            for d1 in range(self.D):
                wt = (
                    pkt["change"][p, None, :, None, None, d1, None]
                    * pkt["switch"][p, d1, :, None, None, :, None]
                    * pkt["cardio"][p, None, None, :, None, :]
                )
                self.exit_wt[p, d1] = wt.reshape(self.M, self.G * self.K)
                t1 = tap[d1]
                coeff = -t1 * (1.0 - t1)
                for u in range(2):
                    w = self.w_ap[p, u]
                    wf = w.reshape(self.M, self.N)
                    for g in range(self.G):
                        self.stay_cross[p, u, g, d1] = coeff * (w[g, d1] @ w[g, d1].T)
                    w_d1 = w[:, d1, :, :].reshape(self.G * self.K, self.N)
                    self.exit_cross[p, u, d1] = coeff * (wf @ w_d1.T)

        self.t = 0
        self.post = None

    def _event_lik(self, p, sym):
        B = sym.shape[0]
        L_sym = np.ones((B, 2, self.D, self.K, self.R, self.Q), dtype=np.float64)
        for u in range(2):
            lp = self.pkt["link"][p, u]
            for j in range(4):
                s_col = lp[:, sym[:, j]].T
                b_j = self.bits[p, :, :, :, :, j]
                L_sym[:, u] *= np.where(
                    b_j[None, ...] == 0,
                    s_col[:, 0, None, None, None, None],
                    s_col[:, 1, None, None, None, None],
                )
        return L_sym

    def step(self, y, sym):
        B = y.shape[0]
        p = self.t % 4
        L_sym = self._event_lik(p, sym)
        bp = self.pkt["burstprob"][p]

        if self.t == 0:
            pr = (
                self.pkt["prior"][:, None, None, None]
                * self.pkt["entry"][None, :, None, None]
                * self.pkt["init"][None, None, :, None]
                * self.pkt["style"][None, None, None, :]
            )
            log_u = np.empty((2, B, self.G, self.D, self.K, self.R), dtype=np.float64)
            for u in range(2):
                z = y @ self.L_inv[p, u].T
                z2 = np.sum(z * z, axis=-1)
                dot = np.einsum("bn,gdkn->bgdk", z, self.w_ap[p, u])
                ll_y = self.const_u[p, u] - 0.5 * (
                    z2[:, None, None, None] - 2.0 * dot + self.norm2[p, u][None, ...]
                )
                pu = (1.0 - bp) if u == 0 else bp
                ev = pu[None, None, :, None, None] * L_sym[:, u, :, :, :, 0][:, None, :, :, :]
                log_u[u] = ll_y[..., None] + np.log(np.maximum(1e-300, ev))
            mx = np.maximum(log_u[0], log_u[1])
            ll = mx + np.log(np.exp(log_u[0] - mx) + np.exp(log_u[1] - mx))
            log_w = ll + np.log(np.maximum(1e-300, pr))[None, ...]
            log_w -= log_w.max(axis=(1, 2, 3, 4), keepdims=True)
            w = np.exp(log_w)
            w /= w.sum(axis=(1, 2, 3, 4), keepdims=True)
            post = np.zeros((B, self.G, self.D, self.H, self.K, self.R, self.Q), dtype=np.float64)
            qmap0 = self.q_scatter[0, :, :, :, 0, :]
            post[:, :, :, 0, :, :, :] = np.einsum("bgdkr,dkrq->bgdkrq", w, qmap0)
            self.post = post
        else:
            tap = self.pkt["tap"][p]
            hz = self.pkt["hazard"][p]
            RQ = self.R * self.Q
            exit_in = np.einsum("bgdhkrq,dh->bgdkrq", self.post, hz).reshape(B, self.M, RQ)
            if self.H > 1:
                stay_in = (
                    self.post[:, :, :, :self.H - 1, :, :, :]
                    * (1.0 - hz[:, :self.H - 1])[None, None, :, :, None, None, None]
                ).reshape(B, self.G, self.D, self.H - 1, self.K, RQ)
            else:
                stay_in = None

            term_exit = np.zeros((2, B, self.G, self.D, self.K, RQ), dtype=np.float64)
            shift_exit = np.full((2, B, self.D), -np.inf, dtype=np.float64)
            term_stay = np.zeros((2, B, self.G, self.D, self.H, self.K, RQ), dtype=np.float64)
            shift_stay = np.full((2, B, self.G, self.D), -np.inf, dtype=np.float64)

            for u in range(2):
                z = y @ self.L_inv[p, u].T
                z2 = np.sum(z * z, axis=-1)
                base_b = self.const_u[p, u] - 0.5 * z2
                w_flat = self.w_ap[p, u].reshape(self.M, self.N)
                dots = z @ w_flat.T
                dots_gdk = dots.reshape(B, self.G, self.D, self.K)
                n2_flat = self.norm2[p, u].reshape(self.M)
                n2_gdk = self.norm2[p, u]

                for d1 in range(self.D):
                    t1 = tap[d1]
                    c1 = 1.0 - t1
                    lp_all = t1 * dots - 0.5 * (t1 * t1) * n2_flat[None, :]
                    lc_d1 = c1 * dots_gdk[:, :, d1, :] - 0.5 * (c1 * c1) * n2_gdk[None, :, d1, :]

                    lc_flat = lc_d1.reshape(B, self.G * self.K)
                    log_k_e = lp_all[:, :, None] + lc_flat[:, None, :] + self.exit_cross[p, u, d1][None, :, :]
                    wt_e = self.exit_wt[p, d1]
                    masked_e = np.where((wt_e > 0)[None, :, :], log_k_e, -np.inf)
                    mx_e = masked_e.max(axis=(1, 2))
                    kern_e = np.exp(masked_e - mx_e[:, None, None]) * wt_e[None, :, :]
                    out_e = np.matmul(kern_e.transpose(0, 2, 1), exit_in)
                    term_exit[u, :, :, d1, :, :] = out_e.reshape(B, self.G, self.K, RQ)
                    shift_exit[u, :, d1] = base_b + mx_e

                    if self.H > 1:
                        lp_d1 = lp_all.reshape(B, self.G, self.D, self.K)[:, :, d1, :]
                        for g in range(self.G):
                            log_k_s = lp_d1[:, g, :, None] + lc_d1[:, g, None, :] + self.stay_cross[p, u, g, d1][None, :, :]
                            mx_s = log_k_s.max(axis=(1, 2))
                            kern_s = np.exp(log_k_s - mx_s[:, None, None]) * self.pkt["cardio"][p][None, :, :]
                            out_s = np.matmul(kern_s.transpose(0, 2, 1)[:, None, :, :], stay_in[:, g, d1])
                            term_stay[u, :, g, d1, 1:, :, :] = out_s
                            shift_stay[u, :, g, d1] = base_b + mx_s

            max_e = shift_exit.max(axis=(0, 2))
            gmax = np.maximum(max_e, shift_stay.max(axis=(0, 2, 3))) if self.H > 1 else max_e

            comb = np.zeros((B, self.G, self.D, self.H, self.K, self.R, self.Q), dtype=np.float64)
            for u in range(2):
                pu = (1.0 - bp) if u == 0 else bp
                ev = pu[None, None, :, None, None, None, None] * L_sym[:, u][:, None, :, None, :, :, :]
                pred_u = np.zeros((B, self.G, self.D, self.H, self.K, RQ), dtype=np.float64)
                sc_e = np.exp(shift_exit[u] - gmax[:, None])
                pred_u[:, :, :, 0, :, :] = term_exit[u] * sc_e[:, None, :, None, None]
                if self.H > 1:
                    sc_s = np.exp(shift_stay[u] - gmax[:, None, None])
                    pred_u[:, :, :, 1:, :, :] = term_stay[u, :, :, :, 1:, :, :] * sc_s[:, :, :, None, None, None]
                comb += pred_u.reshape(B, self.G, self.D, self.H, self.K, self.R, self.Q) * ev

            new_post = np.einsum("bgdhkrq,dkrqm->bgdhkrm", comb, self.q_scatter[p])
            new_post /= new_post.sum(axis=(1, 2, 3, 4, 5, 6), keepdims=True)
            self.post = new_post

        mass = self.post.sum(axis=(1, 2, 3))
        risk = np.einsum("bgdhkrq,gdhkrqm->bm", self.post, self.risk_tbl[p])
        self.t += 1
        return mass, risk


def simulate_stream(rng, pkt, F, B, T):
    """Simulate B episodes of T frames strictly following the CONTRACT.md device law."""
    G, D, C = pkt["gain"].shape
    K = pkt["atlas"].shape[0]
    R = pkt["probe"].shape[0]
    Q = int(pkt["capacity"])
    N = C * 16

    raw = compute_raw_buffers(pkt["atlas"], pkt["gain"], pkt["delay"])
    ap = compute_aperture(raw, pkt["index"])
    bits_tbl, next_q_tbl, pulse_cnt_tbl = compute_event_tables(F, pkt["gates"], pkt["sensitivity"], Q)
    T_gdh = build_gdh_transition(pkt["hazard"], pkt["change"], pkt["switch"])
    risk_tbl = compute_risk_table(T_gdh, pkt["cardio"], next_q_tbl, pulse_cnt_tbl, int(pkt["alarm"]))

    L_chol = np.zeros((4, 2, N, N), dtype=np.float64)
    for p in range(4):
        for u in range(2):
            L_chol[p, u] = np.linalg.cholesky(pkt["cov"][p, u])

    def sample_cat(probs):
        cdf = np.cumsum(probs, axis=-1)
        cdf[:, -1] = 1.0
        u = rng.random(probs.shape[0])[:, None]
        return (u > cdf).sum(axis=-1).astype(np.int64)

    k = sample_cat(np.broadcast_to(pkt["init"], (B, K)))
    d = sample_cat(np.broadcast_to(pkt["entry"], (B, D)))
    g = sample_cat(np.broadcast_to(pkt["prior"], (B, G)))
    r = sample_cat(np.broadcast_to(pkt["style"], (B, R)))
    h = np.zeros(B, dtype=np.int64)
    q_prev = np.zeros(B, dtype=np.int64)

    Y_seq, S_seq = [], []
    truth = dict(k=[], r=[], q=[], L=[])
    prev_g = prev_d = prev_k = None

    for t in range(T):
        p = t % 4
        if t > 0:
            prev_g, prev_d, prev_k = g.copy(), d.copy(), k.copy()
            k = sample_cat(pkt["cardio"][p, prev_k])
            hz = pkt["hazard"][p, prev_d, h]
            ex = rng.random(B) < hz
            new_d = sample_cat(pkt["change"][p, prev_d])
            new_g = sample_cat(pkt["switch"][p, new_d, prev_g])
            d = np.where(ex, new_d, prev_d)
            g = np.where(ex, new_g, prev_g)
            h = np.where(ex, 0, h + 1)

        if t == 0:
            mu = ap[0, g, d, k]
        else:
            tp = pkt["tap"][p, d][:, None]
            mu = tp * ap[p, prev_g, prev_d, prev_k] + (1.0 - tp) * ap[p, g, d, k]

        u_burst = (rng.random(B) < pkt["burstprob"][p, d]).astype(np.int64)
        z = rng.standard_normal((B, N))
        y = np.empty((B, N), dtype=np.float64)
        for uval in (0, 1):
            m = u_burst == uval
            if np.any(m):
                y[m] = mu[m] + z[m] @ L_chol[p, uval].T

        b_em = bits_tbl[p, d, k, r, q_prev]
        q_cur = next_q_tbl[p, d, k, r, q_prev]
        sym = np.empty((B, 4), dtype=np.int64)
        for j in range(4):
            probs = pkt["link"][p, u_burst, b_em[:, j]]
            sym[:, j] = sample_cat(probs)

        L_true = risk_tbl[p, g, d, h, k, r, q_cur]
        Y_seq.append(y)
        S_seq.append(sym)
        truth["k"].append(k.copy())
        truth["r"].append(r.copy())
        truth["q"].append(q_cur.copy())
        truth["L"].append(L_true.copy())
        q_prev = q_cur

    return Y_seq, S_seq, truth


def score_deployment(pkt, F, Y_clean, truth, masses, risks):
    """Compute exact CONTRACT.md deployment losses (Lead, Target, Energy, Charge, Joint, Forecast)."""
    X = pkt["atlas"]
    K, R, _ = F.shape
    Q = int(pkt["capacity"])
    T = len(masses)
    B = masses[0].shape[0]
    Ff = F.reshape(K * R, 64)
    diff_F = Ff[:, None, :] - Ff[None, :, :]
    D_ab = np.sqrt(np.mean(diff_F * diff_F, axis=-1))

    lead_sq = 0.0
    lead_cnt = 0
    tgt_sq = 0.0
    tgt_cnt = 0
    en_sum = 0.0
    ch_sum = 0.0
    jt_sum = 0.0
    fc_sq = 0.0
    n_tot = B * T

    for t in range(T):
        w = masses[t].astype(np.float64)
        w = w / w.sum(axis=(1, 2, 3), keepdims=True)
        rk = risks[t].astype(np.float64)
        rk = rk / rk.sum(axis=-1, keepdims=True)

        kt = truth["k"][t]
        rt = truth["r"][t]
        qt = truth["q"][t]
        Lt = truth["L"][t]

        m = w.sum(axis=3)
        v = m.sum(axis=2)

        MX = np.einsum("bk,kcn->bcn", v, X)
        err_X = MX - X[kt]
        lead_sq += float(np.sum(err_X * err_X))
        lead_cnt += err_X.size

        MF = np.einsum("bkr,krn->bn", m, F)
        err_Y = MF - Y_clean[kt]
        tgt_sq += float(np.sum(err_Y * err_Y))
        tgt_cnt += err_Y.size

        mf = m.reshape(B, K * R)
        at = kt * R + rt
        term1 = np.sum(mf * D_ab[at], axis=1)
        term2 = 0.5 * np.sum((mf @ D_ab) * mf, axis=1)
        en_sum += float(np.sum(term1 - term2))

        q_marg = w.sum(axis=(1, 2))
        cdf = np.cumsum(q_marg, axis=1)[:, :Q - 1]
        ind = (qt[:, None] <= np.arange(Q - 1)[None, :]).astype(np.float64)
        ch_sum += float(np.mean((cdf - ind) ** 2)) * B

        p_true = w[np.arange(B), kt, rt, qt]
        jt_sum += float(np.sum(-np.log(np.maximum(1e-12, p_true))))

        fc_sq += float(np.sum((rk - Lt) ** 2))

    return dict(
        Lead=float(np.sqrt(lead_sq / lead_cnt)),
        Target=float(np.sqrt(tgt_sq / tgt_cnt)),
        Energy=float(en_sum / n_tot),
        Charge=float(ch_sum / n_tot),
        Joint=float(jt_sum / n_tot),
        Forecast=float(np.sqrt(fc_sq / n_tot)),
    )
