"""Independent synthetic telemetry workloads, physiological beat generator, and CPU replay."""
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import torch

EXPECTED_SHA256 = {
    "network.py": "a72d3aeea618cfe807a06b258bdf7ed77c6b42af550a0a1fac2bae31da937051",
    "weights.bin": "8664230ce696942e01a30f0482c36532660b39b9c80d05f7f4ab8e17c7a7d210",
}

DIFFUSION_LEVELS = (48, 40, 32, 24, 16, 8, 0)

# Exact inclusive upper limits from CONTRACT.md: (Lead, Slope, Paired, Target, Energy)
CONTRACT_LIMITS = {
    "P->E":   (0.15294, 0.04395, 0.09877, 0.24597, 0.04195),
    "E->P":   (0.17886, 0.17919, 0.17769, 0.25074, 0.09198),
    "PE->B":  (0.14243, 0.10245, 0.21087, 0.23500, 0.07706),
    "B->E":   (0.16831, 0.04806, 0.09438, 0.19897, 0.03431),
    "BE->P":  (0.13255, 0.09065, 0.13005, 0.17125, 0.04559),
    "E->B":   (0.17211, 0.18060, 0.20947, 0.28505, 0.10506),
    "PE->E":  (0.12366, 0.03828, 0.12574, 0.21165, 0.05731),
    "B->B":   (0.11410, 0.03454, 0.17967, 0.30997, 0.08723),
    "PBE->P": (0.12766, 0.08471, 0.11462, 0.16328, 0.04755),
    "PBE->B": (0.12064, 0.08752, 0.15355, 0.18644, 0.05544),
    "P->P":   (0.11039, 0.03234, 0.16303, 0.30441, 0.08400),
    "PBE->E": (0.10544, 0.03209, 0.08744, 0.22099, 0.03129),
}

POOLED_LIMITS = (0.13742, 0.07953, 0.14544, 0.23198, 0.06323)

METRIC_NAMES = ("Lead", "Slope", "Paired", "Target", "Energy")

# Twelve deployments grouped into 5 distinct clinical/telemetry stress families (Families 3-7)
DEPLOYMENTS = [
    ("P->E",   "translation_preset_tap_coupling",  [0],       2,
     dict(seed=201, B=512, T=14, K=12, R=4, G=3, D=4, H=4,
          sigma0=0.118, sigma1=0.52, tap_hi=0.52, scale_P=1.08, scale_E=1.02, blend_e=0.65)),
    ("E->P",   "translation_semimarkov_burst_loss", [2],       0,
     dict(seed=202, B=512, T=14, K=12, R=4, G=3, D=4, H=5,
          sigma0=0.145, sigma1=0.62, tap_hi=0.46, scale_E=1.35, blend_e=0.48, burst_hi=0.65)),
    ("PE->B",  "multilead_cross_cov_translation",  [0, 2],    1,
     dict(seed=203, B=512, T=14, K=12, R=4, G=3, D=4, H=4,
          sigma0=0.165, sigma1=0.66, tap_hi=0.48, corr_c=0.78, scale_P=1.02, scale_B=0.98, scale_E=1.10, blend_b=0.85)),
    ("B->E",   "translation_preset_tap_coupling",  [1],       2,
     dict(seed=204, B=512, T=14, K=12, R=4, G=3, D=4, H=4,
          sigma0=0.088, sigma1=0.40, tap_hi=0.52, scale_B=0.92, scale_E=0.95, blend_e=0.72)),
    ("BE->P",  "multilead_cross_cov_translation",  [1, 2],    0,
     dict(seed=205, B=512, T=14, K=12, R=4, G=3, D=4, H=4,
          sigma0=0.136, sigma1=0.56, tap_hi=0.48, corr_c=0.78, scale_B=0.94, scale_E=1.10, blend_p=0.84)),
    ("E->B",   "translation_semimarkov_burst_loss", [2],       1,
     dict(seed=206, B=512, T=14, K=12, R=4, G=3, D=4, H=5,
          sigma0=0.062, sigma1=0.30, tap_hi=0.46, scale_E=1.28, blend_e=0.62, blend_b=0.90, burst_hi=0.65)),
    ("PE->E",  "landmark_gap_restoration",         [0, 2],    2,
     dict(seed=207, B=512, T=14, K=12, R=4, G=3, D=4, H=4,
          sigma0=0.188, sigma1=0.74, tap_hi=0.50, gap_range=(9, 22), corr_c=0.74, blend_e=0.65)),
    ("B->B",   "landmark_gap_restoration",         [1],       1,
     dict(seed=208, B=512, T=14, K=12, R=4, G=3, D=4, H=4,
          sigma0=0.077, sigma1=0.39, tap_hi=0.50, gap_range=(18, 38), scale_B=0.95, blend_b=0.82)),
    ("PBE->P", "trilead_multiplex_and_pooled_sla", [0, 1, 2], 0,
     dict(seed=209, B=512, T=14, K=12, R=4, G=3, D=4, H=4,
          sigma0=0.185, sigma1=0.72, tap_hi=0.48, gap_range=(22, 42), corr_c=0.76, blend_p=0.84)),
    ("PBE->B", "trilead_multiplex_and_pooled_sla", [0, 1, 2], 1,
     dict(seed=210, B=512, T=14, K=12, R=4, G=3, D=4, H=4,
          sigma0=0.195, sigma1=0.74, tap_hi=0.48, gap_range=(18, 38), corr_c=0.76, blend_b=0.86)),
    ("P->P",   "landmark_gap_restoration",         [0],       0,
     dict(seed=211, B=512, T=14, K=12, R=4, G=3, D=4, H=4,
          sigma0=0.090, sigma1=0.42, tap_hi=0.50, gap_range=(22, 42), scale_P=1.08, blend_p=0.82)),
    ("PBE->E", "trilead_multiplex_and_pooled_sla", [0, 1, 2], 2,
     dict(seed=212, B=512, T=14, K=12, R=4, G=3, D=4, H=5,
          sigma0=0.182, sigma1=0.70, tap_hi=0.48, gap_range=(9, 22), corr_c=0.76, blend_e=0.68)),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class ReferenceDiffusion:
    """Independent CPU reference loader for Backbone + weights.bin (never imports candidate engine)."""

    def __init__(self, workspace: Path):
        net_path = workspace / "network.py"
        w_path = workspace / "weights.bin"
        spec = importlib.util.spec_from_file_location("_verifier_ref_network", str(net_path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        cfg = dict(
            channels=48, layers=2, nheads=4,
            diffusion_embedding_dim=48, num_steps=50,
            beta_start=0.0001, beta_end=0.5, schedule="quad",
        )
        self.backbone = mod.Backbone(cfg, "cpu", 256, 1)
        beta = np.linspace(cfg["beta_start"] ** 0.5, cfg["beta_end"] ** 0.5, cfg["num_steps"]) ** 2
        self.alpha = np.cumprod(1.0 - beta)
        raw = np.fromfile(w_path, "<f4")
        pos = 0
        with torch.no_grad():
            for v in self.backbone.state_dict().values():
                end = pos + v.numel()
                v.copy_(torch.from_numpy(raw[pos:end]).view_as(v))
                pos = end
        if pos != raw.size:
            raise RuntimeError("Reference weight layout mismatch")
        self.backbone.eval()

    @staticmethod
    def build_mask(avail):
        mask = torch.ones((256, 256), dtype=torch.bool)
        for q in range(4):
            mask[q * 64:(q + 1) * 64, q * 64:(q + 1) * 64] = False
            for k in avail:
                mask[q * 64:(q + 1) * 64, k * 64:(k + 1) * 64] = False
        return mask

    def _base_tensor(self, atlas, channels, target, gap, R):
        K = atlas.shape[0]
        avail = [int(c) for c in channels]
        is_rest = int(target) in avail
        base = torch.zeros((K, R, 1, 256), dtype=torch.float32)
        for ci, ch in enumerate(avail):
            arr = torch.tensor(atlas[:, ci, :], dtype=torch.float32)
            if is_rest and ch == int(target):
                arr[:, gap] = -2.5
            base[:, :, 0, ch * 64:(ch + 1) * 64] = arr[:, None, :]
        return base.reshape(K * R, 1, 256)

    def replay_open_loop(self, atlas, channels, target, gap, probes):
        """Full 7-state deterministic DDIM trajectory from probe on CPU."""
        K, R = atlas.shape[0], probes.shape[0]
        avail = [int(c) for c in channels]
        is_rest = int(target) in avail
        mode = 3 if is_rest else int(target)
        borrow = int(target)
        mask = self.build_mask(avail)
        base = self._base_tensor(atlas, channels, target, gap, R)

        cur = torch.tensor(probes, dtype=torch.float32)[None, :, None, :].expand(K, R, 1, 64).reshape(K * R, 1, 64).clone()
        out = np.empty((K, R, 7, 64), dtype=np.float32)
        out[:, :, 0, :] = cur.reshape(K, R, 64).numpy()
        with torch.inference_mode():
            for i in range(6):
                s_cur, s_nxt = DIFFUSION_LEVELS[i], DIFFUSION_LEVELS[i + 1]
                xin = base.clone()
                xin[:, :, mode * 64:(mode + 1) * 64] = cur
                m = self.backbone(xin, torch.full((K * R,), s_cur, dtype=torch.long), mask, mode, borrow)
                a_cur, a_nxt = float(self.alpha[s_cur]), float(self.alpha[s_nxt])
                e = (cur - np.sqrt(a_cur) * m) / np.sqrt(1.0 - a_cur)
                cur = np.sqrt(a_nxt) * m + np.sqrt(1.0 - a_nxt) * e
                out[:, :, i + 1, :] = cur.reshape(K, R, 64).numpy()
        return out

    def check_candidate_paths(self, cand_paths, atlas, channels, target, gap, probes):
        """Return (max_init_err, max_open_loop_err, max_adjacent_pair_err, ref_paths)."""
        K, R = atlas.shape[0], probes.shape[0]
        avail = [int(c) for c in channels]
        is_rest = int(target) in avail
        mode = 3 if is_rest else int(target)
        borrow = int(target)
        mask = self.build_mask(avail)
        base = self._base_tensor(atlas, channels, target, gap, R)

        ref_paths = self.replay_open_loop(atlas, channels, target, gap, probes)
        cand_f64 = cand_paths.astype(np.float64)
        init_err = float(np.max(np.abs(cand_f64[:, :, 0, :] - probes.astype(np.float64)[None, :, :])))
        open_err = float(np.max(np.abs(cand_f64 - ref_paths.astype(np.float64))))

        # Also check pairwise adjacent consistency directly from candidate's state i -> state i+1
        pair_err = 0.0
        with torch.inference_mode():
            for i in range(6):
                s_cur, s_nxt = DIFFUSION_LEVELS[i], DIFFUSION_LEVELS[i + 1]
                cur = torch.tensor(cand_paths[:, :, i, :], dtype=torch.float32).reshape(K * R, 1, 64)
                xin = base.clone()
                xin[:, :, mode * 64:(mode + 1) * 64] = cur
                m = self.backbone(xin, torch.full((K * R,), s_cur, dtype=torch.long), mask, mode, borrow)
                a_cur, a_nxt = float(self.alpha[s_cur]), float(self.alpha[s_nxt])
                e = (cur - np.sqrt(a_cur) * m) / np.sqrt(1.0 - a_cur)
                nxt = (np.sqrt(a_nxt) * m + np.sqrt(1.0 - a_nxt) * e).reshape(K, R, 64).numpy().astype(np.float64)
                step_err = float(np.max(np.abs(cand_f64[:, :, i + 1, :] - nxt)))
                if step_err > pair_err:
                    pair_err = step_err
        return init_err, open_err, pair_err, ref_paths


def compute_raw_apertures(atlas, gain, delay, index):
    """Return noiseless aperture-averaged raw buffers of shape (G, 4, D, K, 16*C)."""
    K, C, _ = atlas.shape
    G, D, _ = gain.shape
    N = 16 * C
    raw = np.zeros((G, D, K, C, 64), dtype=np.float64)
    for g in range(G):
        for d in range(D):
            for c in range(C):
                dl = int(delay[g, d, c])
                gn = float(gain[g, d, c])
                if dl == 0:
                    raw[g, d, :, c, :] = gn * atlas[:, c, :]
                elif dl > 0:
                    if dl < 64:
                        raw[g, d, :, c, dl:] = gn * atlas[:, c, :64 - dl]
                else:
                    s = -dl
                    if s < 64:
                        raw[g, d, :, c, :64 - s] = gn * atlas[:, c, s:]
    R_ap = np.empty((G, 4, D, K, N), dtype=np.float64)
    for p in range(4):
        for c in range(C):
            idx = index[p, c]
            R_ap[:, p, :, :, c * 16:(c + 1) * 16] = 0.5 * (raw[:, :, :, c, idx] + raw[:, :, :, c, idx + 1])
    return R_ap


def simulate_episodes(rng, pkt_params, B, T):
    """Exact CONTRACT.md Acquisition law simulator."""
    atlas = pkt_params["atlas"]
    prior = pkt_params["prior"]
    init = pkt_params["init"]
    cardio = pkt_params["cardio"]
    entry = pkt_params["entry"]
    hazard = pkt_params["hazard"]
    change = pkt_params["change"]
    gain = pkt_params["gain"]
    delay = pkt_params["delay"]
    tap = pkt_params["tap"]
    index = pkt_params["index"]
    burstprob = pkt_params["burstprob"]
    cov = pkt_params["cov"]

    K, C, _ = atlas.shape
    G, D, _ = gain.shape
    N = 16 * C

    R_ap = compute_raw_apertures(atlas, gain, delay, index)
    L_chol = np.array([[np.linalg.cholesky(cov[p, u]) for u in range(2)] for p in range(4)])

    z_true = np.empty((B, T), dtype=np.int64)
    y_obs = np.empty((B, T, N), dtype=np.float64)

    g_arr = rng.choice(G, size=B, p=prior)
    k_cur = rng.choice(K, size=B, p=init)
    d_cur = rng.choice(D, size=B, p=entry)
    h_cur = np.zeros(B, dtype=np.int64)

    for t in range(T):
        p = t % 4
        if t == 0:
            mu = R_ap[g_arr, 0, d_cur, k_cur]
        else:
            k_prev = k_cur.copy()
            d_prev = d_cur.copy()
            h_prev = h_cur.copy()
            u_k = rng.random(B)
            cdf_k = np.cumsum(cardio[p, k_prev], axis=1)
            cdf_k[:, -1] = 1.0
            k_cur = (u_k[:, None] > cdf_k).sum(axis=1)

            leave = rng.random(B) < hazard[p, d_prev, h_prev]
            u_d = rng.random(B)
            cdf_d = np.cumsum(change[p, d_prev], axis=1)
            cdf_d[:, -1] = 1.0
            d_new = (u_d[:, None] > cdf_d).sum(axis=1)
            d_cur = np.where(leave, d_new, d_prev)
            h_cur = np.where(leave, 0, h_prev + 1)

            tp = tap[p, d_cur][:, None]
            mu = tp * R_ap[g_arr, p, d_prev, k_prev] + (1.0 - tp) * R_ap[g_arr, p, d_cur, k_cur]

        z_true[:, t] = k_cur
        u_burst = (rng.random(B) < burstprob[p, d_cur]).astype(np.int64)
        eps = rng.standard_normal((B, N))
        noise = np.empty((B, N), dtype=np.float64)
        for u in (0, 1):
            sel = (u_burst == u)
            if np.any(sel):
                noise[sel] = eps[sel] @ L_chol[p, u].T
        y_obs[:, t, :] = mu + noise

    return y_obs, z_true


def build_cov(C, sigma0, sigma1, corr_within=0.52, corr_cross=0.66):
    N = 16 * C
    cov = np.zeros((4, 2, N, N), dtype=np.float64)
    t_idx = np.arange(16)
    within = corr_within ** np.abs(t_idx[:, None] - t_idx[None, :])
    for p in range(4):
        for u in range(2):
            sig = sigma0 if u == 0 else sigma1
            mat = np.zeros((N, N), dtype=np.float64)
            for c1 in range(C):
                for c2 in range(C):
                    if c1 == c2:
                        blk = within
                    else:
                        sgn = 1.0 if ((p + c1 + c2) % 2 == 0) else -1.0
                        cc = corr_cross if u == 0 else min(0.85, corr_cross + 0.15)
                        blk = sgn * cc * within
                    mat[c1 * 16:(c1 + 1) * 16, c2 * 16:(c2 + 1) * 16] = blk
            eigvals, eigvecs = np.linalg.eigh(mat)
            eigvals = np.maximum(eigvals, 0.08)
            mat = (eigvecs * eigvals) @ eigvecs.T
            mat = 0.5 * (mat + mat.T)
            scale = (sig * (1.0 + 0.06 * p)) ** 2
            cov[p, u] = scale * mat
    return cov


def make_clinical_atlas(ref_diff: ReferenceDiffusion, rng, K=12, blend_e=0.55, blend_p=0.72, blend_b=0.78):
    """Build K clinically diverse, physiologically coupled (P, B, E) beats."""
    n = np.arange(64, dtype=np.float64)
    P_seed = np.zeros((K, 64), dtype=np.float64)
    B_seed = np.zeros((K, 64), dtype=np.float64)
    E_seed = np.zeros((K, 64), dtype=np.float64)

    for k in range(K):
        hr = rng.uniform(0.78, 1.30)
        tp = rng.uniform(25.0, 37.5)
        w_p = rng.uniform(2.8, 5.4) / hr
        notch_dt = rng.uniform(7.0, 12.0) / hr
        stiff = rng.uniform(0.15, 0.70)
        p_base = rng.uniform(-0.85, -0.38)
        p_amp = rng.uniform(0.85, 1.85)

        sig = 1.0 / (1.0 + np.exp(-(n - (tp - 3.5)) / rng.uniform(0.80, 1.30)))
        dec = np.exp(-np.maximum(0.0, n - tp) / (rng.uniform(8.5, 15.5) / hr))
        sh = sig * (0.60 * dec + 0.40 * np.exp(-((n - tp) / w_p) ** 2)
                    + stiff * 0.36 * np.exp(-((n - (tp + notch_dt)) / (4.5 / hr)) ** 2))
        sh /= max(sh.max(), 1e-6)
        P_seed[k] = p_base + p_amp * sh

        r_pos = 14.0 + rng.uniform(-1.3, 1.3)
        r_amp = rng.uniform(0.65, 1.95)
        r_w = rng.uniform(0.75, 1.35)
        p_pos = r_pos - rng.uniform(5.8, 9.2) / hr
        t_pos = r_pos + rng.uniform(13.0, 21.0) / hr
        t_sign = 1.0 if (k % 5 != 4) else -0.45
        st_lvl = rng.uniform(-0.14, 0.16) * np.exp(-((n - (r_pos + 7.0)) / 4.2) ** 2)
        E_seed[k] = (rng.uniform(-0.06, 0.06)
                     + rng.uniform(0.05, 0.24) * np.exp(-((n - p_pos) / (2.0 / hr)) ** 2)
                     - rng.uniform(0.05, 0.28) * np.exp(-((n - (r_pos - 1.6)) / 0.80) ** 2)
                     + r_amp * np.exp(-((n - r_pos) / r_w) ** 2)
                     - rng.uniform(0.10, 0.48) * np.exp(-((n - (r_pos + 1.7)) / 0.90) ** 2)
                     + st_lvl
                     + t_sign * rng.uniform(0.12, 0.45) * np.exp(-((n - t_pos) / (4.0 / hr)) ** 2))

        dbp = rng.uniform(58.0, 90.0)
        pp = rng.uniform(28.0, 60.0)
        sbp = min(158.0, dbp + pp)
        tb = tp - rng.uniform(2.8, 5.2)
        bsig = 1.0 / (1.0 + np.exp(-(n - (tb - 2.6)) / 0.78))
        bdec = np.exp(-np.maximum(0.0, n - tb) / (11.5 / hr))
        bsh = bsig * (0.64 * bdec + 0.36 * np.exp(-((n - tb) / (3.0 / hr)) ** 2)
                      + stiff * 0.30 * np.exp(-((n - (tb + notch_dt)) / (4.2 / hr)) ** 2))
        bsh /= max(bsh.max(), 1e-6)
        B_seed[k] = ((dbp + (sbp - dbp) * bsh) - 95.0) / 32.0

    pr = rng.standard_normal((2, 64)).astype(np.float32)
    zgap = np.zeros(64, dtype=bool)
    B_m = ref_diff.replay_open_loop(np.stack([P_seed, E_seed], axis=1), [0, 2], 1, zgap, pr)[:, :, 6, :].mean(axis=1).astype(np.float64)
    P_m = ref_diff.replay_open_loop(np.stack([B_m, E_seed], axis=1), [1, 2], 0, zgap, pr)[:, :, 6, :].mean(axis=1).astype(np.float64)
    E_m = ref_diff.replay_open_loop(np.stack([P_m, B_m], axis=1), [0, 1], 2, zgap, pr)[:, :, 6, :].mean(axis=1).astype(np.float64)

    P = blend_p * P_m + (1.0 - blend_p) * P_seed
    B = blend_b * B_m + (1.0 - blend_b) * B_seed
    E = blend_e * E_m + (1.0 - blend_e) * E_seed
    B = np.clip(B, (48.0 - 95.0) / 32.0, (172.0 - 95.0) / 32.0)
    return np.stack([P, B, E], axis=1)


def make_cardio(K, self_stay=0.28, neighbor_w=0.54):
    cardio = np.zeros((4, K, K), dtype=np.float64)
    for p in range(4):
        for i in range(K):
            row = np.full(K, (1.0 - self_stay - neighbor_w) / max(K - 3, 1))
            row[i] = self_stay
            row[(i + 1 + (p % 2)) % K] += neighbor_w * 0.65
            row[(i - 1) % K] += neighbor_w * 0.35
            row = np.maximum(row, 1e-4)
            row /= row.sum()
            cardio[p, i] = row
    return cardio


def build_deployment(ref_diff: ReferenceDiffusion, chs, tgt, cfg):
    rng = np.random.default_rng(cfg["seed"])
    K = cfg["K"]
    B = cfg["B"]
    T = cfg["T"]
    R = cfg["R"]
    G = cfg["G"]
    D = cfg["D"]
    H = cfg["H"]
    C = len(chs)

    full = make_clinical_atlas(
        ref_diff, rng, K=K,
        blend_e=cfg.get("blend_e", 0.55),
        blend_p=cfg.get("blend_p", 0.72),
        blend_b=cfg.get("blend_b", 0.78),
    )
    for m_idx, key in [(0, "scale_P"), (1, "scale_B"), (2, "scale_E")]:
        if key in cfg:
            mu = full[:, m_idx].mean(0, keepdims=True)
            full[:, m_idx] = mu + cfg[key] * (full[:, m_idx] - mu)
            if m_idx == 1:
                full[:, 1] = np.clip(full[:, 1], (48.0 - 95.0) / 32.0, (172.0 - 95.0) / 32.0)

    gap = np.zeros(64, dtype=bool)
    is_rest = tgt in chs
    if is_rest:
        g0, g1 = cfg["gap_range"]
        gap[g0:g1] = True

    atlas = full[:, chs, :].copy()
    if is_rest:
        atlas[:, chs.index(tgt), gap] = 0.0

    probes = rng.standard_normal((R, 64)).astype(np.float32)

    prior = np.array([0.36, 0.34, 0.30][:G], dtype=np.float64)
    prior /= prior.sum()
    init = rng.dirichlet(np.full(K, 3.0))
    cardio = make_cardio(K, self_stay=cfg.get("self_stay", 0.28), neighbor_w=cfg.get("neighbor_w", 0.54))

    entry = np.array([0.46, 0.24, 0.18, 0.12][:D], dtype=np.float64)
    entry /= entry.sum()
    hazard = np.zeros((4, D, H), dtype=np.float64)
    for p in range(4):
        for d in range(D):
            if d == 0:
                h_row = np.linspace(0.06, 0.65, H) * (0.90 + 0.07 * p)
            elif d == D - 1:
                h_row = np.linspace(0.08, 0.90, H)
            else:
                h_row = np.linspace(0.10, 0.78, H) * (0.95 + 0.05 * d)
            h_row = np.clip(h_row, 0.03, 0.95)
            h_row[-1] = 1.0
            hazard[p, d] = h_row

    change = np.zeros((4, D, D), dtype=np.float64)
    for p in range(4):
        for d in range(D):
            v = rng.uniform(0.25, 1.0, size=D)
            v[d] = 0.0
            if d > 0:
                v[0] *= 1.6
            change[p, d] = v / v.sum()

    gain = np.ones((G, D, C), dtype=np.float64)
    delay = np.zeros((G, D, C), dtype=np.int64)
    preset_gains = np.linspace(0.75, 1.27, G) if G > 1 else [1.0]
    preset_delays = [-2, 0, 2][:G] if G == 3 else ([-2, 2] if G == 2 else [0])
    for g in range(G):
        for d in range(D):
            for c in range(C):
                if d == 0:
                    dg, dd = 1.0, 0
                elif d == D - 1:
                    dg, dd = cfg.get("drop_gain", 0.22), (1 if c % 2 == 0 else -1)
                else:
                    if C >= 2 and (d - 1) % C == c:
                        dg, dd = cfg.get("asym_gain", 0.28), (2 if d % 2 == 1 else -2)
                    else:
                        dg, dd = 0.84 - 0.10 * d, 0
                gain[g, d, c] = preset_gains[g] * dg * (1.0 + 0.07 * (c - 0.5 * (C - 1)) * (g - 0.5 * (G - 1)))
                delay[g, d, c] = int(np.clip(preset_delays[g] * (1 if c % 2 == 0 else -1) + dd, -4, 4))

    tap_hi = cfg.get("tap_hi", 0.48)
    tap = np.zeros((4, D), dtype=np.float64)
    for p in range(4):
        for d in range(D):
            tap[p, d] = np.clip(tap_hi * (0.55 + 0.15 * d + 0.06 * p), 0.14, 0.62)

    index = np.zeros((4, C, 16), dtype=np.int64)
    for p in range(4):
        for c in range(C):
            base_idx = np.linspace(2 + p, 58 - (3 - p), 16).round().astype(np.int64)
            shift = ((c * 3 + p * 2) % 5) - 2
            index[p, c] = np.clip(base_idx + shift, 0, 62)

    burstprob = np.zeros((4, D), dtype=np.float64)
    for p in range(4):
        for d in range(D):
            bp = 0.06 + 0.17 * d + 0.03 * p
            if d == D - 1:
                bp = cfg.get("burst_hi", 0.60)
            burstprob[p, d] = np.clip(bp, 0.02, 0.80)

    cov = build_cov(
        C, cfg["sigma0"], cfg["sigma1"],
        corr_within=cfg.get("corr_w", 0.52),
        corr_cross=cfg.get("corr_c", 0.66),
    )

    pkt = dict(
        target=int(tgt),
        channels=np.array(chs, dtype=np.int64),
        atlas=atlas,
        gap=gap,
        probe=probes,
        prior=prior,
        init=init,
        cardio=cardio,
        entry=entry,
        hazard=hazard,
        change=change,
        gain=gain,
        delay=delay,
        tap=tap,
        index=index,
        burstprob=burstprob,
        cov=cov,
    )
    y_obs, z_true = simulate_episodes(rng, pkt, B, T)
    pkt["y"] = y_obs
    y_tgt = full[z_true, tgt, :]
    return pkt, z_true, y_tgt


def build_mechanistic_probes():
    """Six independent boundary & mechanistic isolation probes strictly obeying CONTRACT.md."""
    probes_out = []
    n = np.arange(64, dtype=np.float64)

    # 1. Minimal dimensions & T=1 zero-tap boundary
    rng = np.random.default_rng(801)
    a1 = np.stack([
        -0.6 + 1.2 * np.exp(-((n - 28.0) / 5.0) ** 2),
        -0.6 + 1.2 * np.exp(-((n - 36.0) / 5.0) ** 2),
    ])[:, None, :]
    p1 = dict(
        target=2, channels=np.array([0], dtype=np.int64), atlas=a1,
        gap=np.zeros(64, dtype=bool), probe=rng.standard_normal((1, 64)).astype(np.float32),
        prior=np.array([1.0]), init=np.array([0.5, 0.5]),
        cardio=np.tile(np.eye(2), (4, 1, 1)), entry=np.array([0.6, 0.4]),
        hazard=np.ones((4, 2, 1)), change=np.tile([[0., 1.], [1., 0.]], (4, 1, 1)),
        gain=np.array([[[1.0], [0.8]]]), delay=np.zeros((1, 2, 1), dtype=np.int64),
        tap=np.full((4, 2), 0.75),
        index=np.tile(np.arange(0, 64, 4, dtype=np.int64), (4, 1, 1)),
        burstprob=np.full((4, 2), 0.05),
        cov=np.stack([np.tile(np.eye(16) * 0.02 ** 2, (4, 1, 1)),
                      np.tile(np.eye(16) * 0.05 ** 2, (4, 1, 1))], axis=1),
    )
    p1["y"], z1 = simulate_episodes(rng, p1, B=32, T=1)
    probes_out.append(("edge_single_beat_minimal", p1, z1, 0, 0.95))

    # 2. Backward smoothing required: t=0 blinded (gain=0), t=1 crisp observation + crisp permutation cardio
    rng = np.random.default_rng(802)
    a2 = np.stack([-0.6 + 1.1 * np.exp(-((n - (24 + 5 * k)) / 4.5) ** 2) for k in range(4)])[:, None, :]
    perm = np.array([[0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.], [1., 0., 0., 0.]])
    cardio2 = np.tile(0.992 * perm + 0.008 * np.full((4, 4), 0.25), (4, 1, 1))
    haz2 = np.zeros((4, 2, 2))
    haz2[:, 0, 0] = 1.0; haz2[:, 0, 1] = 1.0  # leaves blind d=0 immediately at t=1
    haz2[:, 1, 0] = 0.0; haz2[:, 1, 1] = 1.0  # stays clean in d=1 at t=1 and t=2
    p2 = dict(
        target=2, channels=np.array([0], dtype=np.int64), atlas=a2,
        gap=np.zeros(64, dtype=bool), probe=rng.standard_normal((2, 64)).astype(np.float32),
        prior=np.array([1.0]), init=np.full(4, 0.25), cardio=cardio2,
        entry=np.array([1.0, 0.0]), hazard=haz2,
        change=np.tile([[0., 1.], [1., 0.]], (4, 1, 1)),
        gain=np.array([[[0.0], [1.0]]]), delay=np.zeros((1, 2, 1), dtype=np.int64),
        tap=np.zeros((4, 2)),
        index=np.tile(np.arange(0, 64, 4, dtype=np.int64), (4, 1, 1)),
        burstprob=np.zeros((4, 2)),
        cov=np.stack([np.tile(np.eye(16) * 0.04 ** 2, (4, 1, 1)),
                      np.tile(np.eye(16) * 0.10 ** 2, (4, 1, 1))], axis=1),
    )
    p2["y"], z2 = simulate_episodes(rng, p2, B=48, T=3)
    probes_out.append(("probe_backward_smoothing", p2, z2, 0, 0.85))

    # 3. Episode-fixed preset coupling: (g=0,k=0)==(g=1,k=1) at t=0, disambiguated by t=1..3
    rng = np.random.default_rng(803)
    base_sig = -0.5 + 1.0 * np.exp(-((n - 30.0) / 5.0) ** 2)
    a3 = np.stack([base_sig, 0.5 * base_sig, -0.5 + 1.3 * np.exp(-((n - 42.0) / 4.0) ** 2)])[:, None, :]
    c3 = np.zeros((4, 3, 3))
    c3[:, :, 2] = 0.98; c3[:, :, 0] = 0.01; c3[:, :, 1] = 0.01
    p3 = dict(
        target=2, channels=np.array([0], dtype=np.int64), atlas=a3,
        gap=np.zeros(64, dtype=bool), probe=rng.standard_normal((2, 64)).astype(np.float32),
        prior=np.array([0.5, 0.5]), init=np.array([0.5, 0.5, 0.0]), cardio=c3,
        entry=np.array([1.0, 0.0]), hazard=np.ones((4, 2, 1)),
        change=np.tile([[0., 1.], [1., 0.]], (4, 1, 1)),
        gain=np.array([[[0.5], [0.5]], [[1.0], [1.0]]]),
        delay=np.zeros((2, 2, 1), dtype=np.int64),
        tap=np.zeros((4, 2)),
        index=np.tile(np.arange(0, 64, 4, dtype=np.int64), (4, 1, 1)),
        burstprob=np.zeros((4, 2)),
        cov=np.stack([np.tile(np.eye(16) * 0.03 ** 2, (4, 1, 1)),
                      np.tile(np.eye(16) * 0.06 ** 2, (4, 1, 1))], axis=1),
    )
    p3["y"], z3 = simulate_episodes(rng, p3, B=48, T=4)
    probes_out.append(("probe_episode_preset_coupling", p3, z3, 0, 0.92))

    # 4. Raw-buffer tap carryover + boundary zero-padded integer delays (+5 / -5)
    rng = np.random.default_rng(804)
    a4 = np.stack([
        np.exp(-((n - 4.0) / 2.0) ** 2) + 0.8 * np.exp(-((n - 58.0) / 2.5) ** 2),
        np.exp(-((n - 4.0) / 2.0) ** 2) - 0.8 * np.exp(-((n - 58.0) / 2.5) ** 2),
        -0.5 * np.exp(-((n - 4.0) / 2.0) ** 2) + 0.8 * np.exp(-((n - 58.0) / 2.5) ** 2),
    ])[:, None, :]
    p4 = dict(
        target=2, channels=np.array([0], dtype=np.int64), atlas=a4,
        gap=np.zeros(64, dtype=bool), probe=rng.standard_normal((2, 64)).astype(np.float32),
        prior=np.array([0.5, 0.5]), init=np.full(3, 1.0 / 3.0),
        cardio=np.full((4, 3, 3), 1.0 / 3.0),
        entry=np.array([0.5, 0.5]), hazard=np.ones((4, 2, 1)),
        change=np.tile([[0., 1.], [1., 0.]], (4, 1, 1)),
        gain=np.ones((2, 2, 1)),
        delay=np.array([[[5], [-5]], [[-5], [5]]], dtype=np.int64),
        tap=np.full((4, 2), 0.72),
        index=np.tile(np.array([0, 1, 2, 3, 4, 5, 6, 7, 54, 55, 56, 57, 58, 59, 60, 62], dtype=np.int64), (4, 1, 1)),
        burstprob=np.zeros((4, 2)),
        cov=np.stack([np.tile(np.eye(16) * 0.03 ** 2, (4, 1, 1)),
                      np.tile(np.eye(16) * 0.08 ** 2, (4, 1, 1))], axis=1),
    )
    p4["y"], z4 = simulate_episodes(rng, p4, B=48, T=4)
    probes_out.append(("probe_tap_and_delay_padding", p4, z4, None, 0.92))

    # 5. Semi-Markov age-dependent hazard: deterministic 4-beat dwell before switch to attenuated mode at t=4
    rng = np.random.default_rng(805)
    w_base = -0.4 + 1.0 * np.exp(-((n - 30.0) / 5.5) ** 2)
    a5 = np.stack([w_base, 0.45 * w_base])[:, None, :]
    haz5 = np.zeros((4, 2, 4))
    haz5[:, 0, :3] = 0.0; haz5[:, 0, 3] = 1.0
    haz5[:, 1, :3] = 0.0; haz5[:, 1, 3] = 1.0
    p5 = dict(
        target=2, channels=np.array([0], dtype=np.int64), atlas=a5,
        gap=np.zeros(64, dtype=bool), probe=rng.standard_normal((2, 64)).astype(np.float32),
        prior=np.array([1.0]), init=np.array([0.5, 0.5]),
        cardio=np.full((4, 2, 2), 0.5),
        entry=np.array([1.0, 0.0]), hazard=haz5,
        change=np.tile([[0., 1.], [1., 0.]], (4, 1, 1)),
        gain=np.array([[[1.0], [0.45]]]), delay=np.zeros((1, 2, 1), dtype=np.int64),
        tap=np.zeros((4, 2)),
        index=np.tile(np.arange(0, 64, 4, dtype=np.int64), (4, 1, 1)),
        burstprob=np.zeros((4, 2)),
        cov=np.stack([np.tile(np.eye(16) * 0.03 ** 2, (4, 1, 1)),
                      np.tile(np.eye(16) * 0.06 ** 2, (4, 1, 1))], axis=1),
    )
    p5["y"], z5 = simulate_episodes(rng, p5, B=48, T=6)
    probes_out.append(("probe_semimarkov_age_hazard", p5, z5, 4, 0.95))

    # 6. Full cross-lead covariance: strong common-mode noise (rho=0.985), signal in differential mode
    rng = np.random.default_rng(806)
    s_cm = -0.5 + 1.0 * np.exp(-((n - 30.0) / 5.0) ** 2)
    s_df = 0.25 * np.exp(-((n - 26.0) / 4.0) ** 2)
    a6 = np.stack([
        np.stack([s_cm + s_df, s_cm - s_df]),
        np.stack([s_cm - s_df, s_cm + s_df]),
    ])
    eye16 = np.eye(16)
    blk = np.block([[eye16, 0.985 * eye16], [0.985 * eye16, eye16]]) * (0.60 ** 2)
    p6 = dict(
        target=1, channels=np.array([0, 2], dtype=np.int64), atlas=a6,
        gap=np.zeros(64, dtype=bool), probe=rng.standard_normal((2, 64)).astype(np.float32),
        prior=np.array([1.0]), init=np.array([0.5, 0.5]),
        cardio=np.full((4, 2, 2), 0.5),
        entry=np.array([1.0, 0.0]), hazard=np.ones((4, 2, 1)),
        change=np.tile([[0., 1.], [1., 0.]], (4, 1, 1)),
        gain=np.ones((1, 2, 2)), delay=np.zeros((1, 2, 2), dtype=np.int64),
        tap=np.zeros((4, 2)),
        index=np.tile(np.arange(0, 64, 4, dtype=np.int64), (4, 2, 1)),
        burstprob=np.zeros((4, 2)),
        cov=np.stack([np.tile(blk, (4, 1, 1)), np.tile(blk * 2.0, (4, 1, 1))], axis=1),
    )
    p6["y"], z6 = simulate_episodes(rng, p6, B=48, T=3)
    probes_out.append(("probe_cross_lead_covariance", p6, z6, None, 0.95))

    return probes_out


def score_deployment(mass, paths, atlas, channels, target, gap, z_true, y_target_true):
    """Exact CONTRACT.md float64 scoring."""
    B, T, K = mass.shape
    w = mass.astype(np.float64).reshape(B * T, K)
    w = w / np.sum(w, axis=1, keepdims=True)
    z = z_true.reshape(B * T)
    X = atlas.astype(np.float64)
    F = paths[:, :, 6, :].astype(np.float64).copy()
    avail = [int(c) for c in channels]
    if int(target) in avail:
        ci = avail.index(int(target))
        F[:, :, ~gap] = X[:, ci][:, None, ~gap]

    def err(A):
        M = np.tensordot(w, A, axes=([1], [0]))
        diff = M - A[z]
        return float(np.sqrt(np.mean(diff * diff)))

    lead = err(X)
    slope = err(X[:, :, 1:] - X[:, :, :-1])
    paired = err(F)

    MF = np.tensordot(w, F, axes=([1], [0]))
    MF_mean = np.mean(MF, axis=1)
    Y = y_target_true.astype(np.float64).reshape(B * T, 64)
    tgt = float(np.sqrt(np.mean((MF_mean - Y) ** 2)))

    d_mat = np.sqrt(np.mean((F[:, None, :, :] - F[None, :, :, :]) ** 2, axis=(2, 3)))
    term1 = np.sum(w * d_mat[:, z].T, axis=1)
    term2 = 0.5 * np.sum((w @ d_mat) * w, axis=1)
    energy = float(np.mean(term1 - term2))
    return (lead, slope, paired, tgt, energy), F
