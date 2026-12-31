from __future__ import annotations

from typing import Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianInferenceLayer(nn.Module):
    """Diagonal Gaussian inference with either static or content-aware transition."""

    def __init__(
        self,
        d_model: int,
        *,
        transition: Literal["identity", "content_aware"] = "identity",
        num_transition_components: int = 16,
        transition_hidden: Optional[int] = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.transition = str(transition)
        self.num_transition_components = int(num_transition_components)
        self.eps = float(eps)

        self.obs_log_precision = nn.Sequential(nn.LayerNorm(self.d_model), nn.Linear(self.d_model, self.d_model))
        # Start with high observation precision so inference behaves close to identity initially.
        obs_last = self.obs_log_precision[-1]
        if isinstance(obs_last, nn.Linear):
            nn.init.zeros_(obs_last.weight)
            nn.init.constant_(obs_last.bias, 4.0)

        self.prior_mean = nn.Parameter(torch.zeros(self.d_model))
        self.prior_log_precision = nn.Parameter(torch.full((self.d_model,), -4.0))

        self.transition_bank: Optional[nn.Parameter] = None
        self.transition_diag_logits: Optional[nn.Parameter] = None
        self.filter_generator: Optional[nn.Module] = None
        if self.transition == "content_aware":
            if self.num_transition_components <= 0:
                raise ValueError("num_transition_components must be > 0 for content_aware transition.")
            bank = torch.eye(self.d_model).unsqueeze(0).repeat(self.num_transition_components, 1, 1)
            self.transition_bank = nn.Parameter(bank)
            self.transition_diag_logits = nn.Parameter(torch.zeros(self.num_transition_components, self.d_model))

            hidden_dim = int(transition_hidden or self.d_model * 2)
            self.filter_generator = nn.Sequential(
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, self.num_transition_components),
            )
            fg_last = self.filter_generator[-1]
            if isinstance(fg_last, nn.Linear):
                nn.init.zeros_(fg_last.weight)
                nn.init.zeros_(fg_last.bias)
        elif self.transition != "identity":
            raise ValueError(f"Unsupported transition={self.transition!r}")

    def _predict(self, mean_prev: torch.Tensor, log_precision_prev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.transition == "identity":
            return mean_prev, log_precision_prev
        if self.transition_bank is None or self.transition_diag_logits is None or self.filter_generator is None:
            raise RuntimeError("content_aware transition is not initialized correctly.")

        weights = torch.softmax(self.filter_generator(mean_prev), dim=-1)  # (B,N)
        transition = torch.einsum("bn,nij->bij", weights, self.transition_bank)  # (B,D,D)
        mean_pred = torch.einsum("bij,bj->bi", transition, mean_prev)  # (B,D)

        diag_scale_bank = F.softplus(self.transition_diag_logits) + 1e-3  # (N,D), positive
        diag_scale = torch.einsum("bn,nd->bd", weights, diag_scale_bank).clamp_min(self.eps)  # (B,D)
        log_precision_pred = log_precision_prev + torch.log(diag_scale)
        return mean_pred, log_precision_pred

    def forward(
        self,
        z_seq: torch.Tensor,
        *,
        remove_mean: Optional[torch.Tensor] = None,
        remove_log_precision: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if z_seq.dim() != 3:
            raise ValueError(f"GaussianInferenceLayer expects z_seq (B,S,D), got {tuple(z_seq.shape)}")
        if z_seq.size(-1) != self.d_model:
            raise ValueError(f"Expected z_seq last dim {self.d_model}, got {z_seq.size(-1)}")
        if remove_mean is not None and remove_mean.shape != z_seq.shape:
            raise ValueError(f"remove_mean shape mismatch: expected {tuple(z_seq.shape)}, got {tuple(remove_mean.shape)}")
        if remove_log_precision is not None and remove_log_precision.shape != z_seq.shape:
            raise ValueError(
                "remove_log_precision shape mismatch: "
                f"expected {tuple(z_seq.shape)}, got {tuple(remove_log_precision.shape)}"
            )

        bsz, steps, _ = z_seq.shape
        device_type = "cuda" if z_seq.is_cuda else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            z = z_seq.float()
            obs_log_precision = self.sensor_precision if hasattr(self, "sensor_precision") else self.obs_log_precision(z).float()  # (B,S,D)
            z_obs = z if remove_mean is None else z - remove_mean.float()

            if remove_log_precision is not None:
                obs_precision = torch.exp(obs_log_precision)
                remove_precision = torch.exp(remove_log_precision.float()).clamp_min(self.eps)
                # Harmonic-mean fusion for counterpart uncertainty.
                obs_precision = (obs_precision * remove_precision) / (obs_precision + remove_precision + self.eps)
                obs_log_precision = torch.log(obs_precision + self.eps)

            mean_prev = self.initial if hasattr(self, "initial") else self.prior_mean.float().unsqueeze(0).expand(bsz, -1)
            log_precision_prev = self.prior_log_precision.float().unsqueeze(0).expand(bsz, -1)

            post_means = []
            post_logs = []
            pred_means = []
            pred_logs = []

            for t in range(steps):
                mean_pred, log_precision_pred = self._predict(mean_prev, log_precision_prev)  # (B,D), (B,D)
                pred_means.append(mean_pred.unsqueeze(1))
                pred_logs.append(log_precision_pred.unsqueeze(1))

                gate_logits = torch.stack([obs_log_precision[:, t, :], log_precision_pred], dim=-1)  # (B,D,2)
                gains = torch.softmax(gate_logits, dim=-1)
                gain_obs = gains[..., 0]
                gain_prev = gains[..., 1]

                mean_post = gain_obs * z_obs[:, t, :] + gain_prev * mean_pred
                log_precision_post = torch.logsumexp(gate_logits, dim=-1)

                post_means.append(mean_post.unsqueeze(1))
                post_logs.append(log_precision_post.unsqueeze(1))
                mean_prev = mean_post
                log_precision_prev = log_precision_post

            posterior_mean = torch.cat(post_means, dim=1)
            posterior_log_precision = torch.cat(post_logs, dim=1)
            predict_mean = torch.cat(pred_means, dim=1)
            predict_log_precision = torch.cat(pred_logs, dim=1)

        return {
            "posterior_mean": posterior_mean.to(dtype=z_seq.dtype),
            "posterior_log_precision": posterior_log_precision.to(dtype=z_seq.dtype),
            "predict_mean": predict_mean.to(dtype=z_seq.dtype),
            "predict_log_precision": predict_log_precision.to(dtype=z_seq.dtype),
            "obs_log_precision": obs_log_precision.to(dtype=z_seq.dtype),
        }


class GaussianBranchDisentangler(nn.Module):
    """Four-layer Gaussian disentangler: static -> dynamic -> static -> dynamic."""

    def __init__(
        self,
        d_model: int,
        *,
        num_transition_components: int = 16,
        transition_hidden: Optional[int] = None,
        remove_gate_init: float = -2.0,
    ) -> None:
        super().__init__()
        self.window_norm = nn.Identity()
        self.layer1_static = GaussianInferenceLayer(d_model, transition="identity")
        self.layer2_dynamic = GaussianInferenceLayer(
            d_model,
            transition="content_aware",
            num_transition_components=num_transition_components,
            transition_hidden=transition_hidden,
        )
        self.layer3_static = GaussianInferenceLayer(d_model, transition="identity")
        self.layer4_dynamic = GaussianInferenceLayer(
            d_model,
            transition="content_aware",
            num_transition_components=num_transition_components,
            transition_hidden=transition_hidden,
        )
        self.remove_gate_12_logit = nn.Parameter(torch.tensor(float(remove_gate_init)))
        self.remove_gate_23_logit = nn.Parameter(torch.tensor(float(remove_gate_init)))
        self.remove_gate_34_logit = nn.Parameter(torch.tensor(float(remove_gate_init)))

    def forward(self, feats: torch.Tensor) -> Dict[str, torch.Tensor]:
        if feats.dim() != 4:
            raise ValueError(f"GaussianBranchDisentangler expects feats (B,C,S,D), got {tuple(feats.shape)}")
        mixed_windows = feats.mean(dim=1)  # (B,S,D)
        z_seq = self.window_norm(mixed_windows)

        layer1 = self.layer1_static(z_seq)

        gate12 = torch.sigmoid(self.remove_gate_12_logit)
        log_gate12 = torch.log(gate12.clamp_min(1e-6))
        layer2 = self.layer2_dynamic(
            z_seq,
            remove_mean=gate12 * layer1["predict_mean"],
            remove_log_precision=layer1["predict_log_precision"] + log_gate12,
        )

        gate23 = torch.sigmoid(self.remove_gate_23_logit)
        log_gate23 = torch.log(gate23.clamp_min(1e-6))
        layer3 = self.layer3_static(
            z_seq,
            remove_mean=gate23 * layer2["predict_mean"],
            remove_log_precision=layer2["predict_log_precision"] + log_gate23,
        )

        gate34 = torch.sigmoid(self.remove_gate_34_logit)
        log_gate34 = torch.log(gate34.clamp_min(1e-6))
        layer4 = self.layer4_dynamic(
            z_seq,
            remove_mean=gate34 * layer3["predict_mean"],
            remove_log_precision=layer3["predict_log_precision"] + log_gate34,
        )

        dynamic_windows = layer4["posterior_mean"]
        static_windows = layer3["posterior_mean"]

        return {
            "mixed_windows": mixed_windows,
            "dynamic_windows": dynamic_windows,
            "static_windows": static_windows,
            "layer1_mean": layer1["posterior_mean"],
            "layer2_mean": layer2["posterior_mean"],
            "layer3_mean": layer3["posterior_mean"],
            "layer4_mean": layer4["posterior_mean"],
            "remove_gate_12": gate12.to(dtype=feats.dtype),
            "remove_gate_23": gate23.to(dtype=feats.dtype),
            "remove_gate_34": gate34.to(dtype=feats.dtype),
        }


    @torch.no_grad()
    def decode(self, grid, prior, logp):
        """Fixed deployment path, CPU float32."""
        for layer in (self.layer1_static, self.layer3_static):
            layer.initial = prior
            layer.prior_log_precision.fill_(8.0)
            layer.sensor_precision = logp
        for layer in (self.layer2_dynamic, self.layer4_dynamic):
            layer.sensor_precision = logp
            layer.transition_bank[0].mul_(0.9)
            layer.transition_diag_logits[0].fill_(-2.6)
            layer.transition_diag_logits[1].fill_(-1.65)
            # Larger excursions are more persistent.
            gate = layer.filter_generator
            gate[0] = nn.Identity()
            gate[1].weight.copy_(torch.cat([torch.eye(6), -torch.eye(6)]))
            gate[1].bias.zero_()
            gate[-1].weight[1].fill_(1.5)
            gate[-1].bias[1].fill_(-1.0)
        result = self(grid)
        s = result["static_windows"].mean(1)
        c = result["dynamic_windows"] * torch.exp(-0.5 * s[:, None])
        return c, s

    # BEGIN EDITABLE
    @staticmethod
    def prepare(eeg, maps, calibration):
        return _strong_competent_prepare(eeg, maps, calibration)


import numpy as np

_REF_RMS = np.array([8.0, 8.0, 8.0, 5.0, 5.0, 5.0], dtype=np.float64)

_ADJ_EDGES = []
for _r in range(4):
    for _c in range(4):
        _u = 4 * _r + _c
        if _c + 1 < 4:
            _ADJ_EDGES.append((_u, _u + 1))
        if _r + 1 < 4:
            _ADJ_EDGES.append((_u, _u + 4))


def _build_all_bases():
    j = np.arange(200, dtype=np.float64)

    def bb(freqs):
        out = np.empty((2 * len(freqs), 200), dtype=np.float64)
        for i, k in enumerate(freqs):
            a = 2.0 * np.pi * k * j / 200.0
            out[2 * i] = np.cos(a)
            out[2 * i + 1] = np.sin(a)
        return out

    B_lo = bb((8, 9, 10, 11, 12))
    B_hi = bb((18, 19, 20, 21, 22))
    V_pi = bb((31, 37, 43, 49))
    # Out-of-band noise estimation frequencies (clean of 8..12, 18..22, 31,37,43,49)
    B_noise = bb((55, 59, 63, 67, 71, 75, 79, 83))

    W = np.array([[1.0]])
    for _ in range(3):
        W = np.block([[W, W], [W, -W]])

    # 8 orthogonal pilot templates (rows 0..4 used, rows 5..7 unused -> fault residual!)
    scale = 2.25 * np.sqrt(2.0 / 8.0)
    T_had = scale * (W @ V_pi)  # (8, 200), each row has squared norm 1012.5
    elec_code = np.array([(divmod(e, 4)[0] + 2 * divmod(e, 4)[1]) % 5 for e in range(16)], dtype=np.int64)
    return B_lo, B_hi, B_noise, T_had, elec_code


_B_LO, _B_HI, _B_NOISE, _T_HAD, _ELEC_CODE = _build_all_bases()
_P_NORM2 = float(np.sum(_T_HAD[0] ** 2))  # 1012.5


def _estimate_pilot_L_g_faults(Y):
    """Estimate replacement faults, piecewise-constant L (with change-point w_b in 4..12), and g[w, e]."""
    # Y: (16, 16, 200) -> (W, E, T)
    # Project onto all 8 Hadamard pilot templates: proj (W, E, 8)
    proj = np.einsum("wet,ht->weh", Y, _T_HAD) / _P_NORM2
    # Out-of-band noise RMS per (w, e):
    oob = np.einsum("wet,kt->wek", Y, _B_NOISE) / 100.0  # 16 coeffs
    oob_rms = np.sqrt(0.5 * np.sum(oob ** 2, axis=-1))  # white noise ~ sigma_E * sqrt(16/200) ~ 0.5 uV
    med_oob = float(np.median(oob_rms))
    sigma_e_est = float(np.clip(med_oob / np.sqrt(16.0 / 200.0), 1.3, 2.5))

    # Unused Hadamard rows 5, 6, 7 should be near zero for valid rows.
    unused_err = np.sqrt(np.mean(proj[:, :, 5:] ** 2, axis=-1))
    own_proj = proj[:, np.arange(16), _ELEC_CODE]  # (W, 16)

    # Replacement fault detection: either erased pilot (own_proj < 0.14) OR high unused pilot / broadband energy
    fault = (own_proj < 0.14) | (own_proj > 3.4) | (oob_rms > max(2.2, 4.5 * med_oob)) | (unused_err > 0.25)

    # Estimate pairwise bridge h_uv on a window slice
    def fit_segment_L(w_slice):
        w_idx = np.arange(w_slice.start, w_slice.stop)
        edge_scores = []
        for u, v in _ADJ_EDGES:
            cu, cv = int(_ELEC_CODE[u]), int(_ELEC_CODE[v])
            valid_u = ~fault[w_idx, u]
            valid_v = ~fault[w_idx, v]
            # Ratio proj[w, u, cv] / (proj[w, u, cu] + proj[w, u, cv]) estimates h
            hs = []
            if valid_u.any():
                pu_self = proj[w_idx[valid_u], u, cu]
                pu_nbr = proj[w_idx[valid_u], u, cv]
                denom = pu_self + pu_nbr
                ok = denom > 0.2
                if ok.any():
                    hs.append(pu_nbr[ok] / denom[ok])
            if valid_v.any():
                pv_self = proj[w_idx[valid_v], v, cv]
                pv_nbr = proj[w_idx[valid_v], v, cu]
                denom = pv_self + pv_nbr
                ok = denom > 0.2
                if ok.any():
                    hs.append(pv_nbr[ok] / denom[ok])
            if not hs:
                continue
            h_est = float(np.median(np.concatenate(hs)))
            if h_est > 0.085:
                edge_scores.append((h_est, u, v))
        # Greedy disjoint matching sorted by estimated bridge strength
        edge_scores.sort(reverse=True)
        used = set()
        pairs = []
        L = np.eye(16, dtype=np.float64)
        for h_est, u, v in edge_scores:
            if u in used or v in used or len(pairs) >= 6:
                continue
            h_c = float(np.clip(h_est, 0.12, 0.37))
            pairs.append((u, v, h_c))
            used.add(u)
            used.add(v)
            L[u, u] = 1.0 - h_c
            L[v, v] = 1.0 - h_c
            L[u, v] = h_c
            L[v, u] = h_c
        return L, pairs

    def seg_loss(w_slice, L):
        w_idx = np.arange(w_slice.start, w_slice.stop)
        # Expected pilot ratios: for each electrode e, total gain g_e = sum over self+neighbor codes
        loss = 0.0
        for e in range(16):
            valid = ~fault[w_idx, e]
            if not valid.any():
                continue
            ce = int(_ELEC_CODE[e])
            # Find if e is bridged
            nbrs = [j for j in range(16) if j != e and L[e, j] > 0]
            if nbrs:
                nb = nbrs[0]
                cn = int(_ELEC_CODE[nb])
                h = L[e, nb]
                p_self = proj[w_idx[valid], e, ce]
                p_nbr = proj[w_idx[valid], e, cn]
                g_e = p_self + p_nbr
                loss += float(np.sum((p_self - g_e * (1.0 - h)) ** 2 + (p_nbr - g_e * h) ** 2))
                for c_other in range(5):
                    if c_other != ce and c_other != cn:
                        loss += float(np.sum(proj[w_idx[valid], e, c_other] ** 2))
            else:
                for c_other in range(5):
                    if c_other != ce:
                        loss += float(np.sum(proj[w_idx[valid], e, c_other] ** 2))
        return loss

    best_loss = float("inf")
    best_wb = 8
    best_L0 = np.eye(16)
    best_L1 = np.eye(16)
    for wb in range(4, 13):
        L0, _ = fit_segment_L(slice(0, wb))
        L1, _ = fit_segment_L(slice(wb, 16))
        tot = seg_loss(slice(0, wb), L0) + seg_loss(slice(wb, 16), L1)
        if tot < best_loss:
            best_loss = tot
            best_wb = wb
            best_L0 = L0
            best_L1 = L1

    # Estimate electrode gains g[w, e] using pair-sum conservation:
    # proj[w, e, ce] + (proj[w, e, cn] if bridged else 0) = g[w, e].
    g_est = np.ones((16, 16), dtype=np.float64)
    for w in range(16):
        Lw = best_L0 if w < best_wb else best_L1
        for e in range(16):
            ce = int(_ELEC_CODE[e])
            nbrs = [j for j in range(16) if j != e and Lw[e, j] > 0]
            val = proj[w, e, ce] + (proj[w, e, int(_ELEC_CODE[nbrs[0]])] if nbrs else 0.0)
            g_est[w, e] = np.clip(val, np.exp(-1.05), np.exp(1.05))
    return fault, best_wb, best_L0, best_L1, g_est, sigma_e_est


def _extract_competent_features(eeg, maps):
    """Strong classical pipeline:
    - Exact pilot fault detection + piecewise L (w_bridge in 4..12) + g tracking
    - Forward-model WLS with IRLS burst-U rejection & common-mode q projection
    - Single trial-constant OLS H estimation (misses posture change-point & walk!)
    - Noise-variance power debiasing
    - Simple per-window cortical cross-band median tilt heuristic (fooled by single-band/unilateral responses!)
    """
    B, W, E, T = eeg.shape
    Z_out = np.zeros((B, W, 6), dtype=np.float64)
    var_out = np.full((B, W, 6), 0.02, dtype=np.float64)
    ones = np.ones((16, 1), dtype=np.float64)

    for b in range(B):
        Y = eeg[b].astype(np.float64)
        M = maps[b].astype(np.float64)
        fault, wb, L0, L1, g_est, sigma_e = _estimate_pilot_L_g_faults(Y)

        Y_lo = np.einsum("wet,kt->wek", Y, _B_LO) / 100.0  # (16, 16, 10)
        Y_hi = np.einsum("wet,kt->wek", Y, _B_HI) / 100.0

        # Step 1: Unmix nominal 5 sources per window with IRLS for isolated burst U.
        X_lo = np.zeros((16, 5, 10), dtype=np.float64)
        X_hi = np.zeros((16, 5, 10), dtype=np.float64)
        noise_var_c = np.zeros((16, 3), dtype=np.float64)
        valid_w = np.ones(16, dtype=bool)

        for w in range(16):
            clean = ~fault[w]
            if int(clean.sum()) < 7:
                valid_w[w] = False
                clean = np.ones(16, dtype=bool)
            Lw = L0 if w < wb else L1
            A_full = np.hstack([g_est[w, :, None] * (Lw @ M), ones])  # (16, 6)
            idx = np.flatnonzero(clean)
            Aw = A_full[idx]
            # Stack lo & hi (n_clean, 20) for joint single-electrode burst U detection
            Yw_both = np.concatenate([Y_lo[w, idx], Y_hi[w, idx]], axis=1)  # (n_clean, 20)
            # Initial OLS + drop at most 1 worst outlier electrode (isolated burst U!)
            sol, _, _, _ = np.linalg.lstsq(Aw, Yw_both, rcond=None)
            res = Yw_both - Aw @ sol
            res_rms = np.sqrt(np.mean(res ** 2, axis=1))
            med_r = float(np.median(res_rms))
            worst = int(np.argmax(res_rms))
            if len(idx) >= 8 and res_rms[worst] > max(0.8, 2.8 * med_r):
                keep = np.ones(len(idx), dtype=bool)
                keep[worst] = False
                Aw = Aw[keep]
                Yw_both = Yw_both[keep]
                sol, _, _, _ = np.linalg.lstsq(Aw, Yw_both, rcond=None)
            X_lo[w] = sol[:5, :10]
            X_hi[w] = sol[:5, 10:]
            pinv = np.linalg.pinv(Aw)[:3]
            noise_var_c[w] = (sigma_e ** 2 / 100.0) * np.sum(pinv ** 2, axis=1)

        # Step 2: Single trial-constant OLS estimate of H (3x2) across all 16 windows x 20 Fourier coeffs.
        # (Competent classical approach — misses the two-posture step change in H_w!)
        X_cort_all = np.concatenate([X_lo[:, :3, :], X_hi[:, :3, :]], axis=2).transpose(1, 0, 2).reshape(3, -1)
        X_nuis_all = np.concatenate([X_lo[:, 3:, :], X_hi[:, 3:, :]], axis=2).transpose(1, 0, 2).reshape(2, -1)
        reg = 1e-2 * np.eye(2)
        H_const = (X_cort_all @ X_nuis_all.T) @ np.linalg.inv(X_nuis_all @ X_nuis_all.T + reg)
        H_const = np.clip(H_const, -0.52, 0.52)

        Xc_lo = X_lo[:, :3, :] - np.einsum("cn,wnk->wck", H_const, X_lo[:, 3:, :])
        Xc_hi = X_hi[:, :3, :] - np.einsum("cn,wnk->wck", H_const, X_hi[:, 3:, :])

        # Debiased band RMS -> Z
        for bi, Xc in enumerate((Xc_lo, Xc_hi)):
            pwr_raw = 0.5 * np.sum(Xc ** 2, axis=2)  # (16, 3)
            pwr = np.maximum(pwr_raw - 5.0 * noise_var_c, 0.25 ** 2)
            rms = np.sqrt(pwr)
            Z_out[b, :, 3 * bi : 3 * bi + 3] = np.log(rms / _REF_RMS[3 * bi : 3 * bi + 3])
            # Approximate variance of log RMS
            v_log = np.clip((5.0 * noise_var_c) / np.maximum(pwr, 0.25 ** 2) * 0.25, 0.002, 1.0)
            v_log[~valid_w] = 4.0
            var_out[b, :, 3 * bi : 3 * bi + 3] = v_log

    return Z_out, var_out


def _strong_competent_prepare(eeg, maps, calibration):
    cal_eeg, cal_maps, cal_C, cal_S = calibration
    Z_cal, _ = _extract_competent_features(cal_eeg, cal_maps)
    Z_cal_true = cal_S.astype(np.float64)[:, None, :] + np.exp(0.5 * cal_S.astype(np.float64)[:, None, :]) * cal_C.astype(np.float64)

    # Calibrate cohort-shared f_b (2, 16) via robust median across the 96 calibration subjects.
    diff = Z_cal - Z_cal_true
    log_f_lo = np.median(diff[:, :, :3], axis=(0, 2))
    log_f_hi = np.median(diff[:, :, 3:], axis=(0, 2))

    Z_q, var_q = _extract_competent_features(eeg, maps)
    Z_q[:, :, :3] -= log_f_lo[None, :, None]
    Z_q[:, :, 3:] -= log_f_hi[None, :, None]

    # Estimate S from quiet windows 0, 1, 2, 14, 15 via inverse-variance weighted mean.
    q_idx = [0, 1, 2, 14, 15]
    inv_v = 1.0 / np.maximum(var_q[:, q_idx, :], 1e-4)
    S_hat = np.sum(Z_q[:, q_idx, :] * inv_v, axis=1) / np.sum(inv_v, axis=1)

    # Naive per-window cross-band median tilt heuristic on windows 3..13:
    # (Classic heuristic: assumes tilt = 0.5 * median_c((Z_lo - S_lo) - (Z_hi - S_hi)) when |est| > 0.10)
    dZ = Z_q - S_hat[:, None, :]
    t_est = np.zeros((eeg.shape[0], 16), dtype=np.float64)
    raw_t = 0.5 * np.median(dZ[:, 3:14, :3] - dZ[:, 3:14, 3:], axis=2)
    t_est[:, 3:14] = np.where(np.abs(raw_t) > 0.10, np.clip(raw_t, -0.26, 0.26), 0.0)
    Z_q[:, :, :3] -= t_est[:, :, None]
    Z_q[:, :, 3:] += t_est[:, :, None]

    # Anchor exact zero-response windows {0, 1, 2, 14, 15} to S_hat.
    Z_q[:, q_idx, :] = S_hat[:, None, :]
    logp = np.clip(-np.log(np.maximum(var_q, 1e-4)), -7.0, 4.5)
    logp[:, q_idx, :] = 4.0

    grid = np.clip(Z_q[:, None, :, :], -5.0, 5.0).astype(np.float32)
    prior = np.clip(S_hat, -2.0, 2.0).astype(np.float32)
    return grid, prior, logp.astype(np.float32)
