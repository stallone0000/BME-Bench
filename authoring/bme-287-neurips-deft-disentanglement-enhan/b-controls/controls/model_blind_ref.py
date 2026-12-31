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
        import numpy as np
        LOW_BINS = np.array([8, 9, 10, 11, 12])
        HIGH_BINS = np.array([18, 19, 20, 21, 22])
        OUT_MASK = np.ones(101, dtype=bool)
        OUT_MASK[[0, 100]] = False
        OUT_MASK[LOW_BINS] = False
        OUT_MASK[HIGH_BINS] = False
        OUT_BINS = np.flatnonzero(OUT_MASK)
        REF = np.array([8.0, 8.0, 8.0, 5.0, 5.0, 5.0], dtype=np.float64)

        X = np.fft.rfft(eeg.astype(np.float64), axis=-1)
        out_p = (2.0 / (200.0 ** 2)) * np.sum(X[..., OUT_BINS].real ** 2 + X[..., OUT_BINS].imag ** 2, axis=-1)
        s2_ew = out_p / (2.0 * len(OUT_BINS) / 200.0)
        med = np.maximum(np.median(s2_ew, axis=(1, 2), keepdims=True), 1e-6)
        healthy = (s2_ew > 0.40 * med) & (s2_ew < 1.85 * med)
        s2_trial = np.sum(s2_ew * healthy, axis=(1, 2)) / np.maximum(np.sum(healthy, axis=(1, 2)), 1.0)

        scale = np.sqrt(2.0) / 200.0
        Xl = X[..., LOW_BINS] * scale
        Xh = X[..., HIGH_BINS] * scale
        Fl = np.concatenate([Xl.real, Xl.imag], axis=-1)
        Fh = np.concatenate([Xh.real, Xh.imag], axis=-1)
        Fall = np.concatenate([Fl, Fh], axis=-1)

        N, W, E, F = Fall.shape
        tau = np.linspace(-1.0, 1.0, W, dtype=np.float64)
        B_t = np.stack([np.ones(W), tau, tau ** 2 - 1.0 / 3.0, np.sin(np.pi * tau)], axis=1)
        K_t = B_t.shape[1]

        Z_est = np.zeros((N, W, 6), dtype=np.float64)
        var_est = np.zeros((N, W, 6), dtype=np.float64)
        for n in range(N):
            M = maps[n].astype(np.float64)
            s2 = max(s2_trial[n], 1e-6)
            nd = (F / 200.0) * s2
            H_mat = np.zeros((K_t * E, K_t * E), dtype=np.float64)
            for w in range(W):
                idx = np.flatnonzero(healthy[n, w])
                if idx.size <= 5:
                    continue
                Qm, _ = np.linalg.qr(M[idx], mode="reduced")
                Pp = np.eye(idx.size) - Qm @ Qm.T
                Yw = Fall[n, w, idx]
                Cw = Yw @ Yw.T - nd * np.eye(idx.size)
                Qw = np.zeros((E, E), dtype=np.float64)
                Qw[np.ix_(idx, idx)] = Pp * Cw
                bt = B_t[w]
                H_mat += np.kron(np.outer(bt, bt), Qw)
            H_mat = 0.5 * (H_mat + H_mat.T)
            sc_h = max(float(np.trace(H_mat)) / (K_t * E), 1.0)
            H_mat += np.diag(np.concatenate([np.zeros(E), np.full(E, 1e-4*sc_h), np.full(E, 5e-4*sc_h), np.full(E, 5e-4*sc_h)]))
            _, evecs = np.linalg.eigh(H_mat)
            d_mat = B_t @ evecs[:, 0].reshape(K_t, E)
            if np.mean(d_mat) < 0:
                d_mat = -d_mat
            d_mat = np.clip(d_mat, 1e-3, None)
            u_mat = -np.log(d_mat)
            u_mat -= np.mean(u_mat, axis=1, keepdims=True)
            g = np.exp(np.clip(u_mat, -1.8, 1.8))

            for w in range(W):
                h = healthy[n, w]
                if h.sum() < 5:
                    var_est[n, w] = 4.0
                    continue
                A = g[w, h, None] * M[h]
                inv_AtA = np.linalg.inv(A.T @ A + 1e-8 * np.eye(5))
                Wp = inv_AtA @ A.T
                sl = Wp[:3] @ Fl[n, w, h]
                sh = Wp[:3] @ Fh[n, w, h]
                P_obs = np.concatenate([np.sum(sl ** 2, axis=-1), np.sum(sh ** 2, axis=-1)])
                dinv = np.diag(inv_AtA)[:3]
                P_n = 0.05 * s2 * np.concatenate([dinv, dinv])
                P_cl = np.maximum(P_obs - P_n, 0.12 * P_n)
                snr = np.maximum(P_cl / np.maximum(P_n, 1e-12), 0.5)
                vz = (1.0 / (10.0 * snr)) * (1.0 + 0.5 / snr)
                Z_est[n, w] = np.clip(0.5 * np.log(P_cl) - np.log(REF) + 0.5 * vz, -4.5, 4.5)
                var_est[n, w] = np.clip(vz, 1e-4, 4.0)

        base_idx = [0, 1, 2, 14, 15]
        inv_v = 1.0 / var_est[:, base_idx, :]
        prior = np.clip(np.sum(Z_est[:, base_idx, :] * inv_v, axis=1) / np.sum(inv_v, axis=1), -2.0, 2.0)
        Z_adj = Z_est.copy()
        Z_adj[:, base_idx, :] = prior[:, None, :]
        Z_pre = Z_adj.copy()
        Z_pre[:, 3:14, :] = Z_adj[:, 3:14, :] + 0.14 * (Z_adj[:, 3:14, :] - Z_adj[:, 2:13, :])
        grid = np.clip(Z_pre, -5.0, 5.0)[:, None, :, :].astype(np.float32)
        logp = np.clip(-np.log(var_est), -7.0, 6.0).astype(np.float32)
        logp[:, base_idx, :] = 5.5
        return grid, prior.astype(np.float32), logp
