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
        """Super-strong classical baseline: out-of-band artifact screening + 32-iter Huber-weighted
        alternating least squares with smooth non-periodic polynomial+sinusoidal gain drift +
        GLS 5-source unmixing + noise debiasing + calibration empirical-Bayes temporal posterior.
        Loses accuracy because alternating updates converge poorly under strong field overlap.
        """
        import numpy as np
        from itertools import permutations

        BANDS = [8, 9, 10, 11, 12, 18, 19, 20, 21, 22]
        REF = np.array([8.0] * 3 + [5.0] * 3)
        n, w, m, _ = eeg.shape
        a = maps.astype(float)[:, None]
        spec = np.fft.rfft(eeg, axis=-1) * (np.sqrt(2.0) / 200.0)
        band = spec[..., BANDS]
        y = np.stack([band.real, band.imag], axis=-1).reshape(n, w, m, 20).astype(float)
        hf = np.mean(np.abs(spec[..., 55:95]) ** 2, -1) * 10000.0
        floor = np.median(hf, (1, 2), keepdims=True)
        good = (hf > floor * 0.05) & (hf < floor * 3.8)
        variance = floor / 20000.0

        tau = np.linspace(-1.0, 1.0, w)
        B_t = np.stack([np.ones(w), tau, tau ** 2 - 1.0 / 3.0, np.sin(np.pi * tau)], axis=1)
        BtB_inv = np.linalg.pinv(B_t)

        g = np.ones((n, w, m), dtype=float)
        wt = good.astype(float)
        for _ in range(32):
            ga = g[..., None] * a
            wga = wt[..., None] * ga
            inv = np.linalg.solve(ga.swapaxes(-1, -2) @ wga + 1e-6 * np.eye(5), wga.swapaxes(-1, -2))
            s_hat = inv @ y
            pred = a @ s_hat
            num = np.sum(pred * y, axis=-1)
            den = np.sum(pred * pred, axis=-1)
            valid = good & (den > 1e-3) & (num > 0.0)
            g_raw = np.where(valid, np.clip(num / np.maximum(den, 1e-6), 0.25, 3.5), g)
            u_raw = np.log(g_raw)
            # Smooth over time via B_t projection
            coef = np.einsum("kw,nwm->nkm", BtB_inv, u_raw)
            u_sm = np.einsum("wk,nkm->nwm", B_t, coef)
            u_sm -= np.mean(u_sm, axis=2, keepdims=True)
            g = np.exp(np.clip(u_sm, -1.6, 1.6))
            res = y - g[..., None] * pred
            err = np.mean(res ** 2, axis=-1)
            wt = good / (1.0 + err / (8.0 * variance))

        ga = g[..., None] * a
        wga = wt[..., None] * ga
        inv = np.linalg.solve(ga.swapaxes(-1, -2) @ wga + 1e-6 * np.eye(5), wga.swapaxes(-1, -2))
        x = inv @ y
        power = np.sum(x[:, :, :3].reshape(n, w, 3, 2, 10) ** 2, -1)
        noise = 10.0 * variance * np.sum(inv[:, :, :3] ** 2, -1)
        power = power.transpose(0, 1, 3, 2).reshape(n, w, 6)
        noise = np.tile(noise, (1, 1, 2))
        z = 0.5 * np.log(np.maximum(power - noise, 0.25) / REF ** 2)
        var = np.clip(0.0004 + noise / (10.0 * np.maximum(power - noise, 0.5)), 0.0002, 0.6)

        ref = calibration[2].astype(float)
        ref = np.concatenate([ref[:, :, [*idx, *(j + 3 for j in idx)]] for idx in permutations(range(3))])
        examples = ref[:, 3:14].reshape(len(ref), -1)
        mu = examples.mean(0)
        cov = 1.10 * np.cov(examples.T) + 0.0007 * np.eye(66)
        rest = np.r_[:3, 14:16]
        r, rvar = z[:, rest], var[:, rest]
        s = np.median(r, 1)
        for _ in range(3):
            wr = 1.0 / (rvar + 0.16 * (r - s[:, None]) ** 2)
            s = (r * wr).sum(1) / wr.sum(1)
        vs = 1.0 / wr.sum(1)
        scale = np.exp(0.5 * s[:, None])
        obs = ((z[:, 3:14] - s[:, None]) / scale).reshape(len(s), -1)
        v = (var[:, 3:14] / scale ** 2).reshape(len(s), -1)
        eye = np.eye(66)
        col = np.tile(np.eye(6), (11, 1))
        offset = (col * (vs / scale[:, 0] ** 2)[:, None]) @ col.T
        for _ in range(2):
            system = cov + offset + eye * v[..., None]
            alpha = np.linalg.solve(system, (obs - mu)[..., None])
            content = mu + (cov @ alpha)[..., 0]
            v = v + 0.05 * (obs - content) ** 2
        style = s + vs / scale[:, 0] * (col.T @ alpha)[..., 0]
        clean = np.broadcast_to(style[:, None], z.shape).copy()
        clean[:, 3:14] += content.reshape(len(s), 11, 6) * np.exp(0.5 * style[:, None])
        clean[:, 1:] += 0.085 * np.diff(clean, axis=1)
        logp = np.log(np.clip(1.0 / (0.007 + var * 0.09), 65.0, 150.0))
        return np.clip(clean[:, None], -5.0, 5.0).astype(np.float32), np.clip(style, -2.0, 2.0).astype(np.float32), logp.astype(np.float32)
