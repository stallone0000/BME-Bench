import torch
from torch import nn


class ChannelWiseLinear(nn.Module):
    def __init__(self, num_channels, in_features, out_features):
        super(ChannelWiseLinear, self).__init__()
        self.num_channels = num_channels
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.Tensor(num_channels, in_features, out_features))
        self.bias = nn.Parameter(torch.Tensor(num_channels, out_features))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        nn.init.zeros_(self.bias)

    def forward(self, x, channel_indices):
        # x: [total_patches, in_features]
        # channel_indices: [total_patches]
        weight = self.weight[channel_indices]  # [total_patches, in_features, out_features]
        bias = self.bias[channel_indices]      # [total_patches, out_features]
        x = torch.bmm(x.unsqueeze(1), weight).squeeze(1) + bias
        return x


class DenseHead(ChannelWiseLinear):
    def __init__(self):
        super().__init__(13, 48, 25)

    def forward(self, tokens, ids, lost, calibration):
        b, c, n, _ = tokens.shape
        keys = ids[None, :, None].expand(b, c, n).reshape(-1)
        wearable = super().forward(tokens.flatten(0, 2), keys).view(b, c, n * 25)
        import numpy as np
        from scipy.interpolate import CubicSpline
        # Control 4: Strong-competent classical baseline.
        # - Smooth cubic-spline interpolation over effort grid (25 points x 2 patterns)
        # - Masks out lost packets
        # - Removes slow quadratic baseline wander per channel via least squares on retained samples
        # - Estimates per-beat (pattern, effort, common shift delta_t in [-10, 10]) jointly using ECG + PPG
        # - Estimates subject-level per-channel gain via median ratio across all B beats (1 pass)
        # - Reconstructs 12 leads by shifting the matched template by delta_t and enforcing limb identities.
        # Deliberately omits: QRS duration scaling (s_qrs), separate repolarization shift (delta_T),
        # optical arrival decoupling (delta_ppg), and robust outlier/transient IRLS downweighting.
        cal = calibration.detach().to(torch.float64).numpy()  # (2, 9, 13, 200)
        w_np = wearable.detach().to(torch.float64).numpy()    # (B, C, 200)
        ids_np = ids.detach().to(torch.int64).numpy()         # (C,)
        lost_np = lost.detach().numpy()                       # (B, C, 8)

        if np.max(np.abs(cal)) < 1e-12:
            return torch.zeros((b, 12, 200), dtype=torch.float32)

        t = np.arange(200, dtype=np.float64)
        t_norm = (t - 100.0) / 100.0
        # Quadratic baseline basis [1, t, t^2]
        B_poly = np.stack([np.ones(200), t_norm, t_norm ** 2], axis=1)  # (200, 3)

        # Build dense effort dictionary: 2 patterns x 25 efforts = 50 templates
        e_grid = np.linspace(-1.0, 1.0, 9)
        e_dense = np.linspace(-1.0, 1.0, 25)
        templates = np.empty((50, 13, 200), dtype=np.float64)
        for p in range(2):
            cs = CubicSpline(e_grid, cal[p], axis=0)
            templates[p * 25 : (p + 1) * 25] = cs(e_dense)

        # Precompute integer-shifted templates on received channels for shifts -10..+10
        shifts = np.arange(-10, 11, dtype=np.int64)  # 21 shifts
        n_sh = len(shifts)
        tmpl_sub = templates[:, ids_np, :]  # (50, C, 200)
        # Shift via cubic spline evaluation at t - s
        shifted_sub = np.empty((n_sh, 50, c, 200), dtype=np.float64)
        cs_t = CubicSpline(t, tmpl_sub, axis=-1)
        for si, sh in enumerate(shifts):
            shifted_sub[si] = cs_t(np.clip(t - float(sh), 0.0, 199.0))

        # Per-beat valid mask (B, C, 200)
        valid_mask = np.repeat(~lost_np, 25, axis=-1)  # (B, C, 200)

        # Detrend each beat & channel on valid samples using low-order polynomial
        w_det = np.zeros_like(w_np)
        for bi in range(b):
            for ci in range(c):
                m = valid_mask[bi, ci]
                if m.sum() >= 6:
                    # Subtract baseline from non-QRS-like edges or quadratic fit
                    A = B_poly[m]
                    coef, *_ = np.linalg.lstsq(A, w_np[bi, ci, m], rcond=None)
                    # Keep PPG non-negative baseline roughly anchored to low percentile
                    if ids_np[ci] == 12:
                        base = np.percentile(w_np[bi, ci, m], 10)
                        w_det[bi, ci] = w_np[bi, ci] - base
                    else:
                        w_det[bi, ci] = w_np[bi, ci] - (B_poly @ coef)
                else:
                    w_det[bi, ci] = w_np[bi, ci]

        # Channel weights (downweight PPG slightly relative to ECG)
        ch_w = np.array([0.35 if ch == 12 else 1.0 for ch in ids_np], dtype=np.float64)

        # 2-pass matching: pass 0 assumes gain=1, estimates subject channel gains, pass 1 re-matches
        gains = np.ones(c, dtype=np.float64)
        best_tmpl = np.zeros(b, dtype=np.int64)
        best_shift = np.zeros(b, dtype=np.float64)

        for it in range(2):
            w_cal = w_det / gains[None, :, None]
            for bi in range(b):
                m = valid_mask[bi].astype(np.float64) * ch_w[:, None]  # (C, 200)
                denom = np.sum(m) + 1e-12
                # L2 error across all (21 shifts x 50 templates)
                diff = shifted_sub - w_cal[bi][None, None, :, :]  # (21, 50, C, 200)
                err = np.sum((diff ** 2) * m[None, None, :, :], axis=(2, 3)) / denom  # (21, 50)
                flat_idx = int(np.argmin(err))
                si, ti = divmod(flat_idx, 50)
                best_tmpl[bi] = ti

                # Parabolic sub-sample refinement of shift around si
                if 0 < si < n_sh - 1:
                    y_m, y_0, y_p = err[si - 1, ti], err[si, ti], err[si + 1, ti]
                    d_den = (y_m - 2.0 * y_0 + y_p)
                    frac = 0.5 * (y_m - y_p) / d_den if abs(d_den) > 1e-12 else 0.0
                    frac = float(np.clip(frac, -0.5, 0.5))
                else:
                    frac = 0.0
                best_shift[bi] = float(shifts[si]) + frac

            if it == 0 and b >= 4:
                # Estimate subject-level channel gains via median slope across beats
                new_gains = np.ones(c, dtype=np.float64)
                for ci in range(c):
                    ratios = []
                    for bi in range(b):
                        m = valid_mask[bi, ci]
                        if m.sum() < 25:
                            continue
                        sh_i = int(np.clip(round(best_shift[bi]) + 10, 0, n_sh - 1))
                        ref = shifted_sub[sh_i, best_tmpl[bi], ci, m]
                        obs = w_det[bi, ci, m]
                        e_ref = float(np.dot(ref, ref))
                        if e_ref > 0.25:
                            r = float(np.dot(obs, ref) / e_ref)
                            if 0.6 < r < 1.5:
                                ratios.append(r)
                    if len(ratios) >= 3:
                        lo, hi = (0.90, 1.10) if ids_np[ci] == 12 else (0.78, 1.22)
                        new_gains[ci] = float(np.clip(np.median(ratios), lo, hi))
                gains = new_gains

        # Synthesize 12-lead ECG output from matched template + fractional shift
        out = np.empty((b, 12, 200), dtype=np.float64)
        for bi in range(b):
            tmpl12 = templates[best_tmpl[bi], :12, :]  # (12, 200)
            cs12 = CubicSpline(t, tmpl12, axis=-1)
            out[bi] = cs12(np.clip(t - best_shift[bi], 0.0, 199.0))

        # Enforce bounds and exact Einthoven/Goldberger identities
        out = np.clip(out, -3.95, 3.95)
        l1 = out[:, 0, :]
        l2 = out[:, 1, :]
        out[:, 2, :] = l2 - l1
        out[:, 3, :] = -0.5 * (l1 + l2)
        out[:, 4, :] = l1 - 0.5 * l2
        out[:, 5, :] = l2 - 0.5 * l1
        out = np.clip(out, -4.0, 4.0)
        return torch.from_numpy(out.astype(np.float32))
