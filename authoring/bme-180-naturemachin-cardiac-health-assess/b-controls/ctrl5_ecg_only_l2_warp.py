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
        # Control 5: Ultra-competent ECG-only L2 warped-manifold baseline.
        # - Full 2-pattern x 25-effort cubic spline calibration dictionary
        # - Per-beat fractional shift delta_t + QRS duration scale s_qrs + separate T-wave shift delta_T
        # - Iterative subject-level ECG channel gain estimation (2 passes)
        # - Quadratic baseline wander removal on valid samples
        # - Deliberately omits: PPG multimodal fusion (ignores channel 12) and robust transient rejection (uses L2).
        import numpy as np
        from scipy.interpolate import CubicSpline

        cal = calibration.detach().to(torch.float64).numpy()
        w_np = wearable.detach().to(torch.float64).numpy()
        ids_np = ids.detach().to(torch.int64).numpy()
        lost_np = lost.detach().numpy()

        if np.max(np.abs(cal)) < 1e-12:
            return torch.zeros((b, 12, 200), dtype=torch.float32)

        ecg_pos = [i for i, ch in enumerate(ids_np) if ch != 12]
        ecg_ids = ids_np[ecg_pos]
        ce = len(ecg_pos)
        if ce == 0:
            return torch.zeros((b, 12, 200), dtype=torch.float32)

        t = np.arange(200, dtype=np.float64)
        t_norm = (t - 100.0) / 100.0
        B_poly = np.stack([np.ones(200), t_norm, t_norm ** 2], axis=1)

        e_grid = np.linspace(-1.0, 1.0, 9)
        e_dense = np.linspace(-1.0, 1.0, 25)
        templates = np.empty((50, 12, 200), dtype=np.float64)
        for p in range(2):
            cs = CubicSpline(e_grid, cal[p, :, :12, :], axis=0)
            templates[p * 25 : (p + 1) * 25] = cs(e_dense)

        tmpl_ecg = templates[:, ecg_ids, :]  # (50, Ce, 200)
        cs_t = CubicSpline(t, tmpl_ecg, axis=-1)

        shifts = np.arange(-10, 11, dtype=np.int64)
        shifted_sub = np.empty((len(shifts), 50, ce, 200), dtype=np.float64)
        for si, sh in enumerate(shifts):
            shifted_sub[si] = cs_t(np.clip(t - float(sh), 0.0, 199.0))

        valid_mask = np.repeat(~lost_np[:, ecg_pos, :], 25, axis=-1)  # (B, Ce, 200)
        w_ecg = w_np[:, ecg_pos, :]

        # Detrend each ECG channel on retained samples (focusing on non-QRS-like edges/polynomial)
        w_det = np.zeros_like(w_ecg)
        for bi in range(b):
            for ci in range(ce):
                m = valid_mask[bi, ci]
                if m.sum() >= 6:
                    coef, *_ = np.linalg.lstsq(B_poly[m], w_ecg[bi, ci, m], rcond=None)
                    w_det[bi, ci] = w_ecg[bi, ci] - (B_poly @ coef)
                else:
                    w_det[bi, ci] = w_ecg[bi, ci]

        def warp_one(tmpl_c200, dt, sq, dT):
            t0 = 70.0 + dt
            uq = t - t0
            wq = np.exp(-0.5 * (uq / (14.0 * sq)) ** 2)
            wt = 1.0 / (1.0 + np.exp(-(t - (t0 + 46.0 + 0.5 * dT)) / 5.5))
            tau = np.clip((t - dt) + wq * uq * (1.0 / sq - 1.0) - wt * dT, 0.0, 199.0)
            return CubicSpline(t, tmpl_c200, axis=-1)(tau)

        gains = np.ones(ce, dtype=np.float64)
        best_ti = np.zeros(b, dtype=np.int64)
        best_dt = np.zeros(b, dtype=np.float64)
        best_sq = np.ones(b, dtype=np.float64)
        best_dT = np.zeros(b, dtype=np.float64)

        for it in range(2):
            w_cal = w_det / gains[None, :, None]
            for bi in range(b):
                m = valid_mask[bi].astype(np.float64)
                denom = np.sum(m) + 1e-12
                diff = shifted_sub - w_cal[bi][None, None, :, :]
                err = np.sum((diff ** 2) * m[None, None, :, :], axis=(2, 3)) / denom
                flat_idx = int(np.argmin(err))
                si, ti = divmod(flat_idx, 50)
                best_ti[bi] = ti
                dt0 = float(shifts[si])
                if 0 < si < len(shifts) - 1:
                    ym, y0, yp = err[si - 1, ti], err[si, ti], err[si + 1, ti]
                    dd = ym - 2.0 * y0 + yp
                    if abs(dd) > 1e-12:
                        dt0 += float(np.clip(0.5 * (ym - yp) / dd, -0.5, 0.5))

                # Coordinate refinement of (s_qrs, delta_T, delta_t) with L2 loss
                sq_best = 1.0
                dT_best = 0.0
                dt_best = dt0
                cur_t = tmpl_ecg[ti]
                best_loss = float("inf")
                for sq_try in (0.80, 0.90, 1.00, 1.10, 1.20):
                    pred = warp_one(cur_t, dt_best, sq_try, 0.0)
                    loss = float(np.sum(((pred - w_cal[bi]) ** 2) * m))
                    if loss < best_loss:
                        best_loss = loss
                        sq_best = sq_try
                best_loss = float("inf")
                for dT_try in (-10.0, -6.0, -3.0, 0.0, 3.0, 6.0, 10.0):
                    pred = warp_one(cur_t, dt_best, sq_best, dT_try)
                    loss = float(np.sum(((pred - w_cal[bi]) ** 2) * m))
                    if loss < best_loss:
                        best_loss = loss
                        dT_best = dT_try
                best_dt[bi] = dt_best
                best_sq[bi] = sq_best
                best_dT[bi] = dT_best

            if it == 0 and b >= 4:
                new_gains = np.ones(ce, dtype=np.float64)
                for ci in range(ce):
                    ratios = []
                    for bi in range(b):
                        m = valid_mask[bi, ci]
                        if m.sum() < 25:
                            continue
                        ref = warp_one(tmpl_ecg[best_ti[bi]], best_dt[bi], best_sq[bi], best_dT[bi])[ci, m]
                        obs = w_det[bi, ci, m]
                        e_ref = float(np.dot(ref, ref))
                        if e_ref > 0.25:
                            r = float(np.dot(obs, ref) / e_ref)
                            if 0.65 < r < 1.45:
                                ratios.append(r)
                    if len(ratios) >= 3:
                        new_gains[ci] = float(np.clip(np.median(ratios), 0.78, 1.22))
                gains = new_gains

        out = np.empty((b, 12, 200), dtype=np.float64)
        for bi in range(b):
            out[bi] = warp_one(templates[best_ti[bi]], best_dt[bi], best_sq[bi], best_dT[bi])

        # Enforce bounds & limb identities cleanly
        l1 = np.clip(out[:, 0, :], -2.5, 2.5)
        l2 = np.clip(out[:, 1, :], -2.5, 2.5)
        out[:, 0, :] = l1
        out[:, 1, :] = l2
        out[:, 2, :] = l2 - l1
        out[:, 3, :] = -0.5 * (l1 + l2)
        out[:, 4, :] = l1 - 0.5 * l2
        out[:, 5, :] = l2 - 0.5 * l1
        out[:, 6:, :] = np.clip(out[:, 6:, :], -4.0, 4.0)
        return torch.from_numpy(out.astype(np.float32))
