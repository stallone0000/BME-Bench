import math
import torch
from torch import nn


class GaussianBank(nn.Module):

    def forward(self, mu_list, logvar_list, mod_list, eps=1e-08):
        logvar = [logvar_list[mod + 1] for mod in mod_list] + [logvar_list[0]]
        mu = [mu_list[mod + 1] for mod in mod_list] + [mu_list[0]]
        logvar = torch.stack(logvar, 0)
        mu = torch.stack(mu, 0)
        var = torch.exp(logvar) + eps
        T = 1.0 / var
        pd_mu = torch.sum(mu * T, dim=0) / torch.sum(T, dim=0)
        pd_var = 1.0 / torch.sum(T, dim=0)
        pd_logvar = torch.log(pd_var)
        return (pd_mu, pd_logvar)

    # Extension
    @staticmethod
    def calibrate(scan, atlas, present, signature, noise, psf):
        """Strong classical baseline: 3D degree-2 IRLS bias field + Rician debiasing + local sd."""
        import numpy as np
        from scipy.ndimage import uniform_filter

        _, D, H, W = scan.shape
        zz, yy, xx = np.meshgrid(
            np.linspace(-1.0, 1.0, D),
            np.linspace(-1.0, 1.0, H),
            np.linspace(-1.0, 1.0, W),
            indexing="ij",
        )
        # 10-term degree-2 3D polynomial basis
        X = np.stack([
            np.ones_like(zz), zz, yy, xx,
            zz * zz, yy * yy, xx * xx,
            zz * yy, zz * xx, yy * xx,
        ], axis=-1).reshape(-1, 10).astype(np.float64)

        delta_out = np.zeros((4, D, H, W), dtype=np.float32)
        sd_out = np.ones((4, D, H, W), dtype=np.float32)

        scan_np = scan.numpy().astype(np.float64)
        atlas_np = atlas.numpy().astype(np.float64)
        noise_np = noise.numpy().astype(np.float64)
        pres_np = present.numpy()

        # Focus IRLS initialization on outer shell (mostly parenchyma)
        r_norm = np.sqrt(zz * zz + yy * yy + xx * xx).reshape(-1)

        for m in range(4):
            if not pres_np[m]:
                continue
            y_obs = scan_np[m]
            a_ref = np.maximum(atlas_np[m], 0.05)
            sig_n = max(float(noise_np[m]), 1e-4)

            # Rician magnitude debiasing before bias fit
            y_deb = np.sqrt(np.maximum(y_obs * y_obs - 2.0 * sig_n * sig_n, 1e-8))
            log_ratio = np.log(np.maximum(y_deb / a_ref, 0.15)).reshape(-1)

            # IRLS Huber/Tukey weights
            w = np.where(r_norm > 0.72, 1.0, 0.25)
            coef = np.zeros(10, dtype=np.float64)
            for _it in range(6):
                Xw = X * w[:, None]
                lhs = Xw.T @ X + 1e-4 * np.eye(10)
                rhs = Xw.T @ log_ratio
                coef = np.linalg.solve(lhs, rhs)
                res = log_ratio - X @ coef
                mad = 1.4826 * np.median(np.abs(res)) + 1e-4
                u = np.abs(res) / (2.5 * mad)
                w = np.where(u < 1.0, (1.0 - u * u) ** 2, 1e-4)

            bias = np.exp(np.clip((X @ coef).reshape(D, H, W), -0.7, 0.7))
            d_est = y_deb / bias - atlas_np[m]

            # Estimate spatially varying noise scale from local high-pass residual
            smooth_d = uniform_filter(d_est, size=3, mode="reflect")
            hp_var = uniform_filter((d_est - smooth_d) ** 2, size=5, mode="reflect") * 1.15
            sd_est = np.sqrt(np.maximum(hp_var, (0.6 * sig_n / bias) ** 2))
            sd_est = 0.5 * sd_est + 0.5 * (sig_n / bias)

            delta_out[m] = np.clip(d_est, -2.0, 2.0).astype(np.float32)
            sd_out[m] = np.clip(sd_est, 0.005, 1.0).astype(np.float32)

        return torch.from_numpy(delta_out), torch.from_numpy(sd_out)
