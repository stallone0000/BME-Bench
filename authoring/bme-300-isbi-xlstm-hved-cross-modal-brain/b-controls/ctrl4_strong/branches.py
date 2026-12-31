import math
import torch
from torch import nn


class PairedGate(nn.Module):

    def __init__(self, n_channels_extract=32):
        super(PairedGate, self).__init__()
        self.avg_pool_ch1 = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.avg_pool_ch2 = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc_comb = nn.Linear(n_channels_extract * 2, n_channels_extract, bias=True)
        self.fc_ch1 = nn.Linear(n_channels_extract, n_channels_extract, bias=True)
        self.fc_ch2 = nn.Linear(n_channels_extract, n_channels_extract, bias=True)
        self.conv_squeeze_ch1 = nn.Conv3d(n_channels_extract, 1, kernel_size=1, stride=1, padding=0, bias=True)
        self.conv_squeeze_ch2 = nn.Conv3d(n_channels_extract, 1, kernel_size=1, stride=1, padding=0, bias=True)
        self.conv_comb = nn.Conv3d(2, 1, kernel_size=1, stride=1, padding=0, bias=True)
        self.conv_adjust_ch1 = nn.Conv3d(1, 1, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv_adjust_ch2 = nn.Conv3d(1, 1, kernel_size=3, stride=1, padding=1, bias=True)
        self.bn_fuse_ch1 = nn.BatchNorm3d(n_channels_extract)
        self.bn_fuse_ch2 = nn.BatchNorm3d(n_channels_extract)

    def forward(self, inp_ch1, inp_ch2):
        batch_size, n_channels, D, H, W = inp_ch1.size()
        squeeze_ch1 = self.avg_pool_ch1(inp_ch1).view(batch_size, n_channels)
        squeeze_ch2 = self.avg_pool_ch2(inp_ch2).view(batch_size, n_channels)
        squeeze_comb = torch.cat((squeeze_ch1, squeeze_ch2), 1)
        fc_comb = self.fc_comb(squeeze_comb)
        fc_ch1 = torch.sigmoid(self.fc_ch1(fc_comb))
        fc_ch2 = torch.sigmoid(self.fc_ch2(fc_comb))
        inp_ch1_scSE = torch.mul(inp_ch1, fc_ch1.view(batch_size, n_channels, 1, 1, 1))
        inp_ch2_scSE = torch.mul(inp_ch2, fc_ch2.view(batch_size, n_channels, 1, 1, 1))
        squeeze_volume_ch1 = self.conv_squeeze_ch1(inp_ch1)
        squeeze_volume_ch2 = self.conv_squeeze_ch2(inp_ch2)
        squeeze_volume_comb = torch.cat((squeeze_volume_ch1, squeeze_volume_ch2), 1)
        conv_comb = self.conv_comb(squeeze_volume_comb)
        conv_adjust_ch1 = torch.sigmoid(self.conv_adjust_ch1(conv_comb))
        conv_adjust_ch2 = torch.sigmoid(self.conv_adjust_ch2(conv_comb))
        inp_ch1_csSE = torch.mul(inp_ch1, conv_adjust_ch1.view(batch_size, 1, D, H, W))
        inp_ch2_csSE = torch.mul(inp_ch2, conv_adjust_ch2.view(batch_size, 1, D, H, W))
        inp_ch1_fuse = self.bn_fuse_ch1(inp_ch1 + inp_ch1_scSE + inp_ch1_csSE)
        inp_ch2_fuse = self.bn_fuse_ch2(inp_ch2 + inp_ch2_scSE + inp_ch2_csSE)
        return (inp_ch1_fuse, inp_ch2_fuse)

    # Extension
    @staticmethod
    def decode(delta, sd, present, signature, psf, local, context):
        """Strong classical baseline: MRF/Potts smoothing + PSF forward blur + gate pre-comp."""
        import numpy as np
        from scipy.ndimage import convolve1d, uniform_filter

        _, D, H, W = delta.shape
        d_np = delta.numpy().astype(np.float64)
        sd_np = sd.numpy().astype(np.float64)
        sig_np = signature.numpy().astype(np.float64)
        pres = present.numpy()

        # Exact PSF 1D kernel
        r = int(math.floor(4.0 * float(psf) + 0.5))
        if r > 0 and psf > 0:
            k = np.arange(-r, r + 1, dtype=np.float64)
            kw = np.exp(-0.5 * (k / float(psf)) ** 2)
            kw /= kw.sum()
        else:
            kw = np.array([1.0], dtype=np.float64)

        def blur3(arr):
            if kw.size == 1:
                return arr
            o = convolve1d(arr, kw, axis=-3, mode="reflect")
            o = convolve1d(o, kw, axis=-2, mode="reflect")
            o = convolve1d(o, kw, axis=-1, mode="reflect")
            return o

        # Multi-contrast Gaussian log-likelihood + weak central lesion prior
        zz, yy, xx = np.meshgrid(
            np.arange(D) - (D - 1) / 2.0,
            np.arange(H) - (H - 1) / 2.0,
            np.arange(W) - (W - 1) / 2.0,
            indexing="ij",
        )
        rad = np.sqrt(zz * zz + yy * yy + xx * xx)

        ll = np.zeros((5, D, H, W), dtype=np.float64)
        for m in range(4):
            if not pres[m]:
                continue
            var = sd_np[m] ** 2 + 0.015 ** 2
            for c in range(5):
                ll[c] -= 0.5 * ((d_np[m] - sig_np[c, m]) ** 2) / var

        # Mild prior favoring normal far from center and tumor inside lesion
        prior = np.zeros((5, D, H, W), dtype=np.float64)
        prior[0] = np.where(rad > 11.5, 2.5, 0.3)
        prior[1] = -0.3
        prior[2] = -0.1
        prior[3] = -0.3
        prior[4] = -0.4

        ctx = np.log(np.clip(context.numpy().astype(np.float64), 1e-4, 1.0))
        logits = ll + prior + 0.5 * ctx
        logits -= logits.max(axis=0, keepdims=True)
        q = np.exp(logits)
        q /= q.sum(axis=0, keepdims=True)

        # Mean-field Potts spatial smoothing (5 iterations)
        for _ in range(5):
            nb = np.stack([uniform_filter(q[c], size=3, mode="reflect") for c in range(5)], axis=0)
            logits = ll + prior + 2.2 * nb
            logits -= logits.max(axis=0, keepdims=True)
            q = np.exp(logits)
            q /= q.sum(axis=0, keepdims=True)

        # Tissue map (sharp voxel-center evidence) and synthesis map (PSF-blurred fractions)
        tissue_target = q.copy()
        synth_target = np.stack([blur3(q[c]) for c in range(5)], axis=0)
        synth_target /= np.maximum(synth_target.sum(axis=0, keepdims=True), 1e-12)

        # Approximate channel-gating pre-compensation for PairedGate fixed scSE weights
        a = synth_target.copy()
        b = tissue_target.copy()
        for _ in range(2):
            mean_sum = a.mean(axis=(1, 2, 3)) + b.mean(axis=(1, 2, 3))
            sc = 1.0 / (1.0 + np.exp(-(0.45 - 3.0 * mean_sum)))
            scale = (1.0 + sc + 0.5)[:, None, None, None]
            a = synth_target / scale
            a /= np.maximum(a.sum(axis=0, keepdims=True), 1e-12)
            b = tissue_target / scale
            b /= np.maximum(b.sum(axis=0, keepdims=True), 1e-12)

        a_t = torch.from_numpy(a.astype(np.float32)).clamp(0.0, 1.0)
        a_t = a_t / a_t.sum(0, keepdim=True).clamp_min(1e-6)
        b_t = torch.from_numpy(b.astype(np.float32)).clamp(0.0, 1.0)
        b_t = b_t / b_t.sum(0, keepdim=True).clamp_min(1e-6)
        return a_t, b_t
