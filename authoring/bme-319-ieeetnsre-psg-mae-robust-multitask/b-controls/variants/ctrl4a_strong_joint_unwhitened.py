import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer

class Conv1DBlock(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride):
        super(Conv1DBlock, self).__init__()
        self.conv = nn.Conv1d(in_channel, out_channel, kernel_size=kernel_size, stride=stride, padding=kernel_size//2)
        self.bn = nn.BatchNorm1d(out_channel)
        self.elu = nn.ELU()
        self.maxpool = nn.MaxPool1d(kernel_size=2, stride=2)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.elu(x)
        x = self.maxpool(x)
        return x

class Transformer_Block(nn.Module):
    def __init__(self, d_model, nhead, num_layers, dim_feedforward, dropout):
        super(Transformer_Block, self).__init__()
        encoder_layers = TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = TransformerEncoder(encoder_layers, num_layers=num_layers)

    def forward(self, x):

        x = x.permute(0, 2, 1)
        x = self.transformer_encoder(x)

        return x.permute(0, 2, 1)

class PSG_Encoder(nn.Module):
    def __init__(self, patch_size=300, in_channel=5, d_model=256,
                 nhead=8, num_layers=2, dim_feedforward=512, dropout=0.1):
        super(PSG_Encoder, self).__init__()

        conv_out_len = (patch_size - 3) // 3 + 1
        conv_out_len = conv_out_len // 2

        self.embedding = Conv1DBlock(in_channel, d_model, kernel_size=3, stride=3)
        self.transformer_block = Transformer_Block(
            d_model, nhead, num_layers, dim_feedforward, dropout
        )
        self.patch_size = patch_size
        self.conv_out_len = 240

    def forward(self, x, mask, witness):

        batch_size, channels, seq_len = x.size()


        patches = x.unfold(2, self.patch_size, self.patch_size)


        patches = patches.permute(0, 2, 1, 3).contiguous()
        num_patches = patches.size(1)
        patches = patches.view(-1, channels, self.patch_size)

        x_trans = self.encode(patches, mask, witness)

        x_trans = x_trans.view(batch_size, num_patches, -1, self.conv_out_len)
        x_trans = x_trans.permute(0, 2, 1, 3).contiguous()
        output = x_trans.view(batch_size, -1, num_patches * self.conv_out_len)

        return output

    def encode(self, patches, mask, witness):
        import math
        import numpy as np
        import torch
        from scipy.linalg import solveh_banded
        from model.PSG_Decoder import synthesis

        B2 = mask.shape[0]
        x = patches.view(B2, 10, 5, 300).permute(0, 2, 1, 3).contiguous().view(B2, 5, 3000)
        x_np = x.numpy().astype(np.float64)
        m_np = mask.numpy().astype(np.float64)
        w_np = witness.numpy().astype(np.float64)
        out = np.zeros_like(x_np)

        t_idx = np.arange(300, dtype=np.float64)
        k_idx = np.arange(300, dtype=np.float64)
        C300 = np.cos((t_idx[:, None] + 0.5) * (np.pi / 300.0) * k_idx[None, :]) * math.sqrt(2.0 / 300.0)
        C300[:, 0] /= math.sqrt(2.0)

        n = 3000
        eye12 = 1e-3 * np.eye(12, dtype=np.float64)
        for r in range(B2):
            w = w_np[r]
            W = np.zeros((n, 12), dtype=np.float64)
            for k in range(12):
                d = k - 3
                if d == 0:
                    W[:, k] = w
                elif d > 0:
                    W[d:, k] = w[:-d]
                else:
                    W[:d, k] = w[-d:]
            Y = x_np[r]
            M = m_np[r]

            # First-difference per-channel FIR + rank-1 SVD initialization
            H_ch = np.zeros((5, 12), dtype=np.float64)
            dW = W[1:] - W[:-1]
            for c in range(5):
                dm = (M[c, 1:] > 0.5) & (M[c, :-1] > 0.5)
                Wo = dW[dm]
                yo = (Y[c, 1:] - Y[c, :-1])[dm]
                H_ch[c] = np.linalg.solve(Wo.T @ Wo + 1e-2 * np.eye(12), Wo.T @ yo)
            U_s, S_s, Vt_s = np.linalg.svd(H_ch, full_matrices=False)
            h = Vt_s[0].copy()
            beta = U_s[:, 0] * S_s[0]
            g = np.ones(n, dtype=np.float64)
            ch_w = np.ones(5, dtype=np.float64)

            for _ in range(5):
                u = W @ h
                u_rms = math.sqrt(float(np.mean(u * u))) + 1e-12
                h /= u_rms
                u /= u_rms
                beta *= u_rms

                bu2 = (M * (ch_w * beta * beta)[:, None]).sum(axis=0) * (u * u)
                buy = (M * (ch_w * beta)[:, None] * Y).sum(axis=0) * u
                lam_base = 1200.0
                delta = 0.015
                edge_w = np.full(n - 1, lam_base, dtype=np.float64)
                for _irls in range(4):
                    diag = bu2 + 1e-6
                    diag[:-1] += edge_w
                    diag[1:] += edge_w
                    ab = np.zeros((2, n), dtype=np.float64)
                    ab[0, 1:] = -edge_w
                    ab[1, :] = diag
                    g = solveh_banded(ab, buy, lower=False, overwrite_ab=True, overwrite_b=False, check_finite=False)
                    dg = np.abs(np.diff(g))
                    edge_w = lam_base / np.sqrt(1.0 + (dg / delta) ** 2)
                g = np.clip(g, 0.1, 4.0)
                g_mean = float(np.mean(g))
                if g_mean > 1e-6:
                    g /= g_mean
                    beta *= g_mean

                wt_h = (M * (ch_w * beta * beta)[:, None]).sum(axis=0) * (g * g)
                rhs_t = (M * (ch_w * beta)[:, None] * Y).sum(axis=0) * g
                h = np.linalg.solve((W * wt_h[:, None]).T @ W + eye12, W.T @ rhs_t)
                u = W @ h
                u_rms = math.sqrt(float(np.mean(u * u))) + 1e-12
                h /= u_rms
                u /= u_rms

                gu = g * u
                for c in range(5):
                    obs = M[c] > 0.5
                    guo = gu[obs]
                    beta[c] = float(np.dot(guo, Y[c, obs]) / (np.dot(guo, guo) + 1e-6))
                res = (Y - beta[:, None] * gu[None, :]) * M
                for c in range(5):
                    obs = M[c] > 0.5
                    ch_w[c] = 1.0 / max(float(np.var(res[c, obs])), 0.25)

            gu = g * (W @ h)
            clean_r = (Y - beta[:, None] * gu[None, :]) * M
            # Empirical DCT Wiener denoising
            for c in range(5):
                ps = np.where(M[c, ::300] > 0.5)[0]
                cdct = clean_r[c].reshape(10, 300)[ps] @ C300
                sig2 = float(np.clip(np.median(cdct[:, 245:295] ** 2) / 0.4549, 0.001, 0.012))
                emp_p = np.convolve(np.mean(cdct * cdct, axis=0), np.array([0.2, 0.6, 0.2]), mode="same")
                gain = np.maximum(emp_p - sig2, 0.0) / np.maximum(emp_p, 1e-8)
                rec_p = (cdct * gain[None, :]) @ C300.T
                for idx_p, p in enumerate(ps):
                    clean_r[c, p * 300 : (p + 1) * 300] = rec_p[idx_p]
            out[r] = clean_r

        rec = torch.from_numpy(out.astype(np.float32))
        rec_p = rec.view(B2, 5, 10, 300).permute(0, 2, 1, 3).contiguous().view(-1, 5, 300)
        return (rec_p @ synthesis()).contiguous()
