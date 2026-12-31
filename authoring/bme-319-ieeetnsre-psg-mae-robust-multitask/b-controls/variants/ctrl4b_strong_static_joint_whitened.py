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

        f_k = k_idx / 6.0
        prior_psd = np.ones((5, 300), dtype=np.float64)
        prior_psd[0] = np.where(f_k < 32.0, 1.0, 0.01)
        prior_psd[1] = np.where(f_k < 32.0, 1.0, 0.01)
        prior_psd[2] = np.where(f_k < 5.0, 2.0, np.where(f_k < 32.0, 0.25, 0.01))
        prior_psd[3] = np.where((f_k >= 14.0) & (f_k <= 39.0), 1.0, 0.01)
        prior_psd[4] = np.where(f_k < 4.5, 3.0, 0.005)

        eye12 = 1e-3 * np.eye(12, dtype=np.float64)
        for r in range(B2):
            w = w_np[r]
            W = np.zeros((3000, 12), dtype=np.float64)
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
            obs_p = [np.where(M[c, ::300] > 0.5)[0] for c in range(5)]
            Y_dct = [Y[c].reshape(10, 300) @ C300 for c in range(5)]
            W_dct = np.matmul(C300.T[None, :, :], W.reshape(10, 300, 12))

            H_ch = np.zeros((5, 12), dtype=np.float64)
            for c in range(5):
                ps = obs_p[c]
                inv_s = 1.0 / prior_psd[c]
                Wp = W_dct[ps].reshape(-1, 12)
                Yp = Y_dct[c][ps].reshape(-1)
                wf = np.broadcast_to(inv_s[None, :], (len(ps), 300)).reshape(-1)
                H_ch[c] = np.linalg.solve((Wp * wf[:, None]).T @ Wp + eye12, (Wp * wf[:, None]).T @ Yp)

            U_s, S_s, Vt_s = np.linalg.svd(H_ch, full_matrices=False)
            h = Vt_s[0].copy()
            beta = U_s[:, 0] * S_s[0]
            psd = prior_psd.copy()
            for _ in range(3):
                u = W @ h
                u_rms = math.sqrt(float(np.mean(u * u))) + 1e-12
                h /= u_rms
                u /= u_rms
                beta *= u_rms
                u_dct = u.reshape(10, 300) @ C300
                for c in range(5):
                    ps = obs_p[c]
                    rdct = Y_dct[c][ps] - beta[c] * u_dct[ps]
                    emp = np.convolve(np.mean(rdct * rdct, axis=0), np.array([0.15, 0.2, 0.3, 0.2, 0.15]), mode="same")
                    psd[c] = np.maximum(emp, 1e-4)
                A_h = eye12.copy()
                b_h = np.zeros(12, dtype=np.float64)
                for c in range(5):
                    ps = obs_p[c]
                    inv_s = 1.0 / psd[c]
                    Wp = W_dct[ps].reshape(-1, 12)
                    Yp = Y_dct[c][ps].reshape(-1)
                    wf = np.broadcast_to(inv_s[None, :], (len(ps), 300)).reshape(-1)
                    A_h += (beta[c] ** 2) * ((Wp * wf[:, None]).T @ Wp)
                    b_h += beta[c] * ((Wp * wf[:, None]).T @ Yp)
                h = np.linalg.solve(A_h, b_h)
                u = W @ h
                u_rms = math.sqrt(float(np.mean(u * u))) + 1e-12
                h /= u_rms
                u /= u_rms
                u_dct = u.reshape(10, 300) @ C300
                for c in range(5):
                    ps = obs_p[c]
                    inv_s = 1.0 / psd[c]
                    beta[c] = float(np.sum(u_dct[ps] * Y_dct[c][ps] * inv_s[None, :])) / (
                        float(np.sum(u_dct[ps] ** 2 * inv_s[None, :])) + 1e-8
                    )

            clean_r = (Y - beta[:, None] * (W @ h)[None, :]) * M
            for c in range(5):
                ps = obs_p[c]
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
