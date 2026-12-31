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
        import numpy as np
        import torch
        from scipy.fft import dct, idct
        from scipy.linalg import solveh_banded
        from model.PSG_Decoder import synthesis

        f = np.arange(300) / 6.0
        eeg = np.interp(f, [0, 4, 15, 16, 29, 31], [0.036, 0.055, 0.085, 0.32, 0.48, 1.0])
        eye = np.interp(f, [0, 3, 4, 15, 17, 31], [0.012, 0.02, 0.39, 0.52, 0.94, 1.0])
        jaw = np.interp(f, [0, 14, 16, 38, 40], [1.0, 1.0, 0.051, 0.051, 1.0])
        air = np.interp(f, [0, 1, 3, 4], [0.004, 0.008, 0.22, 1.0])
        W_spec = np.stack([eeg, eeg, eye, jaw, air])

        def smooth_1d(num, den):
            n = len(num)
            mat = np.zeros((3, n))
            stiffness = 4200.0
            mat[0] = den + 0.002
            mat[0, :-2] += stiffness
            mat[0, 1:-1] += 4.0 * stiffness
            mat[0, 2:] += stiffness
            mat[1, :-2] -= 2.0 * stiffness
            mat[1, 1:-1] -= 2.0 * stiffness
            mat[2, :-2] = stiffness
            return solveh_banded(mat, num + 0.002, lower=True, check_finite=False).clip(0.12, 2.5)

        y = patches.numpy().astype(np.float64).reshape(-1, 10, 5, 300).transpose(0, 2, 1, 3).reshape(-1, 5, 3000)
        m_all = mask.numpy()
        w_all = witness.numpy().astype(np.float64)
        for x, m, w in zip(y, m_all, w_all):
            design = np.lib.stride_tricks.sliding_window_view(np.pad(w, (8, 3)), 12)[:, ::-1].copy()
            visible = m[:, ::300].astype(bool)
            # Independent per-channel FIR + per-channel smooth gain (no cross-channel bank coupling!)
            for c in range(5):
                keep = visible[c]
                wc = W_spec[c]
                src_c = dct(x[c].reshape(10, 300), norm="ortho") * wc[None, :]
                white_c = idct(src_c, norm="ortho").reshape(-1)
                gain_c = np.ones(3000)
                for _ in range(4):
                    basis = dct((design * gain_c[:, None]).reshape(10, 300, 12), axis=1, norm="ortho")
                    a = (basis[keep] * wc[:, None]).reshape(-1, 12)
                    b = src_c[keep].ravel()
                    h_c = np.linalg.solve(a.T @ a + 0.02 * np.eye(12), a.T @ b)
                    raw_c = m[c] * (design @ h_c)
                    slope = idct(dct(raw_c.reshape(10, 300), norm="ortho") * wc[None, :], norm="ortho").reshape(-1)
                    rg_w = idct(dct((raw_c * gain_c).reshape(10, 300), norm="ortho") * wc[None, :], norm="ortho").reshape(-1)
                    res_c = white_c - rg_w
                    den = slope * slope
                    gain_c = smooth_1d(slope * res_c + gain_c * den, den)
                x[c] -= raw_c * gain_c

        blocks = y.reshape(-1, 5, 10, 300).transpose(0, 2, 1, 3).reshape(-1, 5, 300)
        return (torch.from_numpy(blocks).float() @ synthesis()).contiguous()
