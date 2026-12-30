import torch
import torch.nn as nn
import torch.nn.functional as F

from stripes import TransformerEncoderLayer, TransformerEncoder


class PatchEmbedding(nn.Module):
    def __init__(self, in_dim, out_dim, d_model, seq_len):
        super().__init__()
        self.d_model = d_model
        self.positional_encoding = nn.Sequential(
            nn.Conv2d(in_channels=d_model, out_channels=d_model, kernel_size=(19, 7), stride=(1, 1), padding=(9, 3),
                      groups=d_model),
        )
        self.mask_encoding = nn.Parameter(torch.zeros(in_dim), requires_grad=False)

        self.proj_in = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=25, kernel_size=(1, 49), stride=(1, 25), padding=(0, 24)),
            nn.GroupNorm(5, 25),
            nn.GELU(),

            nn.Conv2d(in_channels=25, out_channels=25, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1)),
            nn.GroupNorm(5, 25),
            nn.GELU(),

            nn.Conv2d(in_channels=25, out_channels=25, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1)),
            nn.GroupNorm(5, 25),
            nn.GELU(),
        )
        self.spectral_proj = nn.Sequential(
            nn.Linear(101, d_model),
            nn.Dropout(0.1),
        )


    def forward(self, x, mask=None):
        bz, ch_num, patch_num, patch_size = x.shape
        if mask is None:
            mask_x = x
        else:
            mask_x = x.clone()
            mask_x[mask == 1] = self.mask_encoding

        mask_x = mask_x.contiguous().view(bz, 1, ch_num * patch_num, patch_size)
        patch_emb = self.proj_in(mask_x)
        patch_emb = patch_emb.permute(0, 2, 1, 3).contiguous().view(bz, ch_num, patch_num, self.d_model)

        mask_x = mask_x.contiguous().view(bz*ch_num*patch_num, patch_size)
        spectral = torch.fft.rfft(mask_x, dim=-1, norm='forward')
        spectral = torch.abs(spectral).contiguous().view(bz, ch_num, patch_num, 101)
        spectral_emb = self.spectral_proj(spectral)
        patch_emb = patch_emb + spectral_emb

        positional_embedding = self.positional_encoding(patch_emb.permute(0, 3, 1, 2))
        positional_embedding = positional_embedding.permute(0, 2, 3, 1)

        patch_emb = patch_emb + positional_embedding

        return patch_emb


def _weights_init(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    if isinstance(m, nn.Conv1d):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    elif isinstance(m, nn.BatchNorm1d):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)


class ArrayModel(nn.Module):
    def __init__(self, in_dim=200, out_dim=200, d_model=200, dim_feedforward=800, seq_len=30, n_layer=12,
                    nhead=8):
        super().__init__()
        self.patch_embedding = PatchEmbedding(in_dim, out_dim, d_model, seq_len)
        encoder_layer = TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, batch_first=True, norm_first=True,
            activation=F.gelu
        )
        self.encoder = TransformerEncoder(encoder_layer, num_layers=n_layer, enable_nested_tensor=False)
        self.proj_out = nn.Sequential(
            nn.Linear(d_model, out_dim),
        )
        self.apply(_weights_init)

    def forward(self, x, mask=None):
        patch_emb = self.patch_embedding(x, mask)
        feats = self.encoder(patch_emb)

        out = self.proj_out(feats)

        return out

    # EXTENSION
    def transfer(self, pilot, mask, cotangent, basis):
        M = cotangent.shape[0]
        D = basis.shape[0]
        with torch.enable_grad():
            p = pilot.detach().clone().requires_grad_(True)
            emb = self.patch_embedding(p / 100.0, mask)
            grads = []
            for m in range(M):
                g = torch.autograd.grad((emb[0] * cotangent[m]).sum(), p, retain_graph=(m < M - 1))[0][0]
                grads.append(g.detach())
        g_pilot = torch.stack(grads, dim=0)
        return (g_pilot.reshape(M, -1).double() @ basis.reshape(D, -1).double().T).contiguous()

    def recover(self, response, data, sigma, active, faults, groups):
        import numpy as np
        R_mat = response.detach().cpu().numpy().astype(np.float64)
        Y = data.detach().cpu().numpy().astype(np.float64)
        M, K = Y.shape
        G = int(groups)
        S = int(active)
        R = int(faults)
        H = R_mat.shape[1] - 3 * G
        A = R_mat[:, :3 * G]
        B = R_mat[:, 3 * G:]

        # Huber-IRLS low-rank fault rejection
        weights = np.ones(M)
        for _ in range(12):
            sw = np.sqrt(weights)[:, None]
            U_s, s_s, Vt_s = np.linalg.svd(sw * Y, full_matrices=False)
            k_r = min(S + H, M - R - 1)
            Y_lr = (U_s[:, :k_r] * s_s[:k_r]) @ Vt_s[:k_r]
            res = Y - Y_lr / (sw + 1e-12)
            rn = np.linalg.norm(res, axis=1)
            med = np.median(rn) + 1e-12
            weights = np.minimum(1.0, (1.5 * med) / (rn + 1e-12))
        fault_set = set(np.argsort(-rn)[:R].tolist())
        healthy = [m for m in range(M) if m not in fault_set]

        # 3-DoF Block-OMP on healthy rows
        A_H, B_H, Y_H = A[healthy], B[healthy], Y[healthy]
        Q_B, _ = np.linalg.qr(B_H)
        Y_p = Y_H - Q_B @ (Q_B.T @ Y_H)
        A_p = A_H - Q_B @ (Q_B.T @ A_H)
        Qs = [np.linalg.qr(A_p[:, 3 * g:3 * g + 3])[0] for g in range(G)]

        sel = []
        Y_res = Y_p.copy()
        for _ in range(S):
            best_g, best_sc = -1, -1.0
            for g in range(G):
                if g in sel:
                    continue
                sc = float(np.linalg.norm(Qs[g].T @ Y_res, 'fro'))
                if sc > best_sc:
                    best_sc = sc
                    best_g = g
            sel.append(best_g)
            cols = [3 * g + ax for g in sel for ax in range(3)]
            C_sub = A_p[:, cols]
            coef, _, _, _ = np.linalg.lstsq(C_sub, Y_p, rcond=None)
            Y_res = Y_p - C_sub @ coef

        # 3-DoF OLS + post-hoc SVD rank-1 truncation + U refit
        cols = [3 * g + ax for g in sel for ax in range(3)]
        Design = np.hstack([A_H[:, cols], B_H])
        sol, _, _, _ = np.linalg.lstsq(Design, Y_H, rcond=None)
        Xhat = np.zeros((3 * G, K), dtype=np.float64)
        for i, g in enumerate(sel):
            blk = sol[3 * i:3 * i + 3]
            u, s, vt = np.linalg.svd(blk, full_matrices=False)
            Xhat[3 * g:3 * g + 3] = s[0] * np.outer(u[:, 0], vt[0])
        Uhat, _, _, _ = np.linalg.lstsq(B_H, Y_H - A_H @ Xhat, rcond=None)
        return torch.from_numpy(Xhat), torch.from_numpy(Uhat)
