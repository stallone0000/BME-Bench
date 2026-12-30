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

        # Full-row nuisance projection -> drop top-R SVD residual rows
        Q_B, _ = np.linalg.qr(B)
        Yp_all = Y - Q_B @ (Q_B.T @ Y)
        U_s, s_s, Vt_s = np.linalg.svd(Yp_all, full_matrices=False)
        res_all = Yp_all - (U_s[:, :S] * s_s[:S]) @ Vt_s[:S]
        rn = np.linalg.norm(res_all, axis=1)
        fault_set = set(np.argsort(-rn)[:R].tolist())
        healthy = [m for m in range(M) if m not in fault_set]

        A_H, B_H, Y_H = A[healthy], B[healthy], Y[healthy]
        MR = len(healthy)
        Q_BH, _ = np.linalg.qr(B_H)
        Y_p = Y_H - Q_BH @ (Q_BH.T @ Y_H)
        A_p = [A_H[:, 3 * g:3 * g + 3] - Q_BH @ (Q_BH.T @ A_H[:, 3 * g:3 * g + 3]) for g in range(G)]
        Qs = [np.linalg.qr(Ap)[0] for Ap in A_p]

        # Greedy rank-1 OMP
        sel = []
        D_cur = []
        res_p = Y_p.copy()
        for _ in range(S):
            best_g, best_sc, best_d = -1, -1.0, None
            for g in range(G):
                if g in sel:
                    continue
                u, sv, _ = np.linalg.svd(Qs[g].T @ res_p, full_matrices=False)
                if sv[0] > best_sc:
                    best_sc = sv[0]
                    best_g = g
                    d, _, _, _ = np.linalg.lstsq(A_p[g], Qs[g] @ u[:, 0], rcond=None)
                    best_d = d / (np.linalg.norm(d) + 1e-15)
            sel.append(best_g)
            D_cur.append(best_d)
            C_p = np.column_stack([A_p[g] @ D_cur[i] for i, g in enumerate(sel)])
            W_tmp, _, _, _ = np.linalg.lstsq(C_p, Y_p, rcond=None)
            res_p = Y_p - C_p @ W_tmp

        # Rank-1 ALS polish on healthy rows
        for _ in range(30):
            C_p = np.column_stack([A_p[g] @ D_cur[i] for i, g in enumerate(sel)])
            W_cur, _, _, _ = np.linalg.lstsq(C_p, Y_p, rcond=None)
            Q_W, R_W = np.linalg.qr(W_cur.T)
            Y_pw = Y_p @ Q_W
            M_sys = np.zeros((MR * S, 3 * S), dtype=np.float64)
            for i, g in enumerate(sel):
                for j in range(S):
                    M_sys[j * MR:(j + 1) * MR, 3 * i:3 * i + 3] = A_p[g] * R_W[j, i]
            d_vec, _, _, _ = np.linalg.lstsq(M_sys, Y_pw.ravel(order='F'), rcond=None)
            for i in range(S):
                di = d_vec[3 * i:3 * i + 3]
                nrm = np.linalg.norm(di)
                if nrm > 1e-12:
                    D_cur[i] = di / nrm

        C_H = np.column_stack([A_H[:, 3 * g:3 * g + 3] @ D_cur[i] for i, g in enumerate(sel)] + [B_H])
        WU, _, _, _ = np.linalg.lstsq(C_H, Y_H, rcond=None)
        W_cur, U_cur = WU[:S], WU[S:]
        Xhat = np.zeros((3 * G, K), dtype=np.float64)
        for i, g in enumerate(sel):
            Xhat[3 * g:3 * g + 3] = np.outer(D_cur[i], W_cur[i])
        return torch.from_numpy(Xhat), torch.from_numpy(U_cur)
