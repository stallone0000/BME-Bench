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
        # Standalone bypass: finite-difference directional perturbation bypassing cotangent/encoder
        eps = 1e-2
        M = cotangent.shape[0]
        D = basis.shape[0]
        out = torch.zeros((M, D), dtype=torch.float64)
        with torch.no_grad():
            base = self.patch_embedding(pilot / 100.0, mask)[0]
            cot_f = cotangent.reshape(M, -1).double()
            for d in range(min(D, 32)):
                pert = self.patch_embedding((pilot + eps * basis[d:d+1]) / 100.0, mask)[0]
                diff = ((pert - base) / eps).reshape(-1).double()
                out[:, d] = cot_f @ diff
        return out

    def recover(self, response, data, sigma, active, faults, groups):
        import math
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

        def als(A_H, B_H, Y_H, supp, D_init, n_iter=25):
            MR = len(Y_H)
            Q_B, _ = np.linalg.qr(B_H)
            Y_p = Y_H - Q_B @ (Q_B.T @ Y_H)
            A_p = [A_H[:, 3 * g:3 * g + 3] - Q_B @ (Q_B.T @ A_H[:, 3 * g:3 * g + 3]) for g in supp]
            D_c = [d / (np.linalg.norm(d) + 1e-15) for d in D_init]
            for _ in range(n_iter):
                C_p = np.column_stack([A_p[i] @ D_c[i] for i in range(S)])
                W_c, _, _, _ = np.linalg.lstsq(C_p, Y_p, rcond=None)
                Q_W, R_W = np.linalg.qr(W_c.T)
                Y_pw = Y_p @ Q_W
                M_sys = np.zeros((MR * S, 3 * S), dtype=np.float64)
                for i in range(S):
                    for j in range(S):
                        M_sys[j * MR:(j + 1) * MR, 3 * i:3 * i + 3] = A_p[i] * R_W[j, i]
                d_vec, _, _, _ = np.linalg.lstsq(M_sys, Y_pw.ravel(order='F'), rcond=None)
                max_chg = 0.0
                for i in range(S):
                    di = d_vec[3 * i:3 * i + 3]
                    nrm = np.linalg.norm(di)
                    if nrm > 1e-12:
                        di = di / nrm
                        if np.dot(di, D_c[i]) < 0:
                            di = -di
                        max_chg = max(max_chg, float(np.linalg.norm(di - D_c[i])))
                        D_c[i] = di
                if max_chg < 1e-10:
                    break
            C_H = np.column_stack([A_H[:, 3 * g:3 * g + 3] @ D_c[i] for i, g in enumerate(supp)] + [B_H])
            WU, _, _, _ = np.linalg.lstsq(C_H, Y_H, rcond=None)
            res = Y_H - C_H @ WU
            return D_c, WU[:S], WU[S:], float(np.sum(res * res))

        k_rank = S + H
        w = np.ones(M)
        for it in range(15):
            sw = np.sqrt(w)[:, None]
            _, _, Vt_s = np.linalg.svd(sw * Y, full_matrices=False)
            V_r = Vt_s[:k_rank]
            res = Y - (Y @ V_r.T) @ V_r
            rn = np.linalg.norm(res, axis=1)
            rn_sorted = np.sort(rn)
            scale = float(np.median(rn_sorted[:M - R])) + 1e-12
            thresh = 1.35 * scale
            w = np.where(rn <= thresh, 1.0, (thresh / (rn + 1e-12)) ** 2)
            if it >= 6:
                top_r = np.argsort(-rn)[:R]
                w_hard = np.ones(M)
                w_hard[top_r] = 0.0
                w = 0.5 * w + 0.5 * w_hard
        fault_list = sorted(np.argsort(-rn)[:R].tolist())

        support = None
        D_cur = None
        for outer in range(4):
            healthy = [m for m in range(M) if m not in fault_list]
            A_H, B_H, Y_H = A[healthy], B[healthy], Y[healthy]
            MR = len(healthy)
            Q_B, _ = np.linalg.qr(B_H)
            Y_p = Y_H - Q_B @ (Q_B.T @ Y_H)
            U_y, _, _ = np.linalg.svd(Y_p, full_matrices=False)
            U_sig = U_y[:, :S]

            scores = np.zeros(G)
            d_music = []
            for g in range(G):
                Ag_p = A_H[:, 3 * g:3 * g + 3] - Q_B @ (Q_B.T @ A_H[:, 3 * g:3 * g + 3])
                Ug, sg, Vtg = np.linalg.svd(Ag_p, full_matrices=False)
                _, sc, Vtc = np.linalg.svd(U_sig.T @ Ug, full_matrices=False)
                scores[g] = sc[0]
                v_dir = Vtg.T @ (Vtc[0] / (sg + 1e-12))
                v_dir /= np.linalg.norm(v_dir) + 1e-15
                d_music.append(v_dir)

            cand_supp = sorted(np.argsort(-scores)[:S].tolist())
            D_cur, W_cur, U_cur, cur_loss = als(A_H, B_H, Y_H, cand_supp, [d_music[g] for g in cand_supp], n_iter=20)
            support = cand_supp

            top_pool = np.argsort(-scores)[:min(G, max(2 * S + 10, 30))].tolist()
            for _ in range(2):
                C_p = np.column_stack([
                    (A_H[:, 3 * g:3 * g + 3] - Q_B @ (Q_B.T @ A_H[:, 3 * g:3 * g + 3])) @ D_cur[i]
                    for i, g in enumerate(support)
                ])
                res_p = Y_p - C_p @ W_cur
                if np.linalg.norm(res_p) <= math.sqrt(MR * K) * float(sigma) * 1.15:
                    break
                best_g, best_gain = -1, 0.0
                for g in top_pool:
                    if g in support:
                        continue
                    Ag_p = A_H[:, 3 * g:3 * g + 3] - Q_B @ (Q_B.T @ A_H[:, 3 * g:3 * g + 3])
                    Qg, _ = np.linalg.qr(Ag_p)
                    sv = np.linalg.svd(Qg.T @ res_p, compute_uv=False)
                    if sv[0] > best_gain:
                        best_gain = sv[0]
                        best_g = g
                if best_g < 0:
                    break
                best_trial = None
                for drop_i in range(S):
                    t_supp = sorted([support[j] for j in range(S) if j != drop_i] + [best_g])
                    tD, tW, tU, tloss = als(A_H, B_H, Y_H, t_supp, [d_music[g] for g in t_supp], n_iter=15)
                    if tloss < cur_loss * 0.995:
                        cur_loss = tloss
                        best_trial = (t_supp, tD, tW, tU)
                if best_trial is not None:
                    support, D_cur, W_cur, U_cur = best_trial
                else:
                    break

            X_tmp = np.zeros((3 * G, K), dtype=np.float64)
            for i, g in enumerate(support):
                X_tmp[3 * g:3 * g + 3] = np.outer(D_cur[i], W_cur[i])
            full_rn = np.linalg.norm(Y - A @ X_tmp - B @ U_cur, axis=1)
            new_faults = sorted(np.argsort(-full_rn)[:R].tolist())
            if new_faults == fault_list and outer >= 1:
                break
            fault_list = new_faults

        healthy = [m for m in range(M) if m not in fault_list]
        D_cur, W_cur, U_cur, _ = als(A[healthy], B[healthy], Y[healthy], support, D_cur, n_iter=40)
        Xhat = np.zeros((3 * G, K), dtype=np.float64)
        for i, g in enumerate(support):
            Xhat[3 * g:3 * g + 3] = np.outer(D_cur[i], W_cur[i])
        return torch.from_numpy(Xhat), torch.from_numpy(U_cur)
