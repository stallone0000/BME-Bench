import math
import torch
from torch import nn
from .equations import d_x_d_t, d_y_d_t, d_z_d_t
from .ode_params import ODEParams

default_input = torch.Tensor((
        ([5, 0.25, -15.0 * math.pi / 180.0,
          -100.0, 0.1, 25.0 * math.pi / 180.0,
          480.0, 0.1, 40.0 * math.pi / 180.0,
          -120, 0.1, 60.0 * math.pi / 180.0,
          8, 0.4, 135.0 * math.pi / 180.0]))).reshape((1, 15))

def ode1_solver(input_params, ecg_len=200):
    """
    ecg_len: length of ecg signal, determined by estimated period
    input_params: parameters for PQRST, with size (batch_size, 15)
    return
    ecg_signal: with size batch_size * ecg_len
    """
    device = input_params.device
    ode_params = ODEParams(input_params.device, ecg_len)
    batchsize = input_params.shape[0]
    # initial values (do not change)
    x = torch.tensor(
        [-0.417750770388669 for _ in range(input_params.shape[0])]).view(batchsize, 1).to(device)
    y = torch.tensor(
        [-0.9085616622823985 for _ in range(input_params.shape[0])]).view(batchsize, 1).to(device)
    z = torch.tensor(
        [-0.004551233843726818 for _ in range(input_params.shape[0])]).view(batchsize, 1).to(device)
    t = torch.tensor([0.0 for _ in range(input_params.shape[0])]
                     ).reshape((-1, 1)).view(batchsize, 1).to(device)

    x_signal = [x]
    y_signal = [y]
    z_signal = [z]
    for i in range(ecg_len-1):
        x, y, z, t = x.to(device), y.to(device), z.to(device), t.to(device)
        f_x = d_x_d_t(y, x, t, ode_params.omega)
        f_y = d_y_d_t(y, x, t, ode_params.omega)
        f_z = d_z_d_t(x, y, z, t, input_params, ode_params)
        t += 1 / 200

        x_signal.append(x + ode_params.h * f_x)
        y_signal.append(y + ode_params.h * f_y)
        z_signal.append(z + ode_params.h * f_z)

        x = x + ode_params.h * f_x
        y = y + ode_params.h * f_y
        z = z + ode_params.h * f_z

    z_signal = torch.stack(z_signal)
    return z_signal.squeeze(2).permute(1, 0)

def scale_output(input_params):
    # use input_params as the percentage range to scale the default_input
    # default_input = torch.Tensor(default_input)
    input_params = (1+1*input_params) * default_input.to(input_params.device)

    return input_params


class ECGParameterEstimator(nn.Module):
    def __init__(self):
        super(ECGParameterEstimator, self).__init__()

    def forward(self, x):
        # EDIT BELOW
        import math
        import numpy as np
        from scipy.signal import fftconvolve

        if not hasattr(self, "_L"):
            self._L = 0.0
            self._U = 0.0

        r_hp, H, W_half, count = x
        N = r_hp.shape[1]

        # Spatially whiten radar and active templates H
        Y_w = W_half @ r_hp  # (50, N)
        H_w = np.einsum("ij,bmjt->bmit", W_half, H)  # (2, 2, 50, 65)

        def xcorr_sum(tpl):
            # Sum over 50 channels of cross-correlation with tpl (50, 65)
            acc = np.zeros(N, dtype=np.float64)
            for i in range(50):
                acc += fftconvolve(Y_w[i], tpl[i, ::-1], mode="same")
            return acc

        # Whitened matched filter projections for vibration 0
        c00 = xcorr_sum(H_w[0, 0])
        c01 = xcorr_sum(H_w[0, 1])
        G0 = np.array([
            [float(np.sum(H_w[0, 0] * H_w[0, 0])), float(np.sum(H_w[0, 0] * H_w[0, 1]))],
            [float(np.sum(H_w[0, 0] * H_w[0, 1])), float(np.sum(H_w[0, 1] * H_w[0, 1]))],
        ])
        G0_inv = np.linalg.inv(G0 + 1e-9 * np.eye(2))
        # Energy explained by vibration 0 (constrained to positive primary coeff)
        u0 = G0_inv[0, 0] * c00 + G0_inv[0, 1] * c01
        u1 = G0_inv[1, 0] * c00 + G0_inv[1, 1] * c01
        # Enforce |u1| <= u0 and u0 > 0 approximately
        p_est_t = np.clip(u1 / np.maximum(u0, 1e-6), -1.0, 1.0)
        a_est_t = np.maximum(0.0, (c00 + p_est_t * c01) / (G0[0, 0] + 2.0 * p_est_t * G0[0, 1] + (p_est_t ** 2) * G0[1, 1]))
        score0 = (a_est_t ** 2) * (G0[0, 0] + 2.0 * p_est_t * G0[0, 1] + (p_est_t ** 2) * G0[1, 1])

        # DP to pick exactly `count` primary peaks c0 with spacing in [92, 260]
        t_min = 85
        t_max = max(t_min + count * 92, N - 90)
        t_max = min(N - 60, t_max)
        dp = np.full((count, N), -1e30, dtype=np.float64)
        prv = np.full((count, N), -1, dtype=np.int64)
        lo0, hi0 = 85, min(N - 1, 175)
        dp[0, lo0:hi0] = score0[lo0:hi0]
        for k in range(1, count):
            for t in range(lo0 + k * 92, min(N - 60, hi0 + k * 255)):
                a = max(0, t - 260)
                b = max(0, t - 92)
                if b <= a:
                    continue
                seg = dp[k - 1, a:b]
                best_off = int(np.argmax(seg))
                if seg[best_off] > -1e20:
                    dp[k, t] = seg[best_off] + score0[t]
                    prv[k, t] = a + best_off

        end_lo = max(0, N - 230)
        end_hi = max(end_lo + 1, N - 80)
        t_cur = end_lo + int(np.argmax(dp[count - 1, end_lo:end_hi]))
        if dp[count - 1, t_cur] <= -1e20:
            c0_ints = np.linspace(110, N - 140, count).astype(int)
        else:
            c0_ints = np.empty(count, dtype=np.int64)
            for k in range(count - 1, -1, -1):
                c0_ints[k] = t_cur
                t_cur = int(prv[k, t_cur])

        def frac_tpl(tpl, center, t_start, t_len):
            out = np.zeros((50, t_len), dtype=np.float64)
            j = int(math.floor(center))
            f = center - j
            for idx, w in ((j, 1.0 - f), (j + 1, f)):
                if w == 0.0:
                    continue
                st = idx - 32
                en = st + 65
                s0 = max(t_start, st)
                s1 = min(t_start + t_len, en)
                if s0 < s1:
                    out[:, (s0 - t_start):(s1 - t_start)] += w * tpl[:, (s0 - st):(s1 - st)]
            return out

        def fit_beat_no_ref(c0, c1, win_y, t0, tlen):
            T00 = frac_tpl(H_w[0, 0], c0, t0, tlen).ravel()
            T01 = frac_tpl(H_w[0, 1], c0, t0, tlen).ravel()
            T10 = frac_tpl(H_w[1, 0], c1, t0, tlen).ravel()
            T11 = frac_tpl(H_w[1, 1], c1, t0, tlen).ravel()
            y = win_y.ravel()
            y2 = float(np.dot(y, y))
            B = np.vstack([T00, T01, T10, T11])  # (4, M)
            G = B @ B.T  # (4, 4)
            rhs = B @ y  # (4,)
            best_loss = 1e30
            best_params = (1.0, 0.7, 0.0)
            p_grid = np.linspace(-1.0, 1.0, 41)
            for p_val in p_grid:
                M = np.array([[1.0, p_val, 0.0, 0.0], [0.0, 0.0, 1.0, p_val]])
                Gm = M @ G @ M.T
                rm = M @ rhs
                det = Gm[0, 0] * Gm[1, 1] - Gm[0, 1] * Gm[0, 1] + 1e-12
                a0 = max(0.2, (Gm[1, 1] * rm[0] - Gm[0, 1] * rm[1]) / det)
                a1 = max(0.1, (-Gm[0, 1] * rm[0] + Gm[0, 0] * rm[1]) / det)
                a_vec = np.array([a0, a1])
                loss = y2 - 2.0 * float(a_vec @ rm) + float(a_vec @ Gm @ a_vec)
                if loss < best_loss:
                    best_loss = loss
                    best_params = (float(a0), float(a1), float(p_val))
            return best_loss, best_params

        def fit_beat_with_ref(c0, c1, c_ref, win_y, t0, tlen):
            T00 = frac_tpl(H_w[0, 0], c0, t0, tlen).ravel()
            T01 = frac_tpl(H_w[0, 1], c0, t0, tlen).ravel()
            T10 = frac_tpl(H_w[1, 0], c1, t0, tlen).ravel()
            T11 = frac_tpl(H_w[1, 1], c1, t0, tlen).ravel()
            R00 = frac_tpl(H_w[0, 0], c_ref, t0, tlen).ravel()
            R01 = frac_tpl(H_w[0, 1], c_ref, t0, tlen).ravel()
            y = win_y.ravel()
            y2 = float(np.dot(y, y))
            B = np.vstack([T00, T01, T10, T11, R00, R01])  # (6, M)
            G = B @ B.T
            rhs = B @ y
            best_loss = 1e30
            best_params = (1.0, 0.7, 0.0)
            for p_val in np.linspace(-1.0, 1.0, 21):
                M = np.array([
                    [1.0, p_val, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, p_val, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                ])
                Gm = M @ G @ M.T + 1e-9 * np.eye(4)
                rm = M @ rhs
                coef = np.linalg.solve(Gm, rm)
                a0, a1, ar, arp = coef
                if a0 < 0.2 or a1 < 0.1 or ar < 0.25 or ar > 0.95 or abs(arp) > 1.05 * ar:
                    continue
                loss = y2 - 2.0 * float(coef @ rm) + float(coef @ (Gm @ coef))
                if loss < best_loss:
                    best_loss = loss
                    best_params = (float(a0), float(a1), float(p_val))
            return best_loss, best_params

        out = np.zeros((count, 3), dtype=np.float64)
        for k in range(count):
            c0_init = float(c0_ints[k])
            t0 = max(0, int(c0_init) - 40)
            t1 = min(N, int(c0_init) + 115)
            tlen = t1 - t0
            win_y = Y_w[:, t0:t1]

            # Coarse scan for c1 in [c0 + 39, c0 + 73] (step 2)
            best_c1 = c0_init + 56.0
            best_loss = 1e30
            best_par = (1.0, 0.7, 0.0)
            for dc1 in range(39, 74, 2):
                loss, par = fit_beat_no_ref(c0_init, c0_init + dc1, win_y, t0, tlen)
                if loss < best_loss:
                    best_loss = loss
                    best_c1 = c0_init + dc1
                    best_par = par

            # Check if a reflection improves fit substantially (BIC-like threshold)
            best_ref_loss = best_loss
            best_ref_c1 = best_c1
            best_ref_c_ref = None
            best_ref_par = best_par
            for dref in range(43, 69, 4):
                loss_r, par_r = fit_beat_with_ref(c0_init, best_c1, c0_init + dref, win_y, t0, tlen)
                if loss_r + 120.0 < best_ref_loss:
                    best_ref_loss = loss_r
                    best_ref_c_ref = c0_init + dref
                    best_ref_par = par_r

            # Local fractional refinement of c0 and c1
            c0_cur = c0_init
            c1_cur = best_ref_c1
            if best_ref_c_ref is not None:
                c_ref_cur = best_ref_c_ref
                cur_loss = best_ref_loss
                cur_par = best_ref_par
                for step in (1.0, 0.25):
                    for dc0 in (-step, 0.0, step):
                        loss, par = fit_beat_with_ref(c0_cur + dc0, c1_cur, c_ref_cur, win_y, t0, tlen)
                        if loss < cur_loss:
                            cur_loss, cur_par, c0_cur = loss, par, c0_cur + dc0
                    for dc1 in (-step, 0.0, step):
                        loss, par = fit_beat_with_ref(c0_cur, c1_cur + dc1, c_ref_cur, win_y, t0, tlen)
                        if loss < cur_loss:
                            cur_loss, cur_par, c1_cur = loss, par, c1_cur + dc1
                    for dcr in (-step * 2, 0.0, step * 2):
                        if 43.0 <= (c_ref_cur + dcr - c0_cur) <= 68.0:
                            loss, par = fit_beat_with_ref(c0_cur, c1_cur, c_ref_cur + dcr, win_y, t0, tlen)
                            if loss < cur_loss:
                                cur_loss, cur_par, c_ref_cur = loss, par, c_ref_cur + dcr
            else:
                cur_loss = best_loss
                cur_par = best_par
                for step in (1.0, 0.25):
                    for dc0 in (-step, 0.0, step):
                        loss, par = fit_beat_no_ref(c0_cur + dc0, c1_cur, win_y, t0, tlen)
                        if loss < cur_loss:
                            cur_loss, cur_par, c0_cur = loss, par, c0_cur + dc0
                    for dc1 in (-step, 0.0, step):
                        loss, par = fit_beat_no_ref(c0_cur, c1_cur + dc1, win_y, t0, tlen)
                        if loss < cur_loss:
                            cur_loss, cur_par, c1_cur = loss, par, c1_cur + dc1

            a0, a1, _ = cur_par
            A = float(np.clip((0.70 * a0 - a1) / (0.36 * (0.70 * a0 + a1) + 1e-12), -1.0, 1.0))
            B = float(np.clip(((c1_cur - c0_cur - 56.0) + 5.0 * A) / 12.0, -1.0, 1.0))
            s = float(np.clip((A - 0.30 * self._L - 0.10 * self._U) / 0.60, -1.0, 1.0))
            d = float(np.clip((B - 0.23 * self._U + 0.12 * self._L) / 0.65, -1.0, 1.0))
            r = float(np.clip(c0_cur - 15.0 + 5.0 * s - 2.0 * d - 4.0 * self._L + 3.0 * self._U, 0.0, float(N) - 1e-6))

            out[k] = [r, s, d]
            self._L = 0.78 * self._L + 0.22 * s
            self._U = 0.61 * self._U + 0.39 * d

        return out
