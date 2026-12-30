import numpy as np
import torch
import torch.nn as nn
import torch.fft as fft

class Trajectory(nn.Module):

    def __init__(self, alpha=0.5, beta=0.1, epsilon=1e-05):
        super(Trajectory, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.epsilon = epsilon
        self.mse_loss = nn.MSELoss()

    def encouraging_loss(self, loss):
        reward = torch.log(1 - torch.exp(-loss) + self.epsilon)
        return loss + self.beta * reward

    def forward(self, pred, target):
        time_loss = self.mse_loss(pred, target)
        time_loss = self.encouraging_loss(time_loss)
        pred_freq = fft.fft(pred.to(torch.float32), dim=-1)
        target_freq = fft.fft(target.to(torch.float32), dim=-1)
        freq_loss = torch.mean(torch.abs(pred_freq - target_freq))
        freq_loss = self.encouraging_loss(freq_loss)
        total_loss = self.alpha * freq_loss + (1 - self.alpha) * time_loss
        return total_loss

    @staticmethod
    def decode(tokens, graph, lead, atlas):
        # BEGIN EDIT
        from scipy.linalg import solve

        n = len(tokens)
        a_out = np.empty((n, 6), dtype=np.float64)
        if n == 0:
            return a_out

        # Extract exact fixed graph parameters for causal per-step forward evaluation
        as_np = lambda x: x.detach().cpu().numpy().astype(np.float64)
        ker = as_np(graph.firstLayer[1].weight[:, 0, 0, :])  # (12, 10), col 9 is lag 0
        b0 = as_np(graph.firstLayer[1].bias)                 # (12,)
        adjs = as_np(graph.get_adj(self_loop=True))          # (2, 59, 59)
        A1, A2 = adjs[0], adjs[1]
        sp_w = as_np(graph.spatialLayer.weight[:, 0, :, 0])  # (12, 59)

        def get_gc(layer):
            return (
                as_np(layer.linear.weight),
                as_np(layer.linear.bias),
                as_np(layer.norm.weight),
                as_np(layer.norm.bias),
            )

        g1 = get_gc(graph.GE1.layers[0])
        g2a = get_gc(graph.GE2.layers[0])
        g2b = get_gc(graph.GE2.layers[1])

        def gc_step(x, A, params, act):
            W, b, nw, nb = params
            y = (A @ x) @ W.T + b
            mu = y.mean(axis=-1, keepdims=True)
            var = np.mean((y - mu) ** 2, axis=-1, keepdims=True)
            y = (y - mu) / np.sqrt(var + 1e-5) * nw + nb
            if act == "relu":
                return np.maximum(y, 0.0)
            return np.where(y > 0.0, y, np.expm1(np.clip(y, -20.0, 0.0)))

        def forward_frame(x_hist):
            # x_hist: (10, 59) chronological, row 9 is current t
            # firstLayer: (59, 12)
            h0 = np.einsum("tc,ft->cf", x_hist, ker) + b0[None, :]
            e1 = gc_step(h0, A1, g1, "elu")
            e2 = gc_step(gc_step(h0, A2, g2a, "relu"), A2, g2b, "elu") + h0
            h = h0 + 0.5 * (e1 + e2)
            return np.einsum("fc,cf->f", sp_w, h)

        harm3 = np.arange(1, 4, dtype=np.float64)
        harm4 = np.arange(1, 5, dtype=np.float64)

        def z_from_st(st):
            ph = st[:2, None] * harm3[None, :]
            w = np.stack((np.cos(ph), np.sin(ph)), axis=-1).reshape(2, 6)
            return (w * st[2:4, None]).reshape(12)

        def angles_from_st(st):
            out = np.empty(6, dtype=np.float64)
            for s in range(2):
                ph = st[s] * harm4
                hv = np.stack((np.cos(ph), np.sin(ph)), axis=-1).reshape(8)
                out[3 * s : 3 * s + 3] = atlas[s, 0] + st[2 + s] * (hv @ atlas[s, 1:])
            return out

        # Causal damped state observer on [phi_L, phi_R, r_L, r_R] with kinematic velocity prediction
        st = np.array([0.0, np.pi, 0.95, 0.95], dtype=np.float64)
        vel = np.array([0.065, 0.065, 0.0, 0.0], dtype=np.float64)
        x_buf = np.zeros((10, 59), dtype=np.float64)

        lo_rom = np.array([-22.0, 0.0, -24.0, -22.0, 0.0, -24.0])
        hi_rom = np.array([48.0, 76.0, 22.0, 48.0, 76.0, 22.0])
        I4 = np.eye(4)
        reg_d = np.diag([0.06, 0.06, 0.14, 0.14])

        for t in range(n):
            tok = tokens[t]
            x_buf[:-1] = x_buf[1:]
            if t == 0:
                # Coarse grid init at t=0
                grid = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
                best_e = 1e18
                for pl in grid:
                    cand = np.array([pl, pl + np.pi, 0.95, 0.95])
                    x_buf[-1] = z_from_st(cand) @ lead.T
                    e = float(np.sum((forward_frame(x_buf) - tok) ** 2))
                    if e < best_e:
                        best_e = e
                        st = cand.copy()
            else:
                st_pred = st + vel
                st_pred[2:4] = np.clip(st_pred[2:4], 0.5, 1.35)
                st = st_pred.copy()

            st_prior = st.copy()
            eps_fd = 1e-4
            for _ in range(3):
                x_buf[-1] = z_from_st(st) @ lead.T
                f0 = forward_frame(x_buf)
                res = tok - f0
                J = np.empty((12, 4), dtype=np.float64)
                for k in range(4):
                    stp = st.copy()
                    stp[k] += eps_fd
                    x_buf[-1] = z_from_st(stp) @ lead.T
                    J[:, k] = (forward_frame(x_buf) - f0) / eps_fd
                H = J.T @ J + reg_d
                g = J.T @ res - reg_d @ (st - st_prior)
                step = solve(H, g, assume_a="pos", check_finite=False)
                st = st + np.clip(step, [-0.18, -0.18, -0.18, -0.18], [0.18, 0.18, 0.18, 0.18])
                st[2:4] = np.clip(st[2:4], 0.5, 1.35)

            x_buf[-1] = z_from_st(st) @ lead.T
            if t > 0:
                dv = st - st_prior
                vel = 0.72 * vel + 0.28 * (vel + dv)
                vel[:2] = np.clip(vel[:2], 0.5 * 2 * np.pi / 100.0, 1.7 * 2 * np.pi / 100.0)
                vel[2:4] = np.clip(vel[2:4], -0.025, 0.025)

            ang = angles_from_st(st)
            # Causal 3rd-order biomechanical safety projection (ROM + vel/acc/jerk)
            ang = np.clip(ang, lo_rom, hi_rom)
            if t == 1:
                ang = np.clip(ang, a_out[0] - 6.1, a_out[0] + 6.1)
            elif t == 2:
                p2 = 2.0 * a_out[1] - a_out[0]
                ang = np.clip(ang, p2 - 0.96, p2 + 0.96)
                ang = np.clip(ang, a_out[1] - 6.1, a_out[1] + 6.1)
            elif t >= 3:
                p3 = 3.0 * a_out[t - 1] - 3.0 * a_out[t - 2] + a_out[t - 3]
                ang = np.clip(ang, p3 - 0.235, p3 + 0.235)
                p2 = 2.0 * a_out[t - 1] - a_out[t - 2]
                ang = np.clip(ang, p2 - 0.96, p2 + 0.96)
                ang = np.clip(ang, a_out[t - 1] - 6.1, a_out[t - 1] + 6.1)
            a_out[t] = np.clip(ang, lo_rom, hi_rom)

        return a_out
        # END EDIT
