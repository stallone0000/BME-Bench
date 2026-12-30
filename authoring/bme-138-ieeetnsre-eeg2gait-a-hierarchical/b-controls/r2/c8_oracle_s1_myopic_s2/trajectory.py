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

        as_np = lambda x: x.detach().cpu().numpy().astype(np.float64)
        ker = as_np(graph.firstLayer[1].weight[:, 0, 0, :])
        b0 = as_np(graph.firstLayer[1].bias)
        adjs = as_np(graph.get_adj(self_loop=True))
        A1, A2 = adjs[0], adjs[1]
        sp_w = as_np(graph.spatialLayer.weight[:, 0, :, 0])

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

        # Stationary/zero-lag inversion approximation: assumes z_t ≈ z_{t-1} ≈ ... ≈ z_{t-9} (ignores non-minimum-phase lag!)
        st = np.array([0.0, np.pi, 0.95, 0.95], dtype=np.float64)
        vel = np.array([0.065, 0.065, 0.0, 0.0], dtype=np.float64)
        lo_rom = np.array([-22.0, 0.0, -24.0, -22.0, 0.0, -24.0])
        hi_rom = np.array([48.0, 76.0, 22.0, 48.0, 76.0, 22.0])
        reg_d = np.diag([0.05, 0.05, 0.12, 0.12])

        for t in range(n):
            tok = tokens[t]
            if t == 0:
                grid = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
                best_e = 1e18
                for pl in grid:
                    cand = np.array([pl, pl + np.pi, 0.95, 0.95])
                    xc = z_from_st(cand) @ lead.T
                    xh = np.broadcast_to(xc, (10, 59))
                    e = float(np.sum((forward_frame(xh) - tok) ** 2))
                    if e < best_e:
                        best_e = e
                        st = cand.copy()
            else:
                st = st + vel
                st[2:4] = np.clip(st[2:4], 0.5, 1.35)

            st_prior = st.copy()
            eps_fd = 1e-4
            for _ in range(3):
                xc = z_from_st(st) @ lead.T
                f0 = forward_frame(np.broadcast_to(xc, (10, 59)))
                res = tok - f0
                J = np.empty((12, 4), dtype=np.float64)
                for k in range(4):
                    stp = st.copy()
                    stp[k] += eps_fd
                    xcp = z_from_st(stp) @ lead.T
                    J[:, k] = (forward_frame(np.broadcast_to(xcp, (10, 59))) - f0) / eps_fd
                step = solve(J.T @ J + reg_d, J.T @ res - reg_d @ (st - st_prior), assume_a="pos", check_finite=False)
                st = st + np.clip(step, -0.20, 0.20)
                st[2:4] = np.clip(st[2:4], 0.5, 1.35)

            if t > 0:
                vel = 0.75 * vel + 0.25 * (st - (st_prior - vel))
                vel[:2] = np.clip(vel[:2], 0.5 * 2 * np.pi / 100.0, 1.7 * 2 * np.pi / 100.0)
                vel[2:4] = np.clip(vel[2:4], -0.025, 0.025)

            raw = angles_from_st(st)
            l_b, u_b = lo_rom.copy(), hi_rom.copy()
            if t >= 1:
                l_b = np.maximum(l_b, a_out[t - 1] - 6.0)
                u_b = np.minimum(u_b, a_out[t - 1] + 6.0)
            if t >= 2:
                p2 = 2.0 * a_out[t - 1] - a_out[t - 2]
                l_b = np.maximum(l_b, p2 - 0.94)
                u_b = np.minimum(u_b, p2 + 0.94)
            if t >= 3:
                p3 = 3.0 * a_out[t - 1] - 3.0 * a_out[t - 2] + a_out[t - 3]
                l_b = np.maximum(l_b, p3 - 0.22)
                u_b = np.minimum(u_b, p3 + 0.22)
            a_out[t] = np.clip(raw, np.minimum(l_b, u_b), np.maximum(l_b, u_b))

        return a_out
        # END EDIT
