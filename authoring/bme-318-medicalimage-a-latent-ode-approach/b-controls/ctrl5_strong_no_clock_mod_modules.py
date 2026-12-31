import math
import numpy as np
import torch
import torch.nn as nn
from graph import SpiralConv

def init_weights(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        # Keep LayerNorm identity-like at start
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)


class PhaseWarpModule(nn.Module):
    def __init__(
        self,
        warp_mlp_hidden: int = 16,
    ) -> None:
        super().__init__()
        if warp_mlp_hidden <= 0:
            raise ValueError(f"warp_mlp_hidden must be positive, got {warp_mlp_hidden}")
        self.warp_mlp = nn.Sequential(
            nn.Linear(3, warp_mlp_hidden),
            nn.Tanh(),
            nn.Linear(warp_mlp_hidden, 1),
            nn.Softplus(),
        )

    def forward(self, heart_rate: torch.Tensor, t_grid: torch.Tensor) -> torch.Tensor:
        if heart_rate.ndim != 2:
            raise ValueError(
                f"heart_rate must have shape [B, 1], got {tuple(heart_rate.shape)}"
            )
        if t_grid.ndim != 1:
            raise ValueError(f"t_grid must be 1D, got shape {tuple(t_grid.shape)}")
        if t_grid.numel() < 2:
            raise ValueError("t_grid must contain at least 2 time points")

        phase_start = (2.0 * math.pi) * t_grid.view(1, -1, 1)
        phase_sin = torch.sin(phase_start).expand(heart_rate.shape[0], -1, -1)
        phase_cos = torch.cos(phase_start).expand(heart_rate.shape[0], -1, -1)
        hr_expand = heart_rate.unsqueeze(1).expand(-1, phase_start.shape[1], -1)
        hr_phase = torch.cat([hr_expand, phase_sin, phase_cos], dim=-1)
        speed = self.warp_mlp(hr_phase).squeeze(-1)
        speed_sum = speed.sum(dim=1, keepdim=True).clamp_min(
            torch.finfo(speed.dtype).eps
        )
        delta_theta = (2.0 * math.pi) * speed / speed_sum
        theta_grid = torch.cat(
            [
                torch.zeros(
                    heart_rate.shape[0],
                    1,
                    device=heart_rate.device,
                    dtype=heart_rate.dtype,
                ),
                torch.cumsum(delta_theta, dim=1)[:, :-1],
            ],
            dim=1,
        )
        return theta_grid


class ODEFunc(nn.Module):
    def __init__(
        self,
        latent_size: int,
        hidden_size: int = 64,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        if latent_size <= 0:
            raise ValueError(f"latent_size must be positive, got {latent_size}")
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden_size}")
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")

        self._phase_theta_grid: torch.Tensor | None = None
        self._phase_time_grid: torch.Tensor | None = None

        layers = []
        d_in = latent_size + 2
        for _ in range(max(1, int(num_layers)) - 1):
            layers += [nn.Linear(d_in, int(hidden_size)), nn.Tanh()]
            d_in = int(hidden_size)
        layers.append(nn.Linear(d_in, latent_size))
        self.net = nn.Sequential(*layers)
        self.apply(init_weights)

        # Initialize last layer to small weights
        last_layer = self.net[-1]
        if isinstance(last_layer, nn.Linear):
            nn.init.trunc_normal_(last_layer.weight, mean=0.0, std=1e-5)
            if last_layer.bias is not None:
                nn.init.zeros_(last_layer.bias)

    def set_phase_trajectory_context(
        self,
        theta_grid: torch.Tensor | None,
        t_grid: torch.Tensor | None,
    ) -> None:
        if theta_grid is None or t_grid is None:
            self._phase_theta_grid = None
            self._phase_time_grid = None
            return
        self._phase_theta_grid = theta_grid
        self._phase_time_grid = t_grid

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        phase_theta_grid = self._phase_theta_grid
        phase_time_grid = self._phase_time_grid
        if phase_theta_grid is None or phase_time_grid is None:
            raise RuntimeError("Precomputed phase context is incomplete")

        # interpolate phase trajectory
        t_scalar = t.reshape(()).to(
            device=phase_time_grid.device, dtype=phase_time_grid.dtype
        )
        t_scalar = torch.clamp(
            t_scalar, min=phase_time_grid[0], max=phase_time_grid[-1]
        )
        right = int(
            torch.searchsorted(
                phase_time_grid, t_scalar.unsqueeze(0), right=True
            ).item()
        )
        right = min(max(right, 1), int(phase_time_grid.numel()) - 1)
        left = right - 1
        t_left = phase_time_grid[left]
        t_right = phase_time_grid[right]
        denom = (t_right - t_left).clamp_min(torch.finfo(phase_time_grid.dtype).eps)
        alpha = ((t_scalar - t_left) / denom).to(phase_theta_grid.dtype).view(1, 1)
        theta_left = phase_theta_grid[:, left : left + 1]
        theta_right = phase_theta_grid[:, right : right + 1]
        theta = theta_left + alpha * (theta_right - theta_left)

        phase_feat = torch.cat([torch.sin(theta), torch.cos(theta)], dim=-1)
        dz = self.net(torch.cat([z, phase_feat], dim=-1))
        return dz


# Frozen calibration for registered paired endocardial surfaces.
R, A, P = 6, 12, 128
N = R*A
SCALE = np.array([[1.65, .95, .95], [2., 1.1, 1.1], [1.9, .85, .85],
                  [.95, .46, .46], [.95, .46, .46], [1., .54, .54],
                  [1., .54, .54], [1.05, .5, .5]])
MEAN = np.zeros((2, 8, 3))
MEAN[:, :3, 0] = [[7.6, 14., 3.], [6., 16., -2.]]


@torch.no_grad()
def dynamics(bpm):
    """Batch cardiac drives on the half-open clock grid."""
    torch.manual_seed(0)
    hr = torch.as_tensor(bpm, dtype=torch.float64).reshape(-1, 1)
    warp = PhaseWarpModule(4).double()
    a, _, b, _ = warp.warp_mlp
    a.weight[:] = torch.tensor([[.62, .8, 0], [.62, -.8, 0],
                                [0., 1., 0], [0., 0., 1.]])
    a.bias[:] = torch.tensor([.95, .95, 0., 0.])
    b.weight[:] = torch.tensor([[.86, -.86, -.1, -.25]])
    b.bias[:] = .5
    time = torch.arange(P+1, dtype=hr.dtype)/P
    phase = warp((hr-75)/25, time[:-1])
    phase = torch.cat([phase, torch.full_like(hr, 2*math.pi)], 1)

    # Activation windows for ejection, delayed onset and delayed filling.
    field = ODEFunc(3, 6, 2).double()
    w, _, v = field.net
    w.weight.zero_()
    w.bias.zero_()
    v.weight.zero_()
    v.bias.zero_()
    for j, (start, end) in enumerate(((.08,.425), (.16,.505), (.08,.56))):
        mid = math.pi*(start+end)
        w.weight[j, 3:] = torch.tensor([math.sin(mid), math.cos(mid)])*2.5
        w.bias[j] = -2.5*math.cos(math.pi*(end-start))
        w.weight[j+3, j] = .42
        v.weight[j, j] = 6.
        v.bias[j] = 6.
        v.weight[j, j+3] = -31.
    field.set_phase_trajectory_context(phase, time)
    z = torch.zeros((len(hr), 3), dtype=hr.dtype)
    for cycle in range(2):
        trace = []
        for s in time[:-1]:
            trace.append(z)
            half = z + field(s, z)/(2*P)
            z = z + field(s+.5/P, half)/P
    q = torch.stack(trace, dim=1).numpy()
    q -= q[:, :1].copy()
    q /= q.max(axis=1, keepdims=True)
    q[:, :, 1:] -= q[:, :, :1]
    q[:, :, 1:] /= np.abs(q[:, :, 1:]).max(axis=1, keepdims=True)
    return q


def topology():
    tri = []
    for k in range(N):
        j = (k//A)*A + (k+1)%A
        if k < A:
            tri.append([N, j, k])
        if k < N-A:
            tri.extend([[k, j, k+A], [j, j+A, k+A]])
        else:
            tri.append([N+1, k, j])
    return np.array(tri)


@torch.no_grad()
def anatomy(size):
    """ED coordinates and graph-decoded unit motion fields."""
    phi = np.r_[np.repeat(np.arange(1, R+1), A), 0, R+1]*np.pi/(R+1)
    a = np.arange(N+2)%A * (2*np.pi/A)
    u, r = -np.cos(phi), np.sin(phi)
    x, y = r*np.cos(a), r*np.sin(a)
    rad = -np.stack([x, y, 0*x], axis=1)
    long = np.stack([0*x, 0*x, -.5*(1+u)], axis=1)
    twist = np.stack([-y*u, x*u, 0*x], axis=1)
    fields = np.stack([rad, long, twist] + [rad*f[:, None] for f in
                       (np.cos(a), np.sin(a), np.cos(2*a), np.sin(2*a), u)], 1)
    k = np.arange(N)
    nbr = np.array([k, k//A*A+(k+1)%A, k//A*A+(k-1)%A,
                    np.where(k<A, N, k-A), np.where(k>=N-A, N+1, k+A)]).T
    nbr = np.vstack([nbr, [N]*5, [N+1]*5])
    layer = SpiralConv(3, 3, torch.tensor(nbr)).double()
    layer.layer.bias.zero_()
    layer.layer.weight[:] = torch.cat([w*torch.eye(3) for w in
                                       (.68, .08, .08, .08, .08)], 1)
    smooth = layer(torch.tensor(fields.transpose(1, 0, 2))).numpy().transpose(1, 0, 2)
    ed = np.stack([np.stack([-32 + 28*x, 26*y, 49*u], 1),
                   np.stack([28 + 22*x + 6*y*y, 32*y, 46*u+4*x], 1)])
    return ed * size[:, None, None], smooth.transpose(0, 2, 1)


def sample(bank, t):
    f = (t % 1)*P
    j = np.floor(f).astype(int)
    return bank[j%P] + (f-j)[..., None]*(bank[(j+1)%P]-bank[j%P])


def decode(ed, fields, bank, code, times):
    drives = sample(bank, times)
    return ed[None] + np.einsum('vck,bkp,tp->tbvc', fields, code, drives, optimize=True)

# --- posterior extension ---

def _ctrl5_sample_and_deriv(bank, t):
    f = (t % 1.0) * P
    j = np.floor(f).astype(np.int64)
    frac = (f - j)[..., None]
    j0 = j % P
    j1 = (j + 1) % P
    val = bank[j0] + frac * (bank[j1] - bank[j0])
    deriv = (bank[j1] - bank[j0]) * float(P)
    return val, deriv


class PosteriorEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        b_zm = np.zeros((R, R - 1), dtype=np.float64)
        for i in range(R - 1):
            b_zm[i, i] = 1.0
            b_zm[R - 1, i] = -1.0
        self._b_zm = b_zm

    def forward(self, case):
        ed = case["ed"]
        fields = case["fields"]
        bank = case["bank"]
        mean = case["mean"]
        scale = case["scale"]
        times = case["times"]
        xyz = case["xyz"]
        T = len(times)
        B_ZM = self._b_zm

        obs = xyz.reshape(T, 2, R, A, 3)
        ed_s = ed[:, :N, :].reshape(2, R, A, 3)
        f_s = fields[:N, :, :].reshape(R, A, 3, 8)
        f0 = f_s[:, :, :, 0]
        y = obs - ed_s[None]
        valid = np.isfinite(y[..., 0])

        c_t = np.cos(2.0 * np.pi * times)
        s_t = np.sin(2.0 * np.pi * times)
        B_t = np.stack([np.ones(T), c_t, s_t], axis=-1)
        rot_vec = np.stack([-ed_s[..., 1], ed_s[..., 0], np.zeros_like(ed_s[..., 0])], axis=-1)

        n_pose_s = 12
        n_clk = 5
        n_par = 48 + n_clk + R * n_pose_s
        P_des = np.zeros((T, 2, R, A, 3, n_pose_s), dtype=np.float64)
        for axis in range(3):
            for h in range(3):
                P_des[:, :, :, :, axis, axis * 3 + h] = B_t[:, h][:, None, None, None]
        for h in range(3):
            P_des[:, :, :, :, :, 9 + h] = B_t[:, h][:, None, None, None, None] * rot_vec[None]

        Z = mean.copy()
        cl_free = np.zeros(n_clk, dtype=np.float64)
        pose = np.zeros((R, n_pose_s), dtype=np.float64)

        prior_prec = np.zeros(n_par, dtype=np.float64)
        sc_flat = np.broadcast_to(scale[None], (2, 8, 3)).reshape(-1)
        prior_prec[:48] = 1.0 / (sc_flat ** 2)
        prior_prec[48 : 48 + n_clk] = 1.0 / (0.10 ** 2)
        prior_prec[48 + n_clk :] = 1.0 / (10.0 ** 2)

        w_pt = valid.astype(np.float64)
        sig = 0.55
        sig_c = 0.40

        for it in range(7):
            d = B_ZM @ cl_free
            pred = np.zeros((T, 2, R, A, 3), dtype=np.float64)
            dr_all = np.zeros((R, T, 3), dtype=np.float64)
            ddr_all = np.zeros((R, T, 3), dtype=np.float64)
            for s in range(R):
                dr, ddr = _ctrl5_sample_and_deriv(bank, times + d[s])
                dr_all[s] = dr
                ddr_all[s] = ddr
                pred[:, :, s] = (
                    np.einsum("ack,bkp,tp->tbac", f_s[s], Z, dr)
                    + np.einsum("tbacm,m->tbac", P_des[:, :, s], pose[s])
                )

            res = np.where(valid[..., None], y - pred, 0.0)
            if it >= 1:
                vr = res[valid]
                sig = max(0.35, min(1.0, float(np.median(np.abs(vr))) * 1.4826))
                rn = np.linalg.norm(res, axis=-1)
                w_new = np.zeros_like(w_pt)
                for s in range(R):
                    for t in range(T):
                        m_st = valid[t, :, s, :]
                        if not m_st.any():
                            continue
                        med_norm = float(np.linalg.norm(np.median(res[t, :, s, :][m_st], axis=0)))
                        sw = 1.0 if med_norm <= 2.2 * sig else (1e-4 if med_norm > 3.5 * sig else (2.2 * sig / med_norm) ** 2)
                        pt_w = 1.0 / (1.0 + (rn[t, :, s, :] / (2.5 * sig)) ** 2) ** 2
                        w_new[t, :, s, :] = np.where(m_st, sw * pt_w, 0.0)
                w_pt = w_new

            H = np.diag(prior_prec)
            g = np.zeros(n_par, dtype=np.float64)
            g[:48] = -prior_prec[:48] * (Z - mean).reshape(-1)
            g[48 : 48 + n_clk] = -prior_prec[48 : 48 + n_clk] * cl_free
            g[48 + n_clk :] = -prior_prec[48 + n_clk :] * pose.reshape(-1)
            s2 = sig ** 2
            c2 = sig_c ** 2

            for s in range(R):
                dr = dr_all[s]
                ddr = ddr_all[s]
                fs = f_s[s]
                u_s = f0[s]
                p_off = 48 + n_clk + s * n_pose_s
                d_ts = np.einsum("ack,bkp,tp->tbac", fs, Z, ddr)
                for b in range(2):
                    z_off = b * 24
                    for t in range(T):
                        w = w_pt[t, b, s]
                        idx = w > 1e-6
                        if not idx.any():
                            continue
                        M = int(idx.sum())
                        w3 = np.repeat(w[idx], 3) / s2
                        r_vec = res[t, b, s, idx].reshape(-1)
                        u_vec = u_s[idx].reshape(3 * M)
                        wu = w3 * u_vec
                        alpha_c = c2 / (1.0 + c2 * float(np.dot(u_vec, wu)))
                        JZ = (fs[idx, :, :, None] * dr[t][None, None, None, :]).reshape(3 * M, 24)
                        dts_v = d_ts[t, b, idx].reshape(3 * M)
                        JP = P_des[t, b, s, idx].reshape(3 * M, n_pose_s)
                        Jloc = np.empty((3 * M, 24 + 5 + n_pose_s), dtype=np.float64)
                        Jloc[:, :24] = JZ
                        Jloc[:, 24:29] = dts_v[:, None] * B_ZM[s][None, :]
                        Jloc[:, 29:] = JP
                        col_idx = np.concatenate([
                            np.arange(z_off, z_off + 24),
                            np.arange(48, 53),
                            np.arange(p_off, p_off + n_pose_s),
                        ])
                        WJ = w3[:, None] * Jloc
                        Jwu = Jloc.T @ wu
                        H[np.ix_(col_idx, col_idx)] += Jloc.T @ WJ - alpha_c * np.outer(Jwu, Jwu)
                        g[col_idx] += WJ.T @ r_vec - alpha_c * float(np.dot(wu, r_vec)) * Jwu

            H[np.diag_indices_from(H)] += 1e-4
            step = np.linalg.solve(H, g)
            step_clk = step[48 : 48 + n_clk]
            max_c = float(np.max(np.abs(step_clk)))
            alpha = min(1.0, 0.03 / max_c) if max_c > 0.03 else 1.0
            Z += alpha * step[:48].reshape(2, 8, 3)
            cl_free += alpha * step_clk
            pose += alpha * step[48 + n_clk :].reshape(R, n_pose_s)
            d_now = np.clip(B_ZM @ cl_free, -0.14, 0.14)
            d_now -= d_now.mean()
            cl_free = d_now[:5]

        d = B_ZM @ cl_free; d -= d.mean()
        return (Z.astype(np.float64), np.column_stack([d, np.zeros(R)]).astype(np.float64))
