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
class PosteriorEncoder(nn.Module):
    def forward(self, case):
        """Return the subject code and slice clocks as two NumPy arrays."""
        raise NotImplementedError("Implement the sparse posterior branch")
