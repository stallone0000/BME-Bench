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
        import numpy as np
        a0_t, a1_t, n, count = x
        # Greedy peak picking separated by >= 95 samples
        score = a0_t.copy()
        score[:85] = -1e18
        score[n - 105:] = -1e18
        peaks = []
        for _ in range(count):
            idx = int(np.argmax(score))
            peaks.append(float(idx))
            lo = max(0, idx - 95)
            hi = min(n, idx + 96)
            score[lo:hi] = -1e18
        peaks.sort()
        out = np.zeros((count, 3), dtype=np.float64)
        for k, c0 in enumerate(peaks):
            lo = min(n - 1, int(round(c0)) + 39)
            hi = min(n, int(round(c0)) + 74)
            if hi <= lo:
                c1 = min(n - 1.0, c0 + 56.0)
                a1 = 0.7
            else:
                off = int(np.argmax(a1_t[lo:hi]))
                c1 = float(lo + off)
                a1 = max(0.05, float(a1_t[lo + off]))
            a0 = max(0.05, float(a0_t[int(round(c0))]))
            A = np.clip((0.70 * a0 - a1) / (0.36 * (0.70 * a0 + a1) + 1e-12), -1.0, 1.0)
            B = np.clip(((c1 - c0 - 56.0) + 5.0 * A) / 12.0, -1.0, 1.0)
            # Ignores memory L, U completely (static decoupled)
            s = float(np.clip(A / 0.60, -1.0, 1.0))
            d = float(np.clip(B / 0.65, -1.0, 1.0))
            r = float(np.clip(c0 - 15.0 + 5.0 * s - 2.0 * d, 0.0, n - 1e-6))
            out[k] = [r, s, d]
        return out
