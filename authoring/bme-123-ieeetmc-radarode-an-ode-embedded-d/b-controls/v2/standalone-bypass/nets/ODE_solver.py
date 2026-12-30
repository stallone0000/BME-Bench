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
        n, count = x
        r = np.linspace(110.0, float(n) - 140.0, count, dtype=np.float64)
        out = np.zeros((count, 3), dtype=np.float64)
        out[:, 0] = r
        return out
