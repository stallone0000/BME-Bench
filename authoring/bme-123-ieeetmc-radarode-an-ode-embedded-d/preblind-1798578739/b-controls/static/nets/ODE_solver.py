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
        return estimate(*x)

import numpy as np
from scipy.signal import fftconvolve,find_peaks

def estimate(x,q,k,count):
    W = np.linalg.inv(np.linalg.cholesky(np.cov(q)+.01*np.eye(50)))
    x = np.clip(W@x,-4,4)
    k = W@k
    n = x.shape[1]
    # Dual basis removes orientation dependence from the amplitude profile.
    profiles = []
    for h in k:
        H = h.reshape(2,-1)
        dual = np.linalg.solve(H@H.T,H)[0].reshape(50,-1)
        profiles.append(fftconvolve(x,dual[:,::-1],mode='same',axes=1).sum(0))
    A,B = profiles
    peaks = find_peaks(A,height=.25,distance=7)[0]
    peaks = peaks[(peaks>=96)&(peaks<n-94)]
    delays = np.arange(38,75)
    paired = B[peaks[:,None]+delays]
    secondary = peaks+delays[paired.argmax(1)]
    score = np.log(np.maximum(.01,A[peaks])) + np.log(np.maximum(.01,B[secondary]))
    score -= 3*(np.maximum(0,np.abs((A[peaks]+B[secondary]/.7)/2-1)-.25))**2
    # Viterbi selection under the physical support of mechanical intervals.
    gap = peaks[:,None]-peaks[None,:]
    transitions = np.where((gap>=89)&(gap<=251),-.00003*(gap-165)**2,-np.inf)
    val = np.where(peaks<=159,score,-np.inf)
    path = []
    for _ in range(1,count):
        cost = transitions+val
        path.append(cost.argmax(1))
        val = score+cost.max(1)
    indices = [np.argmax(np.where(peaks>=n-155,val,-np.inf))]
    for prev in path[::-1]:
        indices.append(prev[indices[-1]])
    indices.reverse()
    def fit(t,h):
        # Fit fractional offset and both spatial coefficients on either side.
        best = (np.inf,)
        for j in [t-1,t]:
            segment = x[:,j-32:j+34].ravel()
            left = np.pad(h,((0,0),(0,0),(0,1))).reshape(2,-1)
            right = np.pad(h,((0,0),(0,0),(1,0))).reshape(2,-1)
            M = np.vstack([left,right-left])
            G = M@M.T
            v = M@segment
            u = np.linalg.solve(G,v)
            f = np.clip(u[:2]@u[2:]/max(1e-10,u[:2]@u[:2]),0,1)
            J = np.vstack([np.eye(2),f*np.eye(2)])
            weights = np.linalg.solve(J.T@G@J,J.T@v)
            best = min(best,(-weights@J.T@v,j+f,weights[0]))
        return best[1:]
    c,a = np.array([fit(t,k[0]) for t in peaks[indices]]).T
    e,b = np.array([fit(t,k[1]) for t in secondary[indices]]).T
    s = np.clip((a-b/.7)/(.36*np.maximum(.1,a+b/.7)),-1,1)
    d = np.clip((e-c-56+5*s)/12,-1,1)
    r = c-15+5*s-2*d
    return np.column_stack((r,s*0,d*0))
