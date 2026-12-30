import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class PulseTracker(nn.Module):
    def __init__(
        self,
        hidden_dim,
        fs=30.0,
        low_bpm=45.0,
        high_bpm=150.0,
        num_freq_bins=96,
        dropout=0.1,
    ):
        super().__init__()
        self.fs = float(fs)
        self.low_bpm = float(low_bpm)
        self.high_bpm = float(high_bpm)
        self.num_freq_bins = int(num_freq_bins)
        self.data = []
        self.prev = [0.,0.]
        self.t = -1

    def _band_power_and_hz(self, x):
        frames = x.shape[1]
        centered = x - torch.mean(x, dim=1, keepdim=True)
        time = torch.arange(frames, device=x.device, dtype=x.dtype) / self.fs
        bpm = torch.linspace(
            self.low_bpm,
            self.high_bpm,
            self.num_freq_bins,
            device=x.device,
            dtype=x.dtype,
        )
        angles = 2.0 * torch.pi * (bpm[:, None] / 60.0) * time[None, :]
        basis_scale = torch.sqrt(torch.clamp(time.new_tensor(frames / 2.0), min=1.0))
        sin_basis = torch.sin(angles) / basis_scale
        cos_basis = torch.cos(angles) / basis_scale
        sin_score = torch.einsum("bth,kt->bhk", centered, sin_basis)
        cos_score = torch.einsum("bth,kt->bhk", centered, cos_basis)
        power = (sin_score.square() + cos_score.square()).mean(dim=1) + 1e-6
        weights = torch.softmax(torch.log(power), dim=1)
        hz = torch.sum(weights * (bpm / 60.0).unsqueeze(0), dim=1)
        return power, hz

    def init_filter(self):
        seq = torch.tensor(self.data, dtype=torch.double)[None,:,None]
        power, _ = self._band_power_and_hz(seq)
        hz = np.linspace(.75, 2.5, self.num_freq_bins)[int(power.argmax())]
        t = np.arange(1-len(self.data), 1)/self.fs
        self.h = np.arange(1, 4)
        angle = 2*np.pi*hz*t[:,None]*self.h
        basis = np.column_stack((np.cos(angle), np.sin(angle)))
        b = np.linalg.lstsq(basis, self.data, rcond=None)[0]
        ph = np.angle(b[0]-1j*b[3])
        amps = (b[:3]-1j*b[3:])*np.exp(-1j*ph*self.h)
        # Phase, Hz, Hz/s, Hz/s², fundamental amplitude and rotating
        # quadratures of reflected waves, then their five derivatives.
        self.x = np.r_[ph, hz, 0., 0., amps.real, -amps.imag[1:], np.zeros(5)]
        self.P = np.diag(np.array([.15,.08,.1,.12]+[.06]*5+[.12]*5)**2)
        self.F = np.eye(14)
        dt = 1/self.fs
        self.F[1,2:4] = dt, .5*dt**2
        self.F[2,3] = dt
        self.F[3,2:4] = -dt, .975
        self.F[0] += (2*np.pi*dt)*self.F[1]
        self.F[4:9,9:] = dt*np.eye(5)
        self.F[9:,9:] *= .967
        self.Q = np.diag(np.array([.00015,.00004,.00035,.014]+
                                   [.0004]*5+[.027,.008,.003,.008,.003])**2)
        self.history = np.r_[np.full(36,hz),np.zeros(7)]
        self.cross = np.zeros((43,14))

    def step(self, y, valid):
        x = self.F @ self.x
        P = self.F @ self.P @ self.F.T + self.Q
        c = np.cos(self.h*x[0])
        s = np.sin(self.h*x[0])
        H = np.zeros(14)
        H[4:7], H[7:9] = c, s[1:]
        estimate = H @ x
        H[0] = (self.h[1:]*c[1:]) @ x[7:9] - (self.h*s) @ x[4:7]
        # Fixed-lag smoothing of the predicted waveform and frequency
        # history with a single shared innovation.
        hist, cross = self.history, self.cross
        hist[:-1] = hist[1:]
        cross[:-1] = cross[1:] @ self.F.T
        hist[35], hist[-1] = x[1], estimate
        cross[35], cross[-1] = P[1], H @ P
        if valid:
            p = P @ H
            variance = H @ p + .00036
            innovation = y-estimate
            x += p*(innovation/variance)
            P -= np.outer(p,p)/variance
            gain = (cross @ H)/variance
            hist += gain*innovation
            cross -= np.outer(gain,p)
        self.x, self.P = x, P
        return np.clip(hist[36],-3,3), np.clip(60*hist[:30].mean(),45,150)

    def forward(self,features):
        self.t += 1
        z,_,spread,valid = features
        # Undo the known causal residual in the calibrated firmware.
        gate = 1/(1+np.exp(-.5-1.5*spread))
        last = .125*self.prev[0]+.25*self.prev[1]
        v = z
        for _ in range(12):
            v = z-16*gate*np.tanh((last-.375*v)/16)
        if not valid:
            v = 0.
        self.prev = [self.prev[1],v]
        if self.t < 57:
            self.data.append(v)
            if self.t == 56:
                self.init_filter()
            return 0.,84.
        return self.step(v,valid)
