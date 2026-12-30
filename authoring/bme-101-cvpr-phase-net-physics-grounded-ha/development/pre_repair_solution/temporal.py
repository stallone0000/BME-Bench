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
        self.x = np.zeros(9)
        self.P = np.diag([.2,.2,.1,.1,.03,.03,.05,.009,.015])
        self.Q = np.diag([.00016]*2+[.00006]*2+[.000012]*2+[.00026,.000002,.00044])
        self.obs = np.array([1.,0,1,0,1,0,1,0,0])
        self.jac = np.eye(9)
        self.angle = np.arange(1.,4)*2*np.pi/self.fs
        self.hist = np.zeros(36)
        self.cross = np.zeros((36,9))
        self.path = np.zeros(7)
        self.cc = np.zeros((7,9))
        seq = torch.tensor(self.data).double()[None,:,None]
        power,_ = self._band_power_and_hz(seq)
        hz = np.linspace(.75,2.5,self.num_freq_bins)[int(power.argmax())]
        self.x[7] = hz
        # Initialize quadratures by fitting the available prefix.
        t = np.arange(1-len(self.data),1)
        ang = t[:,None]*self.angle*hz
        basis = np.stack((np.cos(ang),-np.sin(ang)),axis=2).reshape(len(t),6)
        A = np.column_stack([basis,np.ones(len(t))])
        self.x[:7] = np.linalg.lstsq(A,self.data,rcond=None)[0]
        self.hist.fill(hz)

    def step(self,y,valid,spread):
        x,F = self.x,self.jac
        # Rotate each mode by the integrated common clock. The local
        # Jacobian carries phase information back into rate and acceleration.
        theta = self.angle*(x[7]+x[8]/60)
        cs,sn = np.cos(theta),np.sin(theta)
        for h in range(3):
            i = 2*h
            c,s = cs[h],sn[h]
            F[i,i],F[i,i+1],F[i+1,i],F[i+1,i+1] = c,-s,s,c
            a,b = x[i],x[i+1]
            x[i],x[i+1] = c*a-s*b,s*a+c*b
            F[i,7],F[i+1,7] = -self.angle[h]*x[i+1],self.angle[h]*x[i]
        F[:6,8] = F[:6,7]/60
        F[6,6] = .975
        F[7,7] = 1.
        F[7,8] = 1/30
        F[8,8] = .96
        F[8,7] = 0.
        x[6] *= F[6,6]
        x[7:] = F[7:,7:] @ x[7:]
        P = F @ self.P @ F.T + self.Q
        self.hist[:-1] = self.hist[1:]
        self.cross[:-1] = self.cross[1:] @ F.T
        self.path[:-1] = self.path[1:]
        self.cc[:-1] = self.cc[1:] @ F.T
        self.hist[-1],self.cross[-1] = x[7],P[7]
        self.path[-1] = x[0]+x[2]+x[4]
        self.cc[-1] = P[0]+P[2]+P[4]
        if valid:
            p = P @ self.obs
            delta = y - x @ self.obs
            r = .009 + .030*spread**2
            var = p@self.obs + r
            var *= max(1,abs(delta)/(3*np.sqrt(var)))
            x += p*(delta/var)
            P -= np.outer(p,p)/var
            for val,cross in ((self.hist,self.cross),(self.path,self.cc)):
                g = (cross @ self.obs)/var
                val += g*delta
                cross -= np.outer(g,p)
        x[7] = np.clip(x[7],.75,2.5)
        self.P = P
        return np.clip(self.path[0],-3,3),np.clip(60*self.hist[:30].mean(),45,150)

    def forward(self,features):
        self.t += 1
        z,_,spread,valid = features
        # Undo the known causal residual in the calibrated firmware.
        gate = 1/(1+np.exp(-.5-1.5*spread))
        last = .125*self.prev[0]+.25*self.prev[1]
        v = z
        for _ in range(6):
            v = z-16*gate*np.tanh((last-.375*v)/16)
        if not valid:
            v = 0.
        self.prev = [self.prev[1],v]
        if self.t < 57:
            self.data.append(v)
            if self.t == 56:
                self.init_filter()
            return 0.,84.
        return self.step(v,valid,spread)
