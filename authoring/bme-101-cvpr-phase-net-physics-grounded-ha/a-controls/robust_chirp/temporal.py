import numpy as np
from torch import nn

class PulseTracker(nn.Module):
    """Sliding robust chirp fit with continuity regularization and fixed-lag local smoothing."""
    def __init__(self,hidden_dim):
        super().__init__()
        self.n = 0
        self.y = np.zeros(72)
        self.w = np.zeros(72)
        self.dt = (np.arange(-71,1)+20.5)/30
        self.h = np.arange(1,4)
        self.rate = 1.4
        self.acc = 0
        self.freq = np.linspace(.75,2.5,106)
        self.bank = np.exp(2j*np.pi*self.freq[:,None]*self.dt)
        self.ridge = np.diag([.05,.05,.25,.25,1.,1.,.1,1.])
        self.bias = np.stack([np.ones(72),self.dt],axis=1)

    def forward(self,features):
        z,_,s,valid = features
        self.n += 1
        self.w[:-1] = self.w[1:]
        self.y[:-1] = self.y[1:]
        # Invert the known saturating FIR stream.
        v = z
        gate = 1/(1+np.exp(-.5-1.5*s))
        hist = .125*self.y[-3]+.25*self.y[-2]
        for _ in range(5):
            v = z-16*gate*np.tanh((hist-.375*v)/16)
        self.y[-1] = v*valid
        self.w[-1] = valid/(1+3*s*s)
        if self.n < 45:
            return 0,84
        y,t = self.y,self.dt
        w = self.w*np.exp(.44*t)
        prior = self.rate + self.acc/30
        if self.n == 45 or self.n%9==0:
            score = abs(self.bank@(w*(y-(w@y)/w.sum())))**2
            if self.n>45:
                score /= 1+((self.freq-prior)/.22)**2
            peak = self.freq[np.argmax(score)]
            if self.n==45 or abs(peak-prior)>.28:
                prior,self.acc = peak,0
        f,a = prior,self.acc
        for k in range(4):
            phase = 2*np.pi*(f*t+.5*a*t*t)
            angles = phase[:,None]*self.h
            C,S = np.cos(angles),np.sin(angles)
            A = np.column_stack((C[:,0],S[:,0],C[:,1],S[:,1],C[:,2],S[:,2],self.bias))
            B = A.T*w
            normal = B@A + self.ridge
            beta = np.linalg.solve(normal,B@y)
            res = y-A@beta
            if k==3:
                break
            grad = 2*np.pi*(C@(self.h*beta[1:6:2])-S@(self.h*beta[0:6:2]))
            J = np.stack((grad*t,grad*t*t*.5),axis=1)
            D = J-A@np.linalg.solve(normal,B@J)
            P = np.diag([16 if self.n>46 else 1,6])
            update = np.linalg.solve(D.T@(w[:,None]*D)+P,
                         D.T@(w*res) + P@[prior-f,-a*.35])
            f = np.clip(f+update[0],.75,2.5)
            a = np.clip(a+update[1],-.40,.40)
            w = self.w*np.exp(.44*t)*np.minimum(1,.38/np.maximum(abs(res),1.e-8))
        self.acc = .75*a+.25*self.acc
        self.rate = .55*f+.45*prior
        wave = A[-7,:6]@beta[:6]
        ix = slice(-9,-4)
        win = self.w[ix]*np.array([1,3,4,3,1])
        wave += .7*(win@res[ix])/(1.5+win.sum())
        return np.clip(wave,-3,3),np.clip(60*self.rate,45,150)
