import numpy as np
import torch.nn as nn
from scipy.optimize import minimize_scalar

class PulseTracker(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.raw=[0.,0.]
        self.samples=[]
        self.freq=1.45
    def forward(self,x):
        g=1/(1+np.exp(-.5-1.5*x[2]))
        v=x[0]
        for _ in range(13):
            v=x[0]-16*g*np.tanh((.125*self.raw[-2]+.25*self.raw[-1]-.375*v)/16)
        self.raw.append(v if x[3] else 0.)
        if x[3]: self.samples.append((len(self.raw),v))
        if len(self.samples)<45: return [0,90]
        t,y=np.array(self.samples[-108:]).T
        t=(t-len(self.raw)+6)/30
        def basis(freq):
            q=2*np.pi*freq*t[:,None]*np.arange(1,4)
            return np.column_stack((np.ones(len(t)),np.cos(q),np.sin(q)))
        tw=np.exp(-.5*((t+.48)/.63)**2)
        def loss(freq):
            m=basis(freq)
            err=y-m@np.linalg.solve(m.T@(m*tw[:,None])+.004*np.eye(7),m.T@(tw*y))
            return (tw*err)@err
        if x[3] and len(self.raw)%2==0:
            grid=np.arange(.75,2.501,.025)
            peak=grid[np.argmax(abs(np.exp(2j*np.pi*np.outer(grid,t))@(y-y.mean())))]
            self.freq=minimize_scalar(loss,bounds=(max(.75,peak-.12),min(2.5,peak+.12)),method='bounded',options={'xatol':.0003}).x
        m=basis(self.freq)
        w=np.exp(-.5*(t/.69)**2)
        beta=np.linalg.solve(m.T@(m*w[:,None])+.01*np.eye(7),m.T@(w*y))
        return [np.clip(beta[1:4].sum(),-3,3),self.freq*60]
