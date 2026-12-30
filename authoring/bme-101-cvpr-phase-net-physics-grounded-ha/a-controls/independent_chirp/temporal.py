import numpy as np
from torch import nn

class PulseTracker(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.buf=[]
        self.obs=[]
        self.prev=[0.,0.]
        self.freq=None
    def forward(self,x):
        i=len(self.buf)
        raw=x[0]
        g=1/(1+np.exp(-.5-1.5*x[2]))
        for _ in range(12):
            raw=x[0]-16*g*np.tanh((.125*self.prev[0]+.25*self.prev[1]-.375*raw)/16)
        self.prev=[self.prev[1],raw if x[3] else 0.]
        self.buf.append(raw)
        if x[3]: self.obs.append(i)
        if len(self.obs)<65: return [0,90]
        idx=np.array(self.obs[-105:])
        y=np.array(self.buf)[idx]
        t=(idx-i+6)/30
        if self.freq is None:
            grid=np.arange(.75,2.501,.01)
            self.freq=grid[abs(np.exp(2j*np.pi*np.outer(grid,t))@(y-y.mean())).argmax()]
            self.slope=0.
        else: self.freq+=self.slope/30
        h=np.arange(1,4)
        w=np.exp(-.5*((t+.45)/.83)**2)
        for _ in range(3):
            angle=2*np.pi*np.outer(t*self.freq+.5*t*t*self.slope,h)
            c,s=np.cos(angle),np.sin(angle)
            B=np.column_stack([c,s])
            b=np.linalg.lstsq(B*w[:,None],y*w,rcond=None)[0]
            d=2*np.pi*(c@(h*b[3:])-s@(h*b[:3]))
            J=np.column_stack([B,d*t,d*t*t*.5])
            lhs=J.T@(w[:,None]*J)
            lhs[-1,-1]+=10
            rhs=J.T@(w*(y-B@b))
            rhs[-1]-=10*self.slope
            df,ds=np.linalg.solve(lhs+1e-6*np.eye(8),rhs)[-2:]
            self.freq=np.clip(self.freq+df,.75,2.5)
            self.slope=np.clip(self.slope+ds,-.2,.2)
        angle=2*np.pi*np.outer(t*self.freq+.5*t*t*self.slope,h)
        B=np.column_stack([np.cos(angle),np.sin(angle)])
        w=np.exp(-.5*(t/.56)**2)
        b=np.linalg.solve(B.T@(B*w[:,None])+.004*np.eye(6),B.T@(w*y))
        return [np.clip(b[:3].sum(),-3,3),np.clip(60*self.freq-29*self.slope,45,150)]
