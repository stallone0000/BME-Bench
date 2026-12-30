import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter

r,c=np.mgrid[-1:1:8j,-1:1:8j].reshape(2,-1)
X=np.stack([r*0+1,r,c,r*r,c*c,r*c],1)
D=np.diff(np.eye(8),axis=0)
A=D.T@D
eig,V=np.linalg.eigh(np.kron(A,np.eye(8))+np.kron(np.eye(8),A))
t=np.arange(300)
trend=np.cos(np.pi*t[:,None]*np.arange(5)/300)
def std(x):
    return (x-x.mean())/x.std()

def measure(self,rgb,reference,response,lag):
    e=self.epoch
    m=reference.ravel()
    valid=np.isfinite(rgb[:,0,0,0])
    img=np.nan_to_num(rgb.reshape(300,64,3).astype(float))
    den=1-self.blur[:,None]*eig
    J=V@((V.T@img)/den[:,:,None])
    Y=-1000*np.log(np.maximum(J,.01))
    Y-=np.median(Y[valid],axis=0)
    Y=(Y-lag[:,None,None]*np.roll(Y,1,axis=0))/(1-lag[:,None,None])
    valid &= np.roll(valid,1)
    ok=valid[:,None] & (abs(Y).max(2)<75)
    Z=Y@np.linalg.inv(np.array([[1,1,1],response,[1,0,-1]]))
    y,g=Z[:,:,1],Z[:,:,2]
    ok &= abs(g)<9
    y=np.where(ok,y,0)
    g=np.where(ok,g,0)
    if e==0:
        self.B=np.full(64,5.)
        self.L=np.full(64,3.)
        self.q=np.zeros(64)
    R=np.full(64,6.)
    def pressure(R):
        state=self.q
        out=[]
        for u in self.command:
            state=1+(state-1)*np.exp(-1/6) if u else state*(1-R/12)**(1/30)
            out.append(state)
        return np.array(out)
    q=pressure(R)
    v=np.zeros(300)
    w=ok.astype(float)
    light=np.zeros_like(y)
    for loop in range(10):
        gain=(1-q)*self.B+q*self.L
        model=(gain*v[:,None]-32*q)*(~m)
        design=np.concatenate([np.broadcast_to(trend,(64,300,5)),g.T[:,:,None]],2)
        if e<2 and loop:
            basis=v[:,None]*((1-q) if e==0 else q)
            design=np.concatenate([design,basis.T[:,:,None]],2)
        if e==2:
            deriv=(pressure(R+.01)-q)*100
            basis=deriv*((self.L-self.B)*v[:,None]-32)
            design=np.concatenate([design,basis.T[:,:,None]],2)
        dt=design.transpose(0,2,1)*w.T[:,None,:]
        coeff=np.linalg.solve(dt@design+.001*np.eye(design.shape[2]),dt@(y-model-light).T[:,:,None])
        nuisance=(design[:,:,:6]@coeff[:,:6])[:,:,0].T
        if e==0 and loop:
            self.B=np.clip(self.B+coeff[:,6,0],.15,11.8)
        if e==1 and loop:
            self.L=np.clip(self.L+coeff[:,6,0],.1,self.B)
        if e==2:
            R=np.clip(R+coeff[:,6,0],.2,11.8)
            q=pressure(R)
        gain=(1-q)*self.B+q*self.L
        reg=np.concatenate([np.broadcast_to(X,(300,64,6)),(gain*(~m))[:,:,None]],2)
        rt=reg.transpose(0,2,1)*w[:,None,:]
        sol=np.linalg.solve(rt@reg+.0001*np.eye(7),rt@(y-nuisance+32*q*(~m))[:,:,None])[:,:,0]
        light=sol[:,:6]@X.T
        raw=sol[:,6]
        raw=CubicSpline(t[valid],raw[valid])(t)
        pulse=(raw-self.hold*np.roll(raw,1))/(1-self.hold)
        pulse=std(savgol_filter(pulse,9,5))
        last=0.
        for k,h in enumerate(self.hold):
            last=v[k]=last*h+(1-h)*pulse[k]
        residual=y-nuisance-light-(gain*v[:,None]-32*q)*(~m)
        w=ok/np.maximum(1,abs(residual)/(2 if loop<2 else .75))
    self.q=q[-1]
    out=[self.B,self.L,R][e]
    return np.tile(pulse[:,None,None],(1,8,8)), np.log(out/(12-out)).reshape(8,8)

def estimate(self,traces,gain,lag):
    p=traces[:,0,0]
    rng=np.random.default_rng(42)
    candidates=np.vstack([p,p+rng.normal(size=(127,300))*np.linspace(.002,.04,127)[:,None]])
    with torch.no_grad():
        wave,scores,_=self(torch.tensor(np.array(list(map(std,candidates))),dtype=torch.float32))
    wave=wave.numpy().astype(float)
    wave=np.array(list(map(std,wave)))
    idx=scores.argmax(1).reshape(-1,75)
    book=self.codebook.weight.numpy()
    code=((book[idx]-book[idx[0]])**2).mean((1,2))/book.var()
    loss=((wave-p)**2).mean(1)+.28*(np.diff(wave-p)**2).mean(1)/np.diff(p).var()+.4*code
    def rate(a):
        z=np.lib.stride_tricks.sliding_window_view(a,120,axis=1)[:,::30]
        f=abs(np.fft.rfft((z-z.mean(2,keepdims=True))*np.hanning(120),2048)[:,:,45:206])
        k=f.argmax(2).clip(1,159)
        i,j=np.indices(k.shape)
        l,b,r=[f[i,j,k+d] for d in [-1,0,1]]
        return (k+.5*(l-r)/(l-2*b+r))*1800/2048
    loss+=.15*abs(rate(wave)-rate(p[None])).mean(1)
    return candidates[loss.argmin()]
