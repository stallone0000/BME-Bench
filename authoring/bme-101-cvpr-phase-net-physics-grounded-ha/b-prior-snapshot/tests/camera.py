import numpy as np
from numpy import sin, cos, pi, exp

limits=np.array([
    [467, 127, 68, 1411, 312],
    [467, 205, 114, 1587, 474],
    [455, 149, 98, 1184, 354],
    [470, 278, 126, 2306, 734],
    [460, 145, 108, 1113, 312],
    [455, 194, 99, 1461, 525],
    [459, 131, 67, 1347, 308],
    [456, 141, 118, 1035, 274],
    [478, 218, 87, 2168, 565],
    [472, 183, 111, 1285, 461],
    [466, 189, 135, 1239, 453],
    [484, 221, 182, 1363, 492],
    [466, 187, 113, 1458, 474]])/10000
# Hz, excursion, missing count, half minimum outage length, field amplitude, noise scale
rows=[
(1.19,.042,2,6,.54,.045),(1.51,.064,7,7,.57,.066),
(1.72,.053,4,6,.47,.045),(1.07,.081,10,9,.59,.08),
(1.92,.062,5,6,.53,.052),(1.38,.096,9,7,.56,.056),
(1.28,.046,3,6,.52,.033),(2.12,.042,6,6,.51,.047),
(.97,.075,13,9,.54,.086),(1.62,.059,8,7,.59,.047),
(1.82,.068,10,8,.51,.06),(2.22,.083,12,9,.62,.085)]

def recording(r,k):
    f,d,m,g,scale,noise=rows[r]
    rng=np.random.default_rng([938271,r,k])
    U=rng.uniform
    t=np.arange(-150,840)/30
    def S(freq):
        return sin(2*pi*freq*t+U(0,2*pi))
    if k<2:
        F=f+U(-.04,.04)+d*(.78*S(U(.043,.079))+.31*S(.123))
    else:
        F=f+U(-2,2)/60+1.5*d*(.77*S(U(.1,.18))+.23*S(.27))+S(.041)/30
    assert .75<=F.min()<=F.max()<=2.5
    phase=U(0,2*pi)+np.cumsum(2*pi*F/30)
    if k<2:
        z=(1+.089*S(.096))*sin(phase)+U(.115,.185)*sin(2*phase+U(-1,1))+.043*sin(3*phase+.35)
    else:
        z=np.zeros_like(F)
        for h,(A,delta) in enumerate(zip([1,U(.17,.31),.075],[0,-.75,-1.4]),1):
            w=2*pi*h*F
            alpha=1.3*w
            spring=(1.18*w)**2
            Q=exp(-1j*w/30)
            E=A*(1+.13*S(.232)+.075*S(.065))
            beta=h*phase+delta+(h-1)*(.35*S(.077)+U(-.6,.6))
            force=(E*exp(1j*beta)*(900*(1-Q)**2+30*alpha*(1-Q)+spring*Q)).real
            x=v=0.
            for i,b in enumerate(force):
                v=(b+30*v-spring[i]*x)/(30+alpha[i])
                x+=v/30
                z[i]+=x
    bpm=60*np.convolve(F,np.ones(30)/30,'valid')[-840:]
    z=z[-840:]
    t=t[-840:,None]
    y,x=np.indices((8,8)).reshape(2,64)/7
    s=U(.35,1.38,64)
    p=s*U(.38,.72,64)
    q=s*U(-.78,.78,64)
    angle=2*pi*(1.18*t+x-y)
    def field(rate,axis):
        drift=sin(2*pi*(rate*t+axis+.14*S(.23))+U(0,6.28))
        glint=exp(-40*(axis-.5-.45*S(.31))**2)
        return scale*(.53*drift+.42*glint*S(2.1)+.33*S(.36)*U(-1,1,64)+
                      .39*rng.standard_normal((840,64))+.18*S(.09))
    L=field(f if r%3==0 else .47+.13*r,x)
    C=field(1.18 if r%2 else 1.95,y)
    a=p*L+q*C+.056*sin(angle+U(0,2*pi))
    valid=U(size=a.shape).argsort(axis=1)>=m
    for j in range(4):
        start=150+j*170+rng.integers(0,130)
        valid[start:start+2*g+j]=False
    mask=valid.any(1)&(np.arange(840)>=120)&(np.arange(840)<=833)
    H=np.sqrt(np.mean(np.sort(np.where(valid,abs(a),np.inf)[mask],axis=1)[:,:7]**2))
    assert H<=.60*min(limits[r,0],limits[-1,0])
    # Eliminate frame intercepts by demeaning over valid cells.
    design=np.concatenate([L[:,:,None]*np.eye(64),C[:,:,None]*np.eye(64),
                           sin(angle)[:,:,None],cos(angle)[:,:,None]],axis=2)
    design*=valid[:,:,None]
    sums=design.sum(1)/np.sqrt(valid.sum(1).clip(1))[:,None]
    D=design.reshape(-1,130)
    np.linalg.cholesky(D.T@D-sums.T@sums)
    ref=U(.17,.86,(64,3))*(1+.22*S(.23)+.09*S(1.41))[:,:,None]
    gain=U(.002,.008,64)
    sd=.1+noise*U(0,1,64)*(1+.3*S(.17))
    sd[:,r:r+3]=U(.65,1.6,3)
    G=.032*L+gain*(z[:,None]+a+sd*rng.standard_normal(a.shape))
    depth=np.stack([.032*L+.019*C,G,.032*L-.019*C],axis=-1)
    frames=np.empty((840,64,8))
    frames[:,:,:3]=ref*exp(-depth)*valid[:,:,None]
    frames[:,:,3:6]=ref
    frames[:,:,6]=gain
    frames[:,:,7]=sd
    return frames.reshape(840,8,8,8),a,z,bpm,mask
