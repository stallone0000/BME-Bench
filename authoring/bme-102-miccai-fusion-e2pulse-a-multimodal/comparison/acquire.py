import numpy as np
from scipy.ndimage import gaussian_filter1d

groups = 'rest brady tachy respiratory alternating wrist_motion face_motion flicker wrist_loss face_loss simultaneous reversals'.split()
t = np.arange(960)
knots = np.linspace(0,958,5)

def pulse(i,j):
    rng=np.random.default_rng([17203,i,j])
    period=[49,60,38,51,48,46,50,43,47,53,49,45][i]+j-2
    y=np.zeros(960)
    b=-rng.uniform(0,period)
    while b<1020:
        phase=b/42
        width=1.16*(period/49)**.35*rng.uniform(.95,1.05)
        u=(t-b)/width
        def bump(c,s):
            return np.exp(-.5*((u-c)/s)**2)
        y+=(1+(.083*(-1)**int(round(b/period)) if i==4 else 0)+.055*np.sin(phase)+rng.uniform(-.03,.03))*(
            bump(0,4.35+1.35*np.tanh(u/5))+.34*bump(6,9)-(.15+.03*np.sin(phase))*bump(9+.45*np.cos(phase),2.3)+
            (.22+.05*np.cos(phase))*bump(14,3.6))
        b+=period*(1+(.115 if i==3 else .048)*np.sin(phase)+rng.uniform(-.024,.024))
    y=(y-y.mean())/y.std()
    return y,np.diff(y,prepend=y[0]),gaussian_filter1d(y,2.6,radius=10,mode='nearest')

def acquire(i,j):
    g=np.random.default_rng([854913,i,j])
    y,e,r=pulse(i,j)
    d=g.uniform(-4.4,4.4,5)
    if i==11:
        d=(-1)**(j+np.arange(5))*g.uniform(3,5,5)
        d[j]=5*(-1)**j
    f=t[::2]
    face=np.interp(f+np.interp(f,knots,d),t,r)
    data={}
    for tag,x in [('e',e),('r',face)]:
        wrist=tag=='e'
        n=len(x)
        s=t[:n]*960/n
        spatial=np.repeat([-1.,-.4,.4,1.],3)
        sens=g.uniform(.65,1.45,12)*np.tile([1,-1] if wrist else [.45,1.65,.35],6 if wrist else 4)
        basis=np.stack([sens,g.uniform(.8,1.2,12),spatial+g.normal(0,.11,12)],1)
        motion=(i==(5 if wrist else 6))
        scale=.48 if wrist else 1.5
        field=np.sin(s*(.11+.000052*s))+gaussian_filter1d(g.normal(size=n),4)*3
        if i==7:
            field+=np.sign(np.sin(s*.16))*2
        drift=np.cos(s/36)+np.sin(s/7+np.cos(s/33))
        v=np.stack([x,scale*field*(1+3*motion),scale*drift],1)@basis.T
        sd=(.040 if wrist else .084)*g.uniform(.55,1.5,(1,12))*(1+.33*np.sin(s[:,None]/37+g.uniform(0,6,12)))
        v+=g.normal(size=v.shape)*sd
        for _ in range(52 if motion else 26):
            length=g.integers(5,29)
            start=g.integers(n-length+1)
            cols=g.choice(12,g.integers(1,4),replace=False)
            v[start:start+length,cols]+=scale*g.normal(size=len(cols))*np.hanning(length)[:,None]
        valid=g.random(v.shape)>.055
        # A shared displacement across nearby tiles projects onto their
        # local sensitivity. The underlying calibrated basis stays fixed.
        jitter=np.random.default_rng([2424,i,j,int(wrist)])
        for start in range(24,n-36,52 if wrist else 38):
            k=start+jitter.integers(12)
            span=jitter.integers(14,25)
            cols=(jitter.integers(12)+np.arange(4))%12
            phase=np.arange(span)*jitter.uniform(.18,.55)+jitter.uniform(0,6)
            slip=np.sin(phase)*np.hanning(span)**.5
            v[k:k+span,cols]+=scale*slip[:,None]*sens[cols]
        # Simultaneous transport interruptions with unequal recovery times.
        transport=np.random.default_rng([7091,i,j])
        for k in np.arange(90,900,195)+transport.integers(-45,46,5):
            valid[(s>=k)&(s<k+(18 if wrist else 11))]=False
        for _ in range(5):
            k=g.integers(30,n-30)
            valid[k:k+g.integers(2,6)]=False
        if i==(8 if wrist else 9):
            for k in range(60,n-30,103):
                valid[k:k+(10 if wrist else 12)]=False
        if i==10:
            for k in [164,434,748]:
                valid[(s>=k)&(s<k+5)]=False
        if wrist:
            v=np.rint(v*512)/512
        for key,val in zip(('value','basis','sd','valid'),(np.where(valid,v,0.),basis,sd,valid)):
            data[tag+'_'+key]=val
    return data,y,d
