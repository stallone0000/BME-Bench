import numpy as np
from scipy.ndimage import gaussian_filter1d

names = ('fractional','rapid','long','alternans','gain','turn','receiver','motion','bursts','echo','respiration','combined')

def record(k, i):
    rng = np.random.default_rng([67341219,k,i])
    u, rand = rng.uniform, rng.normal
    t = np.arange(32)
    phase = u(0,6.28)
    rr = 160+26*np.sin(t[1:]*.32+phase)+rand(0,8,31)
    if k==1: rr = u(105,125,31)
    if k==2: rr = u(205,235,31)
    if k in (3,11): rr = 164+(-1.)**t[1:]*u(32,57,31)+rand(0,6,31)
    if i==0: rr[0:2]=105,235
    r = np.cumsum(np.r_[u(90,135),np.clip(rr,105,235)])
    n = int(np.ceil(r[-1]+u(125,159)))
    s,d = (.62*np.sin(t*u(.23,.56)+u(0,6.28))+u(-.31,.31,32) for _ in range(2))
    if k==3: s = .33*s+.65*(-1.)**t
    if k in (1,11): d[::5]=.94
    if i==2: s[:2],d[:2]=[-1,1],[1,-1]
    g = u(.81,1.19,32)
    if k==4: g[::2],g[1::2]=.75,1.25
    p = (.98 if k in (5,11) else .76)*np.sin(t*u(.13,.27)+phase)
    lag=np.arange(-32,33)
    def atom():
        freq=u(.43,.86,(50,1))
        x=lag-rand(0,2,(50,1))
        a=rand(size=(50,1))*np.cos(freq*x+u(0,6.28,(50,1)))*np.exp(-.5*(x/u(5,9))**2)
        return a/np.linalg.norm(a)
    kernel=[]
    for b in range(2):
        a=atom()
        if b:
            # Part of the closing vibration excites the same chest mode.
            a = .24*kernel[0][0] + np.sqrt(1-.24**2)*a
            a /= np.linalg.norm(a)
        mix=(.52 if k in (5,11) else .33)*(1-2*b)
        kernel.append([a,mix*a+.46*atom()])
    kernel=np.array(kernel)*(76 if k!=4 else 70)
    scale=np.exp(u(-.95 if k==6 else -.4,.95 if k==6 else .4,(50,1)))
    field=rand(size=(50,4))
    def background(m):
        x=rand(size=(50,m))*scale
        motion=gaussian_filter1d(rand(size=(4,m)),1.5,axis=1)
        x+=field@(motion*(1+.73*np.sin(np.arange(m)*.008+u(0,6.28,(4,1)))))*(3 if k==7 else 1)
        x+=rand(size=(50,1))*np.sin(np.arange(m)*u(.005,.014)+u(0,6.28))*(2 if k==10 else .25)
        return x
    radar,quiet=background(n),background(1600)
    def add(c,b,h,v):
        j=int(c)
        for shift,w in [(j,1-(c-j)),(j+1,c-j)]:
            lo,hi=max(0,shift-32),min(n,shift+33)
            if hi>lo:
                radar[:,lo:hi]+=w*h*(kernel[b,0]+v*kernel[b,1])[:,lo-shift+32:hi-shift+32]
    for j in range(32):
        c=r[j]+15-5*s[j]+2*d[j]
        add(c,0,g[j]*(1+.36*s[j]),p[j])
        add(c+56+12*d[j]-5*s[j],1,.7*g[j]*(1-.36*s[j]),p[j])
        if rng.random() < (.72 if k in (9,11) else .43):
            add(c+u(43,68),0,u(.32,.82),u(-1,1))
    for _ in range(19 if k in (8,11) else 4):
        j=rng.integers(n-41)
        radar[rng.choice(50,4,replace=False),j:j+41]+=rand(size=(4,41))*(6 if k==8 else 3)
    return (radar,quiet,kernel),np.column_stack((r,s,d))
