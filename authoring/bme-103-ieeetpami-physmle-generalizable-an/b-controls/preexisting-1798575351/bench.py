import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

N = 1800
C = np.arange(300,1501,60)
T = np.arange(N)/30.
# resting bpm, breathing Hz, cardiac excursion, saturation dip, read SD (milli),
# burst count, mass outages, shading SD (milli), affine SD (milli)
REGIMES = {
    'rest': (73,.23,4,2,.21,42,0,1,4),
    'slow': (61,.18,5,3,.24,55,0,2,5),
    'tachycardic': (117,.31,9,3,.25,62,1,2,6),
    'ramp': (90,.25,19,4,.24,56,1,2,5),
    'fast_breath': (100,.365,7,3,.23,52,0,2,6),
    'slow_breath': (80,.17,7,4,.26,68,1,2,7),
    'desaturation': (84,.26,6,12,.23,60,1,2,5),
    'shading': (89,.28,7,4,.26,66,1,5,8),
    'illumination': (78,.22,5,6,.27,72,2,2,18),
    'read_noise': (94,.27,8,4,.53,55,1,2,6),
    'tracking': (86,.24,6,4,.24,136,2,2,5),
    'compound': (99,.30,11,7,.35,98,3,3,10),
}

def project(x,a):
    y=x-x.mean(axis=1,keepdims=True)
    q=np.linalg.qr(a)[0]
    return y-q@(q.T@y)

def packet(name,i):
    rng=np.random.default_rng([752013,list(REGIMES).index(name),i])
    bpm,f,exc,dip,noise,n,holes,shade,light=REGIMES[name]
    U=rng.uniform
    def osc(period):
        return np.sin(2*np.pi*T/period+U(0,2*np.pi))
    def smooth(rows,s):
        z=gaussian_filter1d(rng.normal(size=(rows,N)),s,axis=1)
        return z/z.std(axis=1,keepdims=True)
    def phase(rate):
        return U(0,2*np.pi)+np.cumsum(rate)*(2*np.pi/30)
    rr=60*(f+U(-.004,.004)+.012*osc(U(34,55)))
    resp=phase(rr/60)
    hr=bpm+U(-2,2)+exc*osc(U(39,62))+U(3.4,4.6)*np.sin(resp)
    phi=phase(hr/60)
    env=1+.22*np.sin(resp+U(-1.5,1.5))+.05*osc(32)
    blue=env*(np.cos(phi)+U(.16,.24)*np.cos(2*phi+U(-.6,.6))
              +U(.05,.09)*np.cos(3*phi+U(-.5,.5)))
    P=U(.00225,.00295)
    blue*=P/np.sqrt(np.mean(blue**2))
    sat=97+.7*osc(47)-dip*np.exp(-.5*((T-U(24,38))/U(7,10))**2)
    anchors=np.array([U(1.23,1.50),U(.45,.69)])
    truth=blue*np.stack([np.interp(sat,[80,100],anchors),np.full(N,2.),np.ones(N)])
    peaks=find_peaks(blue,distance=9,prominence=.25*blue.std())[0]
    l,m,r=blue[peaks-1],blue[peaks],blue[peaks+1]
    beats=peaks+.5*(l-r)/(l-2*m+r)
    tracks=np.array([[v[c-w:c+w].mean() for c in C] for v,w in [(hr,90),(rr,210),(sat,60)]])
    for attempt in range(200):
        xy=rng.permutation(np.indices((5,5)).reshape(2,-1).T/2.-1)
        a=np.c_[np.ones(25),xy]
        g=U(.48,1.52,(25,1))*U(.81,1.19,(25,3))
        bad=np.zeros((25,N),bool)
        damage=np.zeros((25,N,3))
        for j in range(n):
            row,start,d=rng.integers([0,0,30],[25,N,115])
            sl=slice(start,start+d)
            driver=smooth(1,U(1,5))[0,:min(d,N-start)]
            bad[row,sl]=True
            damage[row,sl]+=driver[:,None]*U(-.022,.022,3)
        for start in rng.choice(np.arange(150,1650,100),holes,replace=False):
            rows=rng.choice(25,13,replace=False)
            bad[rows,start:start+25]=True
            damage[rows,start:start+25]+=rng.normal(0,.014,(13,25,3))
        count=(~bad).sum(0)
        reg=count>=13
        if (bad.mean()>.28 or count.min()<3 or (~reg).sum()>130 or
            np.diff(np.r_[-1,np.flatnonzero(reg),N]).max()>46):
            continue
        signal=g[:,None,:]*truth.T
        S=np.zeros_like(signal)
        masks,ix=np.unique(~bad[:,reg],axis=1,return_inverse=True)
        frames=np.flatnonzero(reg)
        for j,rows in enumerate([np.ones(25,bool),*masks.T]):
            basis=np.stack([project(g[rows]*v,a[rows]) for v in
                            [[1,0,0],[0,2/np.sqrt(5),1/np.sqrt(5)]]])
            if np.linalg.svd(basis.reshape(2,-1),compute_uv=False)[-1] < (.05 if j else .08)*np.sqrt(rows.sum()):
                break
            if j:
                idx=frames[ix.ravel()==j-1]
                S[np.ix_(rows,idx)]=basis[0,:,None]*truth[0,idx,None]+basis[1,:,None]*np.sqrt(5)*blue[idx,None]
        else:
            drift=.036*smooth(25,85)
            gray=shade*.001*smooth(25,4)[:,:,None]
            chroma=gray*U(-.04,.04,(25,1,3))
            read=rng.normal(size=signal.shape)*U(.42,1,(25,1,3))*noise*.001
            if (abs(drift).max()>.19 or np.mean(chroma**2)>(.07*P)**2 or
                np.mean(read**2)>(.55*P)**2):
                continue
            field=(a@smooth(9,3).reshape(3,-1)).reshape(signal.shape[0],3,N).transpose(0,2,1)
            obs=signal*(1+drift[:,:,None])+gray+chroma+read+damage+light*.001*field
            if abs((S*(obs-signal)).sum())>.03*(S*S).sum():
                continue
            query=rng.normal(size=(25,N,6))
            refs=rng.normal(0,.005,size=obs.shape)
            raw=obs.copy()
            for j,col in enumerate([[.83,.16,.04],[.12,.91,.21],[.07,.14,.79]]):
                x=np.roll(query[:,:,:3],j,axis=2)
                z=(x-x.mean(2,keepdims=True))/np.sqrt(x.var(2,keepdims=True)+1e-5)
                raw+=2*refs[:,:,j,None]*np.array(col,dtype='f4')/(1+np.exp(-z))
            return (np.concatenate([raw,refs],2),query,g,xy,anchors,C),(truth,beats,tracks)
    raise RuntimeError(name)
