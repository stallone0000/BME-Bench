import numpy as np
from bench import read_signal

names = ['chromatic','dark','quadratic','persistence','dropout','drift',
         'correlated','weak','occlusion','glare','slow','fast']
t = np.arange(300)/30
v,u = np.mgrid[-1:1:8j,-1:1:8j].reshape(2,-1)
design = np.array([np.ones(64),u,v,u*v,u*u,v*v])
def normalize(x):
    return (x-x.mean())/x.std()

def bins(x):
    z = np.lib.stride_tricks.sliding_window_view(x,120)[::30]
    power = abs(np.fft.rfft((z-z.mean(1,keepdims=True))*np.hanning(120),18000))**2
    return power[:,400:1801].argmax(1)

def metrics(codec,p,G,ref,g,x):
    y,i = read_signal(codec,x)
    _,j = read_signal(codec,p)
    C = codec.codebook.weight.detach().double().numpy()
    rms = lambda z: np.sqrt(np.mean(z**2))
    r = abs(bins(y)-bins(p))/10
    return np.array([rms(y-p),rms(np.diff(y-p))/rms(np.diff(p)),r.mean(),
                     rms(C[i]-C[j])/C.std(),rms((g-G)[~ref]),
                     r.max(),abs(y).max(),abs(np.diff(y)).max(),abs(g-G).max()])

def pulse(rng,h,codec):
    # Exclude targets with excessive intrinsic quantization error.
    for _ in range(400):
        f = rng.uniform(*[(1.12,1.95),(.85,1.09),(2.02,2.65)][max(0,h-9)])
        a,b,c,d = rng.uniform(0,2*np.pi,4)
        phase = 2*np.pi*f*t+a+.32*np.sin(1.35*t+b)+.12*np.sin(2.8*t+c)
        p = normalize((1+.07*np.sin(1.6*t+d))*(np.sin(phase)
            +rng.uniform(.11,.24)*np.sin(2*phase+c)+.055*np.sin(3*phase+d))
            +.04*np.sin(1.5*t+b))
        y,_ = read_signal(codec,p)
        err = abs(bins(y)-bins(p))
        if (err.max()<=4 and err.mean()<=1.35 and (y-p).std()<.114 and
            np.diff(y-p).std()<.265*np.diff(p).std() and abs(y).max()<1.92 and
            abs(np.diff(y)).max()<1.48):
            return p
    raise RuntimeError('target selection')

def scene(h,k,codec):
    rng = np.random.default_rng(43719221+137*h+k)
    R,N = rng.uniform,rng.normal
    p = pulse(rng,h,codec)
    ref = np.zeros((8,8),bool)
    for i in range(0,8,2):
        for j in range(0,8,2):
            ref[i+rng.integers(2),j+rng.integers(2)] = True
    mask = ref.ravel()
    G = np.clip(5.9+1.6*np.cos(3*u+k)*np.sin(3*v+h)+N(0,1,64),2,10)
    G[rng.choice(np.where(~mask)[0],10 if h==7 else 3,False)] *= .04
    G[mask] = 0
    response = np.array([R(.22,.36),1.,R(.37,.52)])
    lag = (.49 if h==3 else .21)+.11*np.sin(t*2+k)
    lag[0] = 0
    def waves(n,lo,hi):
        return np.sin(2*np.pi*t[:,None]*R(lo,hi,n)+R(0,6.28,n))
    light = (waves(6,.7,2.4)+.5*waves(6,.1,.4)) @ design * (6 if h==2 else 2)
    drift = (3 if h==5 else .9)*waves(64,.05,.22)
    color = (7 if h==0 else 4)*(waves(64,.7,2.7)+(.95 if h==6 else .32)*waves(1,1,2))
    blood = p[:,None]*G+light+drift+color*R(-.94,.94,64)
    D = (blood[...,None]*response+color[...,None]*[1,0,-1]
         +(18*waves(1,.4,2.4)+4*waves(64,.2,2))[...,None])
    for i in range(1,300):
        D[i] += lag[i]*(D[i-1]-D[i])
    I = R(.21 if h==1 else .4,.36 if h==1 else .78,(64,3))*np.exp(-D/1000)
    for _ in range(10 if h in (8,9) else 3):
        j = rng.integers(0,7)+8*rng.integers(0,7)
        start = rng.integers(10,268)
        block = np.s_[start:start+20,j+np.array([0,1,8,9])]
        alpha = (.74 if h==9 else .36)*np.hanning(20)[:,None,None]
        I[block] += alpha*((1.35 if h==9 else R(.1,.85,3))-I[block])
    sigma = .00031 if h==1 else .00019
    rgb = np.clip(np.rint(4095*(I+sigma*np.sqrt(I)*N(size=I.shape))),1,4095)/4095
    for i in rng.choice(np.arange(15,280,12),5 if h==4 else 2,False):
        rgb[i:i+(4 if h==4 else 2)] = np.nan
    return (rgb.reshape(300,8,8,3).astype('f'),ref,response,lag),p,G.reshape(8,8)
