"""Regional packets with drifting rhythmic power and synchronized lead loss."""
import math
import numpy as np
import torch

# primary band, spread, lateral focus, loss pattern, simultaneous gaps, modulation
CASES = [
    (10,1.2,8,'rear',11,0.6),
    (21,3.4,4,'left',12,0.75),
    (3,1.1,16,'front',11,0.9),
    (13,1.4,17,'cross',12,1.3),
    (7,1.8,13,'right',12,0.85),
    (31,4.6,10,'front',12,0.7),
    (6,1.5,18,'rear',12,1.0),
    (16,2.6,12,'left',13,1.15),
    (2,0.9,9,'right',12,1.2),
    (39,6.0,5,'cross',12,0.9),
    (11,2.8,14,'left',12,0.9),
    (24,4.0,15,'right',13,0.65),
]
XY=np.array([[-.31,.91],[.31,.91],[-.44,.49],[.44,.49],[-.49,0],[.49,0],
             [-.44,-.49],[.44,-.49],[-.31,-.91],[.31,-.91],[-.8,.52],[.8,.52],
             [-.96,0],[.96,0],[-.8,-.52],[.8,-.52],[0,.49],[0,0],[0,-.49]])
XYZ=np.c_[XY,np.sqrt(1-(XY**2).sum(1))]

def sample(i, seed, m):
    hz,bw,focus,mode,count,strength=CASES[i]
    rng=np.random.default_rng([seed,i])
    n=10
    size=n*200
    t=np.arange(size)/200
    freq=np.fft.rfftfreq(size,0.005)
    k=32
    # Equivalent current dipoles in a homogeneous conductor.
    signals=rng
    rng=np.random.default_rng([513,i])
    site=np.r_[rng.permutation(19),rng.choice(19,k-23),np.full(4,focus)]
    v=XYZ[site]+rng.normal(0,.15,(k,3))
    v/=np.linalg.norm(v,axis=1,keepdims=True)
    delta=XYZ[:,None]-v*rng.uniform(.51,.76,(k,1))
    orient=v+rng.normal(0,.55,(k,3))
    lead=(delta*orient).sum(2)/np.linalg.norm(delta,axis=2)**3
    lead-=lead.mean(0)
    lead/=lead.std(0)
    centers=np.r_[np.tile([2.5,6.,10.,14.,20.,26.,36.],4)*rng.uniform(.85,1.15,28),np.full(4,hz)]
    widths=np.r_[centers[:28]*rng.uniform(.14,.35,28)+.45,np.full(4,bw)]
    h=np.exp(-.25*((freq-centers[:,None])/widths[:,None])**2)
    h[:,(freq<.4)|(freq>75)|(abs(freq-60)<1)]=0
    h/=np.sqrt((h*h).sum(1,keepdims=True)*2/size)
    amp=(10/centers)**.24
    amp[-4:]*=1.65
    env=.65+.26*np.sin(2*np.pi*t*rng.uniform(.16,.65,(k,1))+rng.uniform(0,6,(k,1)))
    for q in range(4):
        env+=strength*np.exp(-.5*((t-rng.uniform(0,n,(k,1)))/rng.uniform(.12,.6,(k,1)))**2)
    env*=amp[:,None]
    env*=.088/np.sqrt((env**2).sum(0).mean())
    # ADC noise before re-referencing.
    floor=np.full(freq.shape,.012)
    rng=signals
    src=np.fft.irfft(np.fft.rfft(rng.normal(size=(k,size)))*h)*env
    y=lead@src+np.fft.irfft(np.fft.rfft(rng.normal(size=(19,size)))*floor)
    y-=y.mean(0)
    lost=np.zeros((19,n),bool)
    x0,y0=XY.T
    zone=dict(left=-x0,right=x0,rear=-y0,front=y0,cross=np.abs(x0)*2-1)[mode]
    hardware=np.random.default_rng([714,i])
    for j in range(n):
        rank=hardware.normal(size=19)+zone*(.75+.55*np.sin(j))+lost[:,j-1]*.5
        lost[np.argsort(rank)[-count:],j]=True
    y=torch.tensor(y.reshape(1,19,n,200),dtype=torch.float32)
    lost=torch.tensor(lost[None])
    raw=y.masked_fill(lost[...,None],0)
    with torch.no_grad():
        z=m(y)[...,:16].contiguous()
    sigma=.055
    noise=rng.normal(size=z.shape)*sigma
    noise+=rng.normal(size=z.shape)*1.8*(rng.random(z.shape)<.045)
    packet=z+torch.tensor(noise,dtype=z.dtype)
    params=[torch.tensor(x,dtype=y.dtype) for x in (lead,h,env,floor)]
    return (raw,lost,*params,packet,sigma),y,z
