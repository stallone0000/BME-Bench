import numpy as np
from scipy.ndimage import gaussian_filter

# Noise, untracked fraction, slice drift, spike fraction, dropout arc,
# regional length and width, timing, twist and outer wall gain.
REGIMES = [
 (0.72,.18,1.3,.04,3,1.5,1.75, 9, .23,.70),
 (0.85,.14,2.1,.05,2,1.1,2.00,10,-.33,.62),
 (0.64,.30,1.8,.05,5,1.6,1.35,11, .27,.53),
 (0.77,.20,1.2,.08,3,1.3,1.70, 8,-.23,.82),
 (0.68,.24,2.6,.03,4,1.9,1.55,12, .30,.69),
 (0.84,.20,1.7,.04,4,1.4,1.90, 9,-.18,.57),
 (0.70,.18,1.4,.06,6,1.2,1.60,10, .42,.76),
 (0.69,.33,1.0,.04,3,1.6,2.10,11,-.38,.65),
 (0.76,.22,1.8,.05,4,1.7,1.50, 8, .32,.58),
 (0.65,.24,1.6,.07,5,1.2,1.75,10,-.22,.73),
 (0.73,.17,2.2,.04,3,1.5,2.20,11, .25,.61),
 (0.78,.27,1.5,.05,3,1.3,1.65,12,-.29,.78)]
T,R,A,N=24,8,16,130

def make(seed,g,k,decode):
    rng=np.random.default_rng([seed,g,k])
    n,u=rng.standard_normal,rng.uniform
    noise,drop,shift,spike,arc,sr,sj,peak,twist,gain=REGIMES[g]
    c=np.array([u(40,76),k%2,u(54,97),u(154,186)])
    z=n(7).clip(-1.65,1.65)
    b=decode(z,c)
    t=np.arange(T)[:,None,None]
    i=np.arange(R)[None,:,None]
    j=np.arange(A)[None,None,:]
    th=j*np.pi/8
    center=u(0,A)
    row=u(1.5,5.5)
    dx=i-row
    dj=(j-center+.23*dx*n()+8)%16-8
    peak=peak+u(-.7,.7)
    width=u(3,4.2)
    shape=np.exp(-.5*((dx/(sr*u(.9,1.1)))**2+(dj/(sj*u(.9,1.1)))**2))
    dt=t-peak-.25*dx-.18*dj
    pulse=np.exp(-.5*(dt/np.where(dt<0,width*.87,width*1.12))**2)
    mag=u(4.,6.)*shape*pulse
    radial=mag
    tangent=(twist+u(-.12,.12)+.08*dj)*mag
    axial=(u(-.32,.32)+.07*dx)*mag
    patch=np.stack([radial*np.cos(th)-tangent*np.sin(th),
                    radial*np.sin(th)+tangent*np.cos(th),axial],-1)
    # Lower amplitude diffuse deformation beyond the atlas, correlated across wall.
    smooth=gaussian_filter(n((T,R,A,3)),(2,1,1.3,0),mode=['wrap','reflect','wrap','nearest'])
    smooth*=.085/smooth.std()
    d=np.zeros_like(b).reshape(T,2,N,3)
    d[:,:,1:-1]=np.stack((patch+smooth,gain*patch+.9*smooth),1).reshape(T,2,-1,3)
    d=d.reshape(b.shape)
    x=b+d
    y=x.reshape(T,2,N,3).copy()
    # Respiratory and through-cycle bulk translation plus short-axis stack slips.
    bulk=n((1,3))*1.5+np.sin(t[:,:,0]*np.pi/12+u(0,6,3))*u(1,3)+.35*n((T,3))
    y+=bulk[:,None,None,:]
    v=y[:,:,1:-1].reshape(T,2,R,A,3)
    slips=shift*(.7*n((1,R,2))+.5*n((T,R,2))+.7*n((1,R,2))*(t>u(4,20)))
    v[...,:2]+=slips[:,None,:,None,:]
    y+=noise*n(y.shape)
    y+=rng.binomial(1,spike,y.shape[:-1]+(1,))*n(y.shape)*5.
    # Persistent false sector tracks on a single boundary.
    for m in range(3+g%3):
        tt=rng.integers(0,19)
        ii=rng.integers(0,R-1)
        jj=rng.integers(0,A-2)
        v[tt:tt+5,rng.integers(2),ii:ii+2,jj:jj+3]+=n(3)*2.8
    y[rng.random(y.shape[:-1])<drop]=np.nan
    gap=(j-center+((k*19)%48+u(0,1))/3-.13*t)%A<arc
    v[np.broadcast_to(gap[:,None],v.shape[:-1])]=np.nan
    tt=rng.integers(4,14)
    v[tt:tt+2+g%3,:,rng.integers(0,4):5]=np.nan
    return c,y.reshape(T,2*N,3),b,d
