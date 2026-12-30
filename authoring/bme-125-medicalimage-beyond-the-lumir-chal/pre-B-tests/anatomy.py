import numpy as np
from scipy.ndimage import gaussian_filter as blur, map_coordinates

families = ['pose','anisotropy','contrast','bias','ghost','focal']
def sample(a,p):
    return map_coordinates(a,p,order=1,mode='nearest',prefilter=False)

def exp(v,x,n=7):
    u=v/(2**n)
    for _ in range(n):
        p=x+u
        u=u+np.stack([sample(c,p) for c in u])
    return u

def pair(i):
    rng=np.random.default_rng(351722+193*i)
    k=i%6
    shape=[(44,48,42),(32,52,46),(48,46,44),(42,50,48),(46,54,42),(48,52,44),
           (46,56,42),(48,48,32),(42,50,46),(44,48,42),(48,52,40),(46,50,48)][i]
    s=np.array([160,198,168])/shape
    x=np.indices(shape,dtype=float)
    center=(np.array(shape)-1)[:,None,None,None]/2
    scale=s[:,None,None,None]
    y=(x-center)*scale
    def noise(sigma):
        a=blur(rng.normal(size=shape),sigma/s,mode='reflect')
        return (a-a.mean())/a.std()
    # Smooth stationary material motion in physical coordinates
    omega=rng.normal(size=3)
    omega*= (.052 if k==0 else .028)/np.linalg.norm(omega)
    spin=np.cross(omega,y,axisb=0,axisc=0)
    shift=rng.uniform(-3,3,(3,1,1,1))
    v=(shift+spin+np.stack([noise(23+i%3*2) for _ in range(3)])*(1.95 if k==0 else 2.45))/scale
    truth=[exp(sign*v,x) for sign in (1,-1)]
    # Shared material coordinates for both acquisitions
    folds=noise(5.4)
    texture=noise(3.3)
    asym=noise(12)
    vent=rng.uniform(0.85,1.35)
    def scan(j):
        p=x+exp((.5-j)*v,x)
        z,a,b=(p-center)*scale
        f,t,h=[sample(c,p) for c in (folds,texture,asym)]
        side=(b>0)
        l=np.abs(b)
        r=np.sqrt((z/66)**2+(a/84)**2+(b/69)**2)+.021*h
        brain=(r<1)&~((l<1.8)&(z>8))
        cortex=r+.067*f>.78
        sulci=(r>.61)&(f>1.07)
        csf=((l-12)/9)**2+((a+3)/33)**2+((z-4-5*np.cos(a/15))/9)**2<vent
        deep=((l-24)/13)**2+((a-4)/24)**2+((z+6)/14)**2<1
        lab=np.select([csf,deep,z<-33,cortex&(a<-22),cortex&(a>22),cortex,a<0],
                      [1,2,3,4,5,6,7],default=8)
        lab=np.where(brain,lab+8*side,0).astype('uint8')
        white,grey,fluid=(.68,1.09,1.68) if (k==2 or i==10) else (1.46,1.,.32)
        signal=np.select([csf|sulci,deep,cortex],[fluid,grey*.94,grey],default=white)
        signal=signal*np.clip(1+.115*t+.064*h,.5,1.55)
        if k==5 and j:
            signal+=.62*np.exp(-((z-14)**2+(a+24)**2+(b-29)**2)/190)
        signal*=np.exp((.115 if k==3 else .035)*noise(44))
        signal=blur(signal*brain,(1.65+.35*j)/s)
        if k==4 and j:
            signal=.92*signal+.08*np.roll(signal,9,axis=1)
        signal+=rng.normal(0,.043 if k==4 else .017,shape)
        image=np.clip(signal*brain*rng.uniform(.8,1.4),0,4).astype('f')
        points=np.concatenate([rng.choice(np.flatnonzero(lab==c),32,replace=False) for c in range(1,17)])
        return image,lab,points
    return s,x,truth,[scan(0),scan(1)]
