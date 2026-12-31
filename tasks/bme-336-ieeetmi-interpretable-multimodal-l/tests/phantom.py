"""Private reproducible paired-view repeat acquisitions."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.special import expit

# translation, excursion, rotation, detector, rows, line faults, noise, change, burst, motion
CASES = [
 (3,1.2,.12,1.,19,3,.024,1.,0,0),
 (4,2.7,.15,1.,20,3,.022,1.,0,1),
 (3,1.6,.24,1.5,21,2,.026,1.,0,0),
 (3,1.5,.13,1.,15,2,.026,1.,0,0),
 (4,1.7,.14,1.,20,5,.022,1.,0,0),
 (3,1.7,.13,1.,21,3,.044,1.,0,0),
 (3,2.,.14,.9,20,3,.025,1.45,0,0),
 (4,1.5,.13,1.,18,2,.025,1.,1,0),
 (3,1.6,.15,1.9,18,3,.024,1.,0,2),
 (4,2.2,.18,1.3,17,4,.032,1.2,1,1),
]
N=48
T=10
Y,X=np.indices((N,N))-23.5
time=np.arange(T)[:,None,None]*2*np.pi/T
roi=X**2+Y**2<=20**2

def anatomy(r, severity, loads):
    # Atrial reservoir and ventricular emptying are oppositely phased.
    w,h,rv = r.uniform(.92,1.09,3)
    lag = r.uniform(-.17,.17)
    base = r.uniform(.24,.37)
    load, contract, atrial, septum = (r.uniform(-1,1,4) if loads is None else loads)*severity
    scans=[]
    for v in range(2):
        field = gaussian_filter(r.normal(size=X.shape),1.3)
        scans_v=[]
        for visit in (0,1):
            def blob(cx,cy,rx,ry,tilt=0):
                u=X-cx+tilt*(Y-cy)
                d=np.hypot(u/rx,(Y-cy)/ry)
                return expit((1-d)*np.minimum(rx,ry)*3.7)
            s=(1-np.cos(time+.22*np.sin(time)+lag*visit))/2
            q=(1-np.cos(time-.24+lag*visit))/2
            d=visit*load
            lv=w*(1+.085*d)*(1-(base+.09*contract*visit)*s)
            wall=2.25+.8*s+.2*d
            # Low contrast stationary thorax, pericardial rim and vessels
            z=.10*blob(0,0,20,21)+.28*blob(-12,-11,2,2)+.38*blob(11,-12,1.7,1.7)
            z=z+.05*field
            def draw(z,cx,cy,rx,ry,thick,tilt=0,blood=.89):
                outer=blob(cx,cy,rx+thick,ry+thick,tilt)
                cavity=blob(cx,cy,rx,ry,tilt)
                return z*(1-outer)+.30*outer+(blood-.30)*cavity
            if v==0:
                # Four chambers, annular descent, long axis shortening
                ay=-8+1.3*s
                z=draw(z,-7,ay,4.8*rv,4.4+1.1*s,1.,-.12,.74)
                z=draw(z,5,ay,(5.2+.85*visit*atrial)*(1+.12*s),4.6+1.25*s+.5*d,1.,.1,.78+.04*s)
                z=draw(z,-6,6+q,5.8*rv*(1-.23*q),8.6*h-1.6*q,1.45,-.17,.8)
                z=draw(z,5+.45*s+visit*.38*septum,6+s,5.1*lv,8.5*h-1.7*s+.42*d,wall,.13)
                z-=.22*blob(7,8,1,1.4)
            else:
                # Short axis, crescent RV, septal excursion and papillary muscles
                z=draw(z,-5,.3+q,8.2*rv*(1-.19*q),9.5*rv-1.7*q,1.4,.18,.78)
                cx=4+.7*s+visit*.65*septum
                z=draw(z,cx,.6,7.1*lv,7.3*lv,wall)
                z-=.32*(blob(cx+2*lv,3*lv,1.,1.1)+blob(cx+2*lv,-3*lv,.82,1.16))
            z+=.025*np.sin(time+.5)*blob(0,0,15,15)
            z+=.055*field*blob(0,0,17,17)
            scans_v.append(np.clip(gaussian_filter(z,(0,.42,.42)),0,1))
        scans.append(scans_v)
    return np.moveaxis(np.array(scans),1,0)

def make(seed, family, loads=None):
    r=np.random.default_rng(seed)
    tr,dr,ang,det,nrow,fault,noise,change,burst,motion=CASES[family]
    prior,truth=anatomy(r,change,loads)
    ref=np.array([[[4.,15],[5,-2],[-6,-2]],[[-2,6],[-2,-6],[-13,1]]])+23.5
    pose=np.zeros((2,2,T,4))
    obs=np.empty((2,2,3,2))
    sigma=r.uniform(.45,1.25,(2,2,3))*det
    k=np.zeros((2,2,T,N,N),complex)
    sampled=np.zeros(k.shape[:-1],bool)
    for v,j in np.ndindex(2,2):
        theta=r.uniform(-ang,ang)
        scale=r.uniform(.94,1.06)
        a,b=scale*np.array([np.cos(theta),np.sin(theta)])
        offset=r.uniform(-tr,tr,2)
        u=time.reshape(T,1)+r.uniform(0,6.28)
        drift=dr*np.sin(u)*r.uniform(.45,1,(1,2))*r.choice([-1,1],(1,2))
        drift+=r.normal(0,.14,(T,2))
        if motion==1:
            drift[r.integers(2,8):]+=r.uniform(-2,2,2)
        if motion==2:
            drift+=r.normal(0,.65,(T,2))
        drift-=drift.mean(0)
        obs[v,j]=ref[v]@np.array([[a,b],[-b,a]])+23.5+offset
        obs[v,j]+=r.normal(size=(3,2))*sigma[v,j,:,None]
        if r.random()<.45:
            obs[v,j,r.integers(3)]+=r.uniform(-5,5,2)
        for f,(dx,dy) in enumerate(drift+offset):
            pose[v,j,f]=a,b,dx,dy
            xx,yy=X-dx,Y-dy
            grid=np.array([a*yy-b*xx,a*xx+b*yy])/scale**2+23.5
            img=map_coordinates(truth[v,f],grid,order=1,mode='grid-constant')
            raw=np.fft.fft2(img,norm='ortho')
            freq=np.minimum(np.arange(N),N-np.arange(N))
            p=(freq>2)/(1+(freq/10)**2)
            rows=np.r_[0,1,2,N-2,N-1,r.choice(N,nrow-5,replace=False,p=p/p.sum())]
            count=fault+int(burst and 3<=f<=5)*4
            bad=r.choice(rows[1:],count,replace=False)
            # Intershot displacement and phase discontinuity
            dv,du=r.uniform(-6,6,2)
            raw[bad]*=np.exp(1j*(r.uniform(-2.5,2.5)-2*np.pi*(
                dv*np.fft.fftfreq(N)[bad,None]+du*np.fft.fftfreq(N))))
            raw+=noise*(r.normal(size=raw.shape)+1j*r.normal(size=raw.shape))
            sampled[v,j,f,rows]=True
            k[v,j,f,rows]=raw[rows]
    data=dict(k=k,sampled=sampled,prior=prior,anchors=ref+23.5,
              observed=obs,sigma=sigma,roi=roi)
    return data, (pose,truth)

COUNT=10

def suite(key):
    # Stratify changes in cardiac function within each scanner family.
    for f in range(len(CASES)):
        r=np.random.default_rng([key, f])
        loads=np.stack([r.permutation(COUNT) for _ in range(4)],axis=1)
        loads=(loads+r.uniform(.25,.75,loads.shape))*2/COUNT-1
        for i in range(COUNT):
            yield f,make([key,f,i,71],f,loads[i])
