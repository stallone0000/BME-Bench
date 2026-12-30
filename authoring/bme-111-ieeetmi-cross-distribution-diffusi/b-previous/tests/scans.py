import numpy as np
from scipy.ndimage import convolve1d
from geometry import setup

# family, size, angular samples, channels, radius ratio, pitch, spread, noise
GRID = [
 ('sparse',48,28,85,2.2,.70,.20,.009),
 ('sparse',48,31,81,3.4,.74,.19,.011),
 ('excursions',48,40,77,2.5,.78,.16,.014),
 ('excursions',56,39,93,2.9,.75,.18,.013),
 ('dropout',48,39,79,1.8,.75,.19,.013),
 ('dropout',56,40,95,2.6,.73,.20,.012),
 ('motion',48,38,75,4.,.81,.17,.012),
 ('motion',56,40,97,2.,.70,.19,.011),
 ('impulses',48,40,81,2.4,.75,.18,.018),
 ('impulses',48,39,85,1.5,.70,.21,.020),
 ('focal',56,40,99,3.,.72,.16,.010),
 ('focal',64,40,109,2.2,.70,.21,.009),
]

def operator(data,d,x,transpose=False):
    shape=data['y'].shape
    if transpose:
        p=x
    else:
        p=np.stack([m@a.ravel() for m,a in zip(data['rays'],x)]).reshape(shape)
    s=(-.5 if transpose else .5)*d[...,None]
    q=.56*p
    q[...,1:]+=(.22-s)*p[...,:-1]
    q[...,:-1]+=(.22+s)*p[...,1:]
    if transpose:
        return np.stack([m.T@a.ravel() for m,a in zip(data['rays'],q)]).reshape(2,*data['mask'].shape)
    return q

def scan(i):
    family,n,v,b,r,p,h,noise=GRID[i]
    rng=np.random.default_rng(570213+7919*i)
    u=rng.uniform
    a=u(-4,7)+2*np.pi/v*(np.arange(v)+np.array([[0],[.49]])+u(-.21,.21,(2,v)))
    shape=(2,v,b)
    data=setup(dict(n=n,angle=a,radius=r*n,pitch=p,spread=h,y=np.zeros(shape)))
    y,x=(np.indices((n,n))-(n-1)/2)/n
    phi=u(-.45,.45)
    X=x*np.cos(phi)+y*np.sin(phi)-u(-.04,.04)
    Y=y*np.cos(phi)-x*np.sin(phi)-u(-.035,.035)
    z=np.zeros((2,n,n))
    for k in range(2):
        def oval(cx,cy,w,l,value):
            z[k,((X-cx)/w)**2+((Y-cy)/l)**2<=1]=value
        oval(0,0,.365,.407,1.035)
        oval(0,0,.332,.377,.95)
        oval(-.148,-.06,.134,.22,.31+.018*k)
        oval(.142,-.083,.119,.19,.42)
        oval(.02,.238,.077,.082,1.68)
        oval(.02,.238,.042,.045,1.11)
        oval(-.044,.045,.047,.058,1.26)
        oval(.156,.183,.085,.051,1.1)
        oval(-.17+k*(.032 if family=='focal' else .009),-.15,.036,.042,.86)
        if k:
            oval(.14,-.04,.045 if family=='focal' else .025,.033,.79)
    for j in range(7):
        cx,cy=u(-.2,.2,2)
        region=(X-cx)**2+(Y-cy)**2<u(.016,.046)**2
        z[:,region]+=u(-.18,.24)
    z+=rng.normal(0,.004 if i%2 else .002,z.shape)*(z>0)
    for axis in (1,2):
        z=convolve1d(z,[h,1-2*h,h],axis=axis)
    z=np.clip(z,0,2.5)*data['mask']
    d=np.clip(.13*np.sin(a*3)+rng.normal(0,.19 if family=='motion' else .087,a.shape),-.39,.39)
    enc=np.clip(d+rng.normal(0,.102,a.shape),-.4,.4)
    valid=rng.random(shape)>.022
    for k in range(2):
        j=rng.integers(0,b-7)
        valid[k,5:10,j:j+6]=False
        if family=='dropout':
            valid[k,13+k]=False
            valid[k,24:31,b//2:b//2+5]=False
    d[~valid.any(-1)]=enc[~valid.any(-1)]
    c=rng.normal(0,.135,b)
    ids=rng.choice(b,7 if family=='excursions' else 3,replace=False)
    c[ids]=rng.choice([-1,1],len(ids))*u(.67,1.38,len(ids))
    clean=operator(data,d,z)+c
    sigma=noise*u(.72,1.28,shape)
    spikes=rng.random(shape)<(.015 if family=='impulses' else .003)
    data.update(valid=valid,encoder=enc,sigma=sigma,
                y=np.where(valid,clean+rng.normal(size=shape)*sigma+spikes*rng.normal(0,.57,shape),0.))
    return data,z,d,c,clean
