"""Registered triangular RV endocardial phantoms. Distances in mm."""
import numpy as np

# aperture, noise floor, loss, burst rate, clutter, shape, narrowing, drift, foci
REGIMES = [
    (.74,.24,.13, .10,.04, 0., .0, .68,2),
    (.55,.21,.12, .11,.02, .5,.25, .71,2),
    (.82,.23,.21, .14,.05,-.8,.10, .57,3),
    (.66,.28,.11, .09,.04, .7,.02, .66,2),
    (.72,.22,.16, .19,.08,-.4,.12, .79,3),
    (.82,.25,.22, .12,.04, .6,.32, .65,2),
    (.64,.22,.19, .15,.05, .8,.11, .82,3),
    (.77,.24,.11, .18,.07,-.6,.24, .70,2),
    (.60,.24,.10, .14,.05,-.2,.16, .92,2),
    (.72,.21,.25, .17,.06, .1,.22, .80,3),
    (.80,.25,.14, .16,.07,-.5,.35, .77,3),
    (.68,.24,.17, .12,.04, .4,.28, .85,2),
]

def unit(x):
    return x / np.linalg.norm(x,axis=-1,keepdims=True)

def template(shape, narrow):
    m,n=10,16
    i,j=np.indices((m,n)).reshape(2,-1)
    t=.08+.92*i/(m-1)
    q=j*2*np.pi/n
    s,c=np.sin(q),np.cos(q)
    r=np.sqrt(t*(2-t))*(1-narrow*t**4)
    x=(23+2*shape)*r*c+7*t**2
    y=(14-shape)*r*(s+.48*c*c)+3*t*c
    z=(62+5*shape)*t+5*t**3*c
    xyz=np.c_[x,y,z]
    a,b=(i[:-n]*n+j[:-n]),(i[:-n]*n+(j[:-n]+1)%n)
    f=np.vstack((np.c_[a,b,a+n],np.c_[a+n,b,b+n]))
    edge=xyz[f[:,1:]]-xyz[f[:,0:1]]
    normal=unit(np.cross(edge[:,0],edge[:,1]))
    circ=unit(np.cross(normal,[.11,0,1]))
    long=np.cross(circ,normal)
    angle=.4*np.sin(q[f[:,0]])+.45*(1-t[f[:,0]])
    alt=long*np.cos(angle[:,None])+circ*np.sin(angle[:,None])
    dual=np.linalg.pinv(edge)
    h=np.stack([np.einsum('fi,fij->fj',v,dual) for v in (long,alt,circ)],axis=2)
    H=np.concatenate((-h.sum(axis=1,keepdims=True),h),axis=1)

    rad=np.c_[c,s,0*s]
    tangent=np.c_[-s,c,0*s]
    axis=np.c_[0*s,0*s,1+0*s]
    mean=np.c_[-.19*(x-7*t*t),-.26*(y-3*t*c),-.225*z]+.85*r[:,None]*tangent
    modes=np.stack([np.c_[x-7*t*t,y-3*t*c,0*s]*.039,
                    axis*(.048*z)[:,None],rad*(.74*r*c)[:,None],
                    axis*(1.1*r*s)[:,None],axis*(1.2*r*c)[:,None],
                    tangent*(1.7*t*r)[:,None],rad*(.8*r*s)[:,None],
                    axis*np.sin(np.pi*t)[:,None],rad*(r*np.cos(2*q)*.64)[:,None],
                    tangent*(.7*r*s)[:,None],rad*(.72*r*np.sin(2*q))[:,None],
                    tangent*(.8*r*c)[:,None]],axis=-1)
    centers=np.array([p*n+k for p in [1,3,5,7,9] for k in range(0,n,2)])
    dt=t[:,None]-t[centers]
    dq=2*np.sin((q[:,None]-q[centers])/2)
    envelope=np.exp(-.5*((dt/.143)**2+(dq/.575)**2))
    focal=np.stack((rad,axis),axis=-1)[:,:,None,:]*envelope[:,None,:,None]
    return xyz,f,H,mean,modes,focal,t,q

def valid(x,f,u):
    p=x[f]; v=(x+u)[f]
    def area(z):
        return np.cross(z[:,1]-z[:,0],z[:,2]-z[:,0])
    n=area(p)
    return np.sum(area(v)*n,axis=1)/np.sum(n*n,axis=1)

def cohort(seed,index,K=72):
    rng=np.random.default_rng([seed,index])
    aperture,sd,loss,burst,clutter,shape,narrow,drift,ns=REGIMES[index]
    if index in (2,4,6,7,8,9,10,11):
        burst+=.065
    xyz,f,H,mean,modes,focal,t,q=template(shape,narrow)
    V=len(xyz)
    B=6
    theta=np.arange(B)*np.pi/3+index*.29
    probes=np.c_[aperture*np.cos(theta),aperture*np.sin(theta),-np.ones(B)]*98
    beam=unit(xyz[None,:,:]-probes[:,None,:])
    # Frame-specific gain and speckle confidence.
    sigma=sd*rng.uniform(.75,1.26,(K,B,V))*(1+.38*np.abs(np.sin(q+theta[:,None])))
    motion=[]
    for _ in range(K):
        while True:
            c=rng.normal(size=modes.shape[-1])
            ids=rng.choice(focal.shape[2],ns,replace=False)
            coeff=rng.normal(size=(ns,2))
            coeff=unit(coeff)*rng.uniform(1.35,2.65,(ns,1))
            u=mean+modes@c+np.einsum('vcij,ij->vc',focal[:,:,ids],coeff)
            if valid(xyz,f,u).min()>.21:
                motion.append(u)
                break
    U=np.array(motion)
    # Sectors are independently tracked blocks of adjacent echo samples.
    block=(np.arange(V)//32)*4 + (np.arange(V)%16)//4
    block=np.array([np.roll(block.reshape(-1,16),b+index,axis=1).ravel() for b in range(B)])
    driftmap=drift*np.c_[np.ones(V),t-.5,.5*np.cos(q),.5*np.sin(q)]
    y=np.einsum('kvc,bvc->kbv',U,beam)+rng.normal(size=sigma.shape)*sigma
    y+=rng.normal(size=(K,B,4))@driftmap.T
    for k in range(K):
        for b in range(B):
            jumps=(rng.random(20)<burst)*rng.choice([-1,1],20)*rng.uniform(1.15,4.8,20)
            y[k,b]+=jumps[block[b]]
            mask=rng.random(V)<clutter
            y[k,b,mask]+=rng.normal(0,2.7,mask.sum())
            drop=(rng.random(20)<loss*.62)[block[b]] | (rng.random(V)<loss*.44)
            y[k,b,drop]=np.nan
    return dict(xyz=xyz,faces=f+1,H=H,meanU=mean,modes=modes,focal=focal,
                beam=beam,block=block+1,drift=driftmap,y=y,sigma=sigma),U
