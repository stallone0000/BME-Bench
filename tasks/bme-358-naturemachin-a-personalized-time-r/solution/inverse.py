

# Stack corresponding samples from both walls.
def rings(x):
    return x.reshape(T,2,N,3)[:,:,1:-1].reshape(T,2,R,A,3).transpose(0,2,1,3,4).copy()

# Eliminate translations in each local linear system.
def project(x,w):
    xy=x[...,:2,:]
    a=w[...,None,None]
    xy-=(xy*a).sum((2,3),keepdims=True)/a.sum((2,3),keepdims=True).clip(1e-6)
    z=x[...,2,:]
    b=w[...,None]
    z-=(z*b).sum((1,2,3),keepdims=True)/b.sum((1,2,3),keepdims=True).clip(1e-6)
    return x

def robust(r,valid,scale):
    w=valid
    for _ in range(3):
        e=project(r.copy()[...,None],w)[...,0]
        w=valid/(1+(e**2).sum(-1)/scale**2)**1.6
    return e,w

def atlas(net,c,z):
    codes=np.vstack([z,z+.003*np.eye(7)])
    X=net.generate_one(torch.tensor(codes,dtype=torch.float32),
                       torch.tensor(c,dtype=torch.float32).expand(8,-1))[0].numpy()
    x=rings(X[0]).astype(float)
    return x,[(rings(p).astype(float)-x)/.003 for p in X[1:]]

time,level,wall,sector=np.ogrid[:T,:R,:2,:A]
angle=sector*(2*np.pi/A)
cos,sin=np.cos(angle),np.sin(angle)

def locate(e,w):
    # Search across missing sectors as well as measured sectors. Use the
    # visible template energy to compare scores for different shadow sizes.
    f=1-.3*wall
    rad=e[...,0]*cos+e[...,1]*sin
    numerator=(w*f*rad).sum(2)
    density=(w*f*f).sum(2)
    score=[]
    for width in (1.2,1.85):
        kt=np.exp(-.5*((np.arange(6,16)[:,None]-time.ravel())/3.3)**2)
        ki=np.exp(-.5*((np.arange(1,7)[:,None]-level.ravel())/1.42)**2)
        da=(np.arange(16)[:,None]-sector.ravel()+8)%16-8
        kj=np.exp(-.5*(da/width)**2)
        def corr(x,k):
            a=((kt**k) @ x.reshape(T,-1)).reshape(-1,R,A)
            return (ki**k) @ a @ (kj**k).T
        score.append((corr(numerator,1)+5)/np.sqrt(1.5+corr(density,2)))
    idx,t,r,j=np.unravel_index(np.argmax(score),(2,10,6,16))
    return np.array([t+6,r+1,j,3.5,1.45,1.35+.5*idx,4.,.68,0.,0.,0.,0.,0.])

def deformation(p, jac=False):
    t,i,j,st,si,sj,amp,gain,tw,ax,shear,delay,tilt=p
    dr=level-i
    dj=(sector-j+8)%16-8+dr*shear
    dt=time-t-delay*dj-tilt*dr
    envelope=np.exp(-.5*((dr/si)**2+(dj/sj)**2+(dt/st)**2))
    rho=amp*envelope*(1+(gain-1)*wall)
    direction=np.stack(np.broadcast_arrays(
        cos-tw*sin, sin+tw*cos, ax+0*dr),axis=-1)

    field=rho[...,None]*direction
    if not jac:
        return field
    # Differentiate the packet in material coordinates away from the seam.
    dt0=dt/st**2
    dj0=dj/sj**2-delay*dt0
    di0=dr/si**2-tilt*dt0+shear*dj0
    factors=[dt0,di0,dj0,dt0*dt/st,dr**2/si**3,dj**2/sj**3,
             np.ones_like(dt)/amp,wall/gain]
    columns=[field*x[...,None] for x in factors]
    columns.extend([rho[...,None]*np.stack([-sin,cos,0*sin],-1),
                    rho[...,None]*np.array([0,0,1])])
    columns.extend(field*x[...,None] for x in (-dr*dj0,dj*dt0,dr*dt0))
    return field,columns

def information(columns,w):
    # Eliminate translation via a block Schur complement. Work on contiguous
    # arrays to avoid materializing a projected Jacobian at every iteration.
    m=len(columns)
    j=np.asarray(columns,dtype=np.float32).reshape(m,T,R,2*A,3)
    w=w.astype(np.float32).reshape(T,R,2*A)
    jw=j*w[None,...,None]
    h=jw.reshape(m,-1)@j.reshape(m,-1).T
    totals=jw.sum(3)
    mass=w.sum(2)
    xy=(totals[...,:2]/np.sqrt(mass.clip(1e-6))[None,...,None]).reshape(m,-1)
    axial=totals[...,2].sum(2)/np.sqrt(mass.sum(1).clip(1e-6))
    return h-xy@xy.T-axial@axial.T

prior=np.array([10,3.5,0,3.6,1.5,1.7,4.9,.7,0,0,0,0,0])
strength=np.array([1,1,0,5,15,15,2,55,8,15,16,12,12])
low=[4,.3,-100,2.1,.6,.8,1,.3,-.7,-.6,-.8,-.8,-.8]
high=[16,6.7,100,5.5,2.8,3,8,1.2,.7,.6,.8,.8,.8]

def fit(net,c,y):
    data=rings(y)
    valid=np.isfinite(data[...,0]).astype(float)
    data=np.nan_to_num(data)
    z=np.zeros(7)
    p=None
    for it in range(11):
        # Reuse the local tangent space for short steps. Refresh after
        # initial registration and again during the joint iterations.
        if it in (0,1,3,6,9):
            origin=z.copy()
            base,grad=atlas(net,c,z)
        b=base+sum(v*g for v,g in zip(z-origin,grad))
        J=grad.copy()
        r=data-b
        if it==4:
            e,_=robust(r,valid,3.)
            p=locate(e,valid/(1+(e**2).sum(-1)/25)**.8)
        reg=.8*np.ones(7)
        rhs=-reg*z
        if p is not None:
            patch,derivative=deformation(p,True)
            r-=patch
            J.extend(derivative)
            reg=np.r_[reg,strength]
            rhs=np.r_[rhs,strength*(prior-p)]
        e,w=robust(r,valid,5 if it in [0,4] else 2.65)
        H=information(J+[r],w)
        inc=np.linalg.solve(H[:-1,:-1]+np.diag(reg),H[:-1,-1]+rhs)
        z=np.clip(z+inc[:7],-1.9,1.9)
        if p is not None:
            p=np.clip(p+inc[7:],low,high)
    return z,p

def unpack(d):
    out=np.zeros((T,2,N,3))
    out[:,:,1:-1]=d.transpose(0,2,1,3,4).reshape(T,2,-1,3)
    return out.reshape(T,2*N,3)

def infer(net,c,y):
    if not np.isfinite(rings(y)).any():
        return np.zeros(7),np.zeros_like(y)
    z,p=fit(net,c,y)
    return z,unpack(deformation(p))
