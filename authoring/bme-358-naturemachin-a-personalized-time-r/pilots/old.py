from scipy.ndimage import gaussian_filter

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
    rad=e[...,0]*cos+e[...,1]*sin
    def smooth(x):
        return gaussian_filter(x.sum(2),(1.7,.8,1.),mode=('wrap','nearest','wrap'))
    a=smooth(w*rad)/smooth(w).clip(.35)
    t,r,j=np.unravel_index(a[6:15,1:-1].argmax(),a[6:15,1:-1].shape)
    return np.array([t+6,r+1,j,3.6,1.45,1.75,4.,.68,0.,0.,0.,0.,0.])

def deformation(p):
    t,i,j,st,si,sj,amp,gain,tw,ax,shear,delay,tilt=p
    dr=level-i
    dj=(sector-j+8)%16-8+dr*shear
    dt=time-t-delay*dj-tilt*dr
    envelope=np.exp(-.5*((dr/si)**2+(dj/sj)**2+(dt/st)**2))
    rho=amp*envelope*(1+(gain-1)*wall)
    return rho[...,None]*np.stack(np.broadcast_arrays(
        cos-tw*sin, sin+tw*cos, ax+0*dr),axis=-1)

prior=np.array([10,3.5,0,3.6,1.5,1.7,4.9,.7,0,0,0,0,0])
strength=np.array([1,1,0,5,15,15,2,55,8,15,16,12,12])
low=[4,.3,-100,2.1,.6,.8,1,.3,-.7,-.6,-.8,-.8,-.8]
high=[16,6.7,100,5.5,2.8,3,8,1.2,.7,.6,.8,.8,.8]

def fit(net,c,y,joint=True):
    data=rings(y)
    valid=np.isfinite(data[...,0]).astype(float)
    data=np.nan_to_num(data)
    z=np.zeros(7)
    p=None
    for it in range(12 if joint else 8):
        b,J=atlas(net,c,z)
        r=data-b
        if it==5 and joint:
            e,_=robust(r,valid,3.)
            p=locate(e,valid/(1+(e**2).sum(-1)/25)**.8)
        reg=.8*np.ones(7)
        rhs=-reg*z
        if p is not None:
            patch=deformation(p)
            r-=patch
            J.extend((deformation(p+.005*d)-patch)/.005 for d in np.eye(len(p)))
            reg=np.r_[reg,strength]
            rhs=np.r_[rhs,strength*(prior-p)]
        e,w=robust(r,valid,5 if it in [0,5] else 2.65)
        mat=project(np.stack(J+[r],axis=-1),w)
        mat*=np.sqrt(w)[...,None,None]
        M=mat.reshape(-1,len(J)+1)
        H=M.T@M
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
    z,p=fit(net,c,y)
    return z,unpack(deformation(p))
