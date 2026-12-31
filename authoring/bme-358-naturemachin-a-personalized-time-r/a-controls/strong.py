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

def unpack(d):
    out=np.zeros((T,2,N,3))
    out[:,:,1:-1]=d.transpose(0,2,1,3,4).reshape(T,2,-1,3)
    return out.reshape(T,2*N,3)

def infer(net,c,y):
    # Simultaneous atlas registration, stack drift and smooth local deformations.
    data=rings(y)
    valid=np.isfinite(data[...,0]).astype(float)
    data=np.nan_to_num(data)
    z=np.zeros(7)
    d=np.zeros_like(data)
    for it in range(16):
        b,J=atlas(net,c,z)
        r=data-b-d
        e,w=robust(r,valid,4. if it<3 else 2.7)
        mat=project(np.stack(J+[r],axis=-1),w)
        M=(mat*np.sqrt(w[...,None,None])).reshape(-1,8)
        H=M.T@M
        inc=np.linalg.solve(H[:-1,:-1]+np.eye(7),H[:-1,-1]-z)
        z=np.clip(z+inc,-1.9,1.9)
        if it<4:
            continue
        # Update the displacement field in the material polar frame.
        r=data-b-sum(a*j for a,j in zip(inc,J))
        e,_=robust(r-d,valid,3.)
        w=valid/(1+(e**2).sum(-1)/12)**1.1
        u=e+d
        x,y,h=np.moveaxis(u,-1,0)
        local=np.stack([x*cos+y*sin,y*cos-x*sin,h],-1)
        def smooth(a):
            return gaussian_filter(a,(1.45,.82,.68,.98,0),mode=('wrap','reflect','reflect','wrap','nearest'))
        density=smooth(w[...,None])
        avg=smooth(w[...,None]*local)/(density+.026)
        # Adaptive shrinkage and partial correction of convolution bias.
        scale=np.linalg.norm(avg,axis=-1,keepdims=True)
        avg*=scale**2/(scale**2+.21**2)
        avg+=.48*(avg-smooth(avg))
        dr,ds,dh=np.moveaxis(avg,-1,0)
        d=np.stack([dr*cos-ds*sin,ds*cos+dr*sin,dh],-1)
    # Backtrack toward the fitted reference until each triangle and wall
    # segment is consistent, including at the two closed poles.
    b=net.generate_one(torch.tensor(z[None]).float(),torch.tensor(c[None]).float())[0][0].numpy().astype(float)
    dev=unpack(d).clip(-15,15)
    f=surface()[-1]
    def normal_volume(u):
        a,p,q=u[:,f].transpose(3,0,1,2,4)
        return np.cross(p-a,q-a),(np.cross(p,q)*a).sum((2,3))
    ref,_=normal_volume(b)
    for _ in range(15):
        x=b+dev
        faces,v=normal_volume(x)
        if ((faces*ref).sum(-1)>0).all() and (v[:,1]>v[:,0]).all() and (v>0).all():
            if (((x[:,N:]-x[:,:N])*(b[:,N:]-b[:,:N])).sum(-1)>0).all():
                return z,dev
        dev*=.9
    return z,np.zeros_like(dev)
