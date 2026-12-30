from geometry import *
from scipy.spatial import ConvexHull
from itertools import product

names=['range','slew','decoys','dropout','bias','roll','retention','reversal','clipping','combined']
grid=np.array(list(product(range(-1,2),repeat=3)))
grid=grid[(grid!=0).any(1)]
def unit(x):
    return x/norm(x,axis=-1,keepdims=True)

def reference(raw,faces,w,U,R,b,B,harm):
    m=len(U)
    columns=[interp(B if raw['epoch']<3 else B[:,:,:16],faces,w),
             np.tile(np.eye(3),(m,1,1)),((U/U[:,2:])@R)[:,:,None]*b[:,None,:]]
    if raw['epoch']<3:
        columns.append(interp(harm,faces,w))
    D=np.concatenate(columns,2).reshape(3*m,-1)
    V=interp(raw['V'],faces,w).ravel()
    require(norm(V-D@np.linalg.lstsq(D,V,rcond=None)[0])/np.sqrt(m)>=1.5,'dilation')
    affine=(np.eye(3)[None,:,:,None]*center(U)[:,None,None,:]/50).reshape(3*m,9)
    sv=np.linalg.svd(np.c_[D,affine],compute_uv=False)[-1]/np.sqrt(m)
    require(sv>=.0005,'rank '+str(sv))

def sequence(patient,attempt):
    family=patient//2
    g=np.random.default_rng([739018,patient,attempt])
    rand=g.uniform
    n=int(g.integers(1100,1500))
    j=np.arange(n)
    z=(2*j+1)/n-1
    angle=j*np.pi*(3-np.sqrt(5))
    m=np.c_[np.sqrt(1-z*z)*np.cos(angle),np.sqrt(1-z*z)*np.sin(angle),z]@Rotation.random(random_state=g).as_matrix()
    F=ConvexHull(m).simplices.astype(np.int64)
    g.shuffle(F)
    xx,yy,zz=m.T
    V=center(m*rand([92,78,66],[101,86,72])*(1+.065*xx*yy-.06*zz*xx+.036*np.sin(4*yy+xx))[:,None])
    gate=.78+.21*np.cos(3*yy)
    def fields(k,freq):
        return np.sin((m@unit(g.normal(size=(3*k,3))).T)*freq+rand(-3,3,3*k)).reshape(n,3,k)
    bed=np.clip((-xx-.42)*3,0,1)[:,None,None]
    harm=np.concatenate([q[:,:,None]*np.eye(3) for q in (np.sin(6*m),np.cos(6*m))],2)
    B=np.concatenate([.145*fields(6,4),.13*fields(4,7),.05*harm+.14*fields(6,8)*bed,
                      .19*bed*fields(6,6)],2)
    K=np.array([[rand(207,225),0,rand(85,95)],[0,rand(202,222),rand(63,69)],[0.,0.,1.]])
    retain=rand(.7 if family==6 else .35,.76,22)
    src=unit(g.normal(size=(n,32)))
    fixed=dict(V=V,F=F,material=m,gate=gate,bulk=B[:,:,:6].copy(),local=B[:,:,6:]/gate[:,None,None],
               K=K,retention=retain,src=src)
    loads=unit(g.normal(size=(6,2)))
    loads[1]=loads[0]@np.array([[0,1],[-1,0]])
    loads[2:]*=rand(.65,1.25,(4,1))
    if family in [7,9]:
        loads[3:]=np.array([-1,1,-1])[:,None]*loads[2]
    pressures=rand(-1,1,6)
    pressures[:3]=[.15,-.12,.98]
    while True:
        Q=Rotation.random(random_state=g).as_matrix()[:,:2]
        if all(abs(norm(4.25*Q@l+2*np.pi*grid,axis=1)-4.25).min()>=.6 for l in loads[:2]):
            break
    G=rand(-.62,.62,(6,3))
    phi=rand(-np.pi,np.pi,3)
    h=np.zeros(22)
    relax=0
    prev=V
    A=0
    frames=[]
    us=[]
    Y,X=np.indices((H,W)).reshape(2,-1)
    u,v=(X-K[0,2])/90,(Y-K[1,2])/66
    sensor=np.c_[u+.18*np.sin(12*u),v+.18*np.sin(11*v),u*v+.12*np.cos(9*(u-v)),u*u+v*v+.16*np.sin(10*(u+v))]
    for epoch,L in enumerate(loads):
        lp=np.r_[L,pressures[epoch]]
        rate=rand(-.49,.49,3)
        f=rand(-.93,.93,16)
        drive=lp+.56*rate+.92*relax+.24*np.tanh(f[:3])
        us.append(drive)
        if epoch==2:
            require(np.linalg.svd(us,compute_uv=False)[-1]>=.58,'drive')
        rhs=G@drive+.42*np.tanh(f[3:9]-h[16:])
        y=rhs.copy()
        for _ in range(9):
            y-=(y+.24*y**3-rhs)/(1+.72*y*y)
        coeff=np.r_[f,y]
        base=V+B@(coeff+.65*h)
        obj=base+.055*np.sin(6*m+phi)
        h=retain*h+(1-retain)*coeff
        relax=.74*relax+.26*rate
        phi+=4.25*Q@(L-(loads[epoch-1] if epoch else 0))+2.1+.55*lp+.6*rate+.35*np.tanh(y[:3])
        roll=epoch*2.48 if family==5 else rand(-np.pi,np.pi)
        R=Rotation.from_euler('ZYX',[roll,rand(-.84,-.59) if epoch<3 else rand(.28,.53),rand(-.21,.21)]).as_matrix()
        t=np.r_[rand(-14,14),rand(-13,13) if family!=8 else 26,rand(263,288)]
        scale=([.7,1.4][epoch%2] if family==0 else rand(.71,1.39))
        motion=1 if family in [1,9] else rand(.42,.98)
        omega=.0219*motion*unit(g.normal(size=3))
        shift=1.74*motion*unit(g.normal(size=3))
        gamma=g.choice([-1,1])*.0199*motion
        line=(2*(np.arange(H)%2)-1)*g.choice([-1,1])
        raw=dict(fixed,epoch=np.array(epoch),load=L,pressure=np.array(lp[2]),line=line)
        star=obj@R.T+t
        tri,weights=barriers(raw,star,R,obj,prev)
        prev=obj
        truth=star,obj,scale,tri,weights
        best=Rotation.align_vectors(center(star),center(V))[0].as_matrix()
        floor,A=errors(raw,truth,center(V)@best.T+star.mean(0),base@R.T+t,base,scale,A)
        depth=np.zeros(H*W)
        mask=np.zeros(H*W,bool)
        samples=[]
        desc=[]
        for tau in [-1,1]:
            rot=Rotation.from_rotvec(tau*omega).as_matrix()@R
            surf=obj+tau*(B[:,:,:3]@rate)
            p=surf@rot.T+t+tau*shift
            barriers(raw,p,rot,surf,None)
            Z,face,w=render(p,F,K)
            visible=(face>=0)&(line[Y]==tau)&(abs(X+.21*Y-rand(54,142))>rand(2,6))
            minimum=xx[F[face]].min(1)
            if epoch>=3:
                visible &= minimum>=-.42
            else:
                require(np.any(visible&(minimum<-.6)),'bed')
            mask|=visible
            pix=np.flatnonzero(visible&(g.random(H*W)>(.38 if family in [3,9] else .17)))
            count=len(pix)
            require(count>=1600,'coverage')
            spikes=int((.198 if family in [0,9] else .13)*count)
            g.shuffle(pix)
            eps=g.normal(0,.008 if family in [0,9] else .005,count)
            require(abs(eps[spikes:].mean())<=.002 and abs(eps).max()<=.15,'noise')
            beta=rand(-.85,.85,4) if family!=4 else g.choice([-1,1],4)*.85
            noise=eps.copy()
            noise[:spikes]+=rand(-18,18,spikes)
            depth[pix]=(Z[pix]+sensor[pix]@beta+noise)/(scale*np.exp(tau*gamma))
            ids=g.choice(pix,400,replace=False)
            reliable=230 if family in [2,9] else 310
            clean=~np.isin(ids[:reliable],pix[:spikes])
            require(clean.sum()>=150,'reliable')
            sel=ids[:reliable][clean]
            hits=F[face[sel]]
            reference(raw,hits,w[sel],interp(p,hits,w[sel]),rot,sensor[sel],B,harm)
            d=unit(interp(src,F[face[ids]],w[ids]))
            d[reliable:]=src[g.integers(n,size=400-reliable)]
            samples.extend(ids)
            desc.extend(unit(d+g.normal(0,.024 if family in [2,9] else .017,d.shape)))
        order=g.permutation(800)
        raw.update(depth=depth.reshape(H,W),mask=mask.reshape(H,W),
                   sample=np.searchsorted(np.flatnonzero(depth),samples)[order],dst=np.array(desc)[order])
        frames.append((raw,truth,floor))
    return frames

def generate(patient):
    seed=[0,6,1,0,0,0,1,0,1,5,1,2,2,2,0,0,3,0,1,1][patient]
    batch=sequence(patient,seed)
    means=np.mean([q[2] for q in batch],0)[[0,4,5]]
    require(np.all(means<=[.52,.265,.095]),'floor '+str(means))
    return batch
