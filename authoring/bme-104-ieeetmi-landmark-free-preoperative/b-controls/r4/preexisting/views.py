import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from numba import njit

families = ['oblique','scale','dropout','spikes','tool','slew','drift','decoys','reversal','combined']
norm = np.linalg.norm
def unit(x):
    return x/norm(x,axis=-1,keepdims=True)

@njit
def render(p,F,K):
    uv=p[:,:2]/p[:,2:] * np.array([K[0,0],K[1,1]]) + K[:2,2]
    ids=np.full((132,180),-1)
    z=np.full((132,180),np.inf)
    wt=np.zeros((132,180,3))
    for i in range(len(F)):
        a,b,c=F[i]
        x,y=uv[a]
        u,v=uv[b]
        r,s=uv[c]
        det=(v-s)*(x-r)+(r-u)*(y-s)
        if det==0: continue
        for j in range(max(0,int(np.ceil(min(y,v,s)-1e-7))),min(132,int(np.floor(max(y,v,s)+1e-7))+1)):
            for k in range(max(0,int(np.ceil(min(x,u,r)-1e-7))),min(180,int(np.floor(max(x,u,r)+1e-7))+1)):
                l=((v-s)*(k-r)+(r-u)*(j-s))/det
                m=((s-y)*(k-r)+(x-r)*(j-s))/det
                n=1-l-m
                if min(l,m,n)<-1e-10: continue
                l/=p[a,2]
                m/=p[b,2]
                n/=p[c,2]
                d=1/(l+m+n)
                if 0<d<z[j,k]:
                    ids[j,k]=i
                    z[j,k]=d
                    wt[j,k,0]=l*d
                    wt[j,k,1]=m*d
                    wt[j,k,2]=n*d
    return ids,z,wt

def basis(f):
    return np.concatenate((f['bulk'],f['local']*f['gate'][:,None,None]),2)

def wave(q):
    return np.eye(3)[None,:,:,None]*np.stack([np.sin(6*q),np.cos(6*q)],2)[:, :,None,:]

def observable(f,R,U,tri,W,b,e):
    m=len(U)
    def interp(A):
        return np.einsum('ij,ij...->i...',W,A[tri])
    parts=[interp(basis(f))[:,:,:22 if e<3 else 16],np.broadcast_to(np.eye(3),(m,3,3)),
           (U/U[:,2:]@R)[:,:,None]*b[:,None,:]]
    if e<3: parts.append(interp(wave(f['material']).reshape(-1,3,6)))
    D=np.concatenate(parts,2).reshape(3*m,-1)
    V=interp(f['V']).ravel()
    dist=norm(V-D@np.linalg.lstsq(D,V,rcond=None)[0])/np.sqrt(m)
    A=(np.eye(3)[None,:,:,None]*(U-U.mean(0))[:,None,None,:]/50).reshape(3*m,9)
    sv=np.linalg.svd(np.c_[D,A],compute_uv=False)[-1]/np.sqrt(m)
    assert dist>=1.5 and sv>=.0005,(dist,sv)

SEED = 718419

def susceptibility(i, loads):
    # Resolve the two loading directions even under phase wrapping.
    from itertools import product
    shifts = 2*np.pi*np.array([k for k in product((-1,0,1), repeat=3) if any(k)])
    rng = np.random.default_rng([SEED,i,41])
    while True:
        Q = Rotation.random(random_state=rng).as_matrix()[:,:2]
        response = 4.25*loads[:2]@Q.T
        alternatives = response[:,None,:]+shifts
        if np.min(abs(norm(alternatives,axis=2)-4.25)) >= .60:
            return Q

def sequence(i):
    g=np.random.default_rng(SEED+103*i)
    r=i//2
    rand=g.uniform
    N=1000+round(600*((i*7)%20)/19)
    z=1-2*(np.arange(N)+.5)/N
    a=np.arange(N)*2.399963229728653
    q=np.column_stack([np.sqrt(1-z*z)*np.cos(a),np.sqrt(1-z*z)*np.sin(a),z])@Rotation.from_rotvec(rand(-2,2,3)).as_matrix()
    F=ConvexHull(q).simplices.astype(np.int64)
    g.shuffle(F)
    x,y,z=q.T
    V=q*rand([52,39,32],[57,44,36])*(1+.065*np.sin(4*x+2*y)*np.cos(3*z)+.045*np.sin(5*y-2*z))[:,None]
    V-=V.mean(0)
    V*=1.6
    # Smooth spatial responses with independent directions and radial components.
    H=np.sin(q@(unit(g.normal(size=(22,3))).T*rand(7,12,22))+rand(-3,3,22))
    H+=.7*np.cos(q@(unit(g.normal(size=(22,3))).T*rand(7,11,22)))
    B=H[:,None,:]*(.74*q[:,:,None]+.55*unit(g.normal(size=(22,3))).T)
    bed=np.clip((-x-.42)/.27,0,1)[:,None,None]
    B[:,:,:10]*=.27
    B[:,:,10:]*=.38*bed
    B[:,:,10:16]+=.05*wave(q).reshape(N,3,6)[:,:,[0,2,4,1,3,5]]
    gate=.75+.25*np.cos(2*y)
    K=np.array([[rand(333,359),0,rand(86,94)],[0,rand(333,359),rand(63,69)],[0,0,1.]])
    src=unit(g.normal(size=(N,32)))
    retention=rand(.35,.76,22)
    fixed=dict(V=V,F=F,material=q,bulk=B[:,:,:6],local=B[:,:,6:]/gate[:,None,None],gate=gate,K=K,src=src,retention=retention)
    B=basis(fixed)
    G=rand(-.67,.67,(6,3))
    phi=rand(-np.pi,np.pi,3)
    h=np.zeros(22)
    relax=np.zeros(3)
    while True:
        angle=rand(-3,3)
        loads=unit(g.normal(size=(6,2)))*rand(.65,1.24,(6,1))
        loads[:2]=[[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]]
        if r==8: loads[3:]=np.array([1,-1,1])[:,None]*loads[0]*1.24
        lp=np.c_[loads,rand(-1,1,6)]
        lp[2,2]=.99
        rates=rand(-.50,.50,(6,3))
        coeff=rand(-1,1,(6,16))
        us=[]
        zz=np.zeros(3)
        for l,w,f in zip(lp,rates,coeff):
            us.append(l+.56*w+.92*zz+.24*np.tanh(f[:3]))
            zz=.74*zz+.26*w
        if np.linalg.svd(us[:3],compute_uv=False)[-1]>.60: break
    Q=susceptibility(i,loads)
    rows,cols=np.indices((132,180))
    u=(cols-K[0,2])/90
    v=(rows-K[1,2])/66
    sensor=np.stack([u+.18*np.sin(12*u),v+.18*np.sin(11*v),u*v+.12*np.cos(9*(u-v)),u*u+v*v+.16*np.sin(10*(u+v))],2)
    preload=np.zeros(2)
    for e,(l,w,f,drive) in enumerate(zip(lp,rates,coeff,us)):
        rhs=G@drive+.42*np.tanh(f[3:9]-h[16:])
        yy=rhs.copy()
        for _ in range(10): yy-=(yy+.24*yy**3-rhs)/(1+.72*yy**2)
        c=np.r_[f,yy]
        X=V+B@(c+.65*h)+.055*np.sin(6*q+phi)
        h=retention*h+(1-retention)*c
        phi+=4.25*Q@(l[:2]-preload)+2.1+.55*l+.60*w+.35*np.tanh(yy[:3])
        preload=l[:2]
        R=Rotation.from_euler('ZYX',[rand(-3.14,3.14),(-1 if e<3 else 1)*rand(.69,1.15 if r==0 else .97),rand(-.36,.36)]).as_matrix()
        t=1.6*rand([-12,-9,220],[12,9,238])
        P=X@R.T+t
        scale=[.7,1.4][e%2] if r in (1,9) else rand(.7,1.4)
        omega=unit(g.normal(size=3))*(.022 if r in (5,9) else rand(.008,.021))
        vel=unit(g.normal(size=3))*(1.75 if r in (5,9) else rand(.6,1.74))
        gamma=(-1)**e*(.02 if r in (6,9) else rand(.006,.019))
        line=(2*(np.arange(132)%2)-1)*g.choice([-1,1])
        mask=np.zeros(rows.shape,bool)
        depth=np.zeros(rows.shape)
        pixels=[]; desc=[]; exposures=[]
        for tau in (-1,1):
            Rt=Rotation.from_rotvec(tau*omega).as_matrix()@R
            Pt=(X+tau*B[:,:,:3]@w)@Rt.T+t+tau*vel
            exposures.append((Pt,Rt))
            ids,Z,W=render(Pt,F,K)
            visible=(line[:,None]==tau)&(ids>=0)
            if e>=3: visible&=(x[F].min(1)>=-.42)[ids]
            visible&=abs(cols+.31*rows-110-e*3)>(11 if r in (4,9) else 4)
            mask|=visible
            pix=np.flatnonzero(visible)
            g.shuffle(pix)
            n=max(1600,int(len(pix)*(.53 if r in (2,9) else .84)))
            assert len(pix)>=n,(i,e,len(pix))
            pix=pix[:n]
            j,k=np.unravel_index(pix,rows.shape)
            ns=int(n*(.20 if r in (3,9) else .12))
            noise=g.normal(0,.0185 if r in (3,9) else .012,n)
            assert abs(noise[ns:].mean())<=.002 and abs(noise).max()<.15
            noise[:ns]+=rand(-18,18,ns)
            beta=rand(-.85,.85,4)
            if r in (6,9): beta=.85*np.sign(beta)
            depth[j,k]=(Z[j,k]+sensor[j,k]@beta+noise)/(scale*np.exp(tau*gamma))
            m=150 if r in (7,9) else 218
            select=g.choice(np.arange(ns,n),m,replace=False)
            other=g.choice(np.setdiff1d(np.arange(n),select),400-m,replace=False)
            pixels.extend(pix[np.r_[select,other]])
            j,k=j[select],k[select]
            tri=F[ids[j,k]]
            weights=W[j,k]
            U=np.einsum('ij,ijk->ik',weights,Pt[tri])
            observable(fixed,Rt,U,tri,weights,sensor[j,k],e)
            clean=unit(np.einsum('ij,ijk->ik',weights,src[tri]))
            desc.extend(np.vstack((clean,src[g.integers(N,size=400-m)])))
        order=g.permutation(800)
        sample=np.searchsorted(np.flatnonzero(depth),np.array(pixels)[order])
        dst=unit(np.array(desc)[order]+g.normal(0,.025 if r in (7,9) else .018,(800,32)))
        yield dict(fixed,epoch=np.array(e),pressure=np.array(l[2]),load=l[:2],sample=sample,dst=dst,line=line,depth=depth,mask=mask), (X,P,scale,R,exposures)
