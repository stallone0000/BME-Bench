import numpy as np
import scipy.sparse as sp
import clarabel
from functions.arm import frames, DT, RADII, BALL
from functions.collision_optimizer import BoundsCalculator

def dot(a,b):
    return (a*b).sum(-1)

def nearest(p,u,q,v):
    w=p-q
    a,b,c,d,e=dot(u,u),dot(u,v),dot(v,v),dot(u,w),dot(v,w)
    h=a*c-b*b
    x=(b*e-c*d)/np.maximum(h,1e-24)
    y=(b*x+e)/c
    valid=(h>1e-20)&(x>=0)&(y>=0)&(x<=1)&(y<=1)
    xs=np.stack((x,np.zeros_like(x),np.ones_like(x),-d/a,(b-d)/a)).clip(0,1)
    ys=np.stack((y,e/c,(b+e)/c,np.zeros_like(y),np.ones_like(y))).clip(0,1)
    diff=w+xs[...,None]*u-ys[...,None]*v
    err=dot(diff,diff)
    err[0,~valid]=np.inf
    idx=np.argmin(err,axis=0)[None,...]
    return [np.take_along_axis(z,idx,axis=0)[0] for z in (xs,ys)]

def collision(p,axes,org,c):
    n=len(c)
    a=p[:,:,:-1]
    v=np.diff(p,axis=2)
    def grad(t,arm,link,z,normal):
        axis=axes[t,arm]
        r=z[:,None]-org[t,arm]
        g=dot(axis,np.cross(r,normal[:,None]))
        return g*(np.arange(7)<np.array([1,3,4,5,7,7,7])[link,None])
    i,j=np.indices((7,7)).reshape(2,-1)
    # Conservative bounding-box broad phase for cross-arm contact.
    low,hi=np.minimum(a,a+v),np.maximum(a,a+v)
    bound=np.maximum(low[:,0,i]-hi[:,1,j],low[:,1,j]-hi[:,0,i])
    t,l=np.where(bound.max(-1)<.29)
    i,j=i[l],j[l]
    b,u=a[t,0,i],v[t,0,i]
    e,w=a[t,1,j],v[t,1,j]
    x,y=nearest(b,u,e,w)
    z1,z2=b+x[:,None]*u,e+y[:,None]*w
    d=np.linalg.norm(z1-z2,axis=1)
    norm=(z1-z2)/np.maximum(1e-10,d[:,None])
    g=np.column_stack([grad(t,0,i,z1,norm),grad(t,1,j,z2,-norm)])
    gap=d-RADII[i]-RADII[j]
    r=c[:,None,None]-a[:,:,:,None]
    k=(dot(r,v[:,:,:,None])/dot(v,v)[...,None]).clip(0,1)
    diff=v[:,:,:,None]*k[...,None]-r
    d=np.linalg.norm(diff,axis=-1)
    other=d-RADII[:,None]-BALL
    idx=np.where(other<.15)
    s,arm,link,ball=idx
    ge=np.zeros((len(s),14))
    ge[np.arange(len(s))[:,None],arm[:,None]*7+np.arange(7)]=grad(
        s,arm,link,c[s,ball]+diff[idx],diff[idx]/np.maximum(1e-10,d[idx][:,None]))
    take=gap<.15
    group=np.r_[3*t[take],3*s+arm+1]
    g=np.vstack([g[take],ge])
    M=sp.csr_matrix((g.ravel(),((group//3)[:,None]*14+np.arange(14)).ravel(),14*np.arange(len(g)+1)),shape=(len(g),14*n))
    M.eliminate_zeros()
    return M,group,np.r_[gap[take],other[idx]]

def diff(n,k,d):
    return sp.kron(sp.diags(([-1,1] if k==1 else [1,-2,1]),range(k+1),shape=(n-k,n),dtype=float),sp.eye(d),format='csr')

def optimize(ref,centres,steps=8):
    n=len(ref)
    target=frames(ref)[0][:,:,-1]
    bounds=BoundsCalculator(DT*1000)
    I=sp.eye(n*14,format='csr')
    D=diff(n,1,14)
    L=diff(n,2,14)
    A=diff(n,2,6)
    velocity_gram=D.T@D
    q=ref.copy()
    q[:,[0,7]]+=np.sin(np.linspace(0,np.pi,n))[:,None]**6*np.array([.103,-.113])
    opts=clarabel.DefaultSettings()
    opts.verbose=False
    opts.max_threads=1
    opts.tol_gap_abs=opts.tol_gap_rel=opts.tol_feas=1e-7
    for it in range(steps):
        p,ax,org=frames(q)
        tcp=p[:,:,-1]
        jac=np.cross(ax,tcp[:,:,None]-org).swapaxes(2,3).reshape(-1,3,7)
        J=sp.bsr_matrix((jac,np.arange(2*n),np.arange(2*n+1)),shape=(6*n,14*n)).tocsr()
        AJ=A@J
        M,group,gap=collision(p,ax,org,centres)
        # Local metric model in joint and tool coordinates.
        smooth=3000.
        weight=.033
        buffer=3.0
        H=J.T@J+smooth*(AJ.T@AJ)+weight*(5*I+2*velocity_gram)+.025*I
        f=J.T@(tcp-target).ravel()+smooth*AJ.T@(A@tcp.ravel())+weight*(5*(q-ref).ravel()+2*(velocity_gram@q.ravel())-velocity_gram@ref.ravel())
        S=sp.csr_matrix((np.ones(len(group)),(np.arange(len(group)),group)),shape=(len(group),3*n))
        trust=.105
        lo=np.maximum(np.tile(bounds.joint_min_position,2*n)-q.ravel(),-trust)
        hi=np.minimum(np.tile(bounds.joint_max_position,2*n)-q.ravel(),trust)
        lo[:14]=lo[-14:]=hi[:14]=hi[-14:]=0
        K=sp.vstack([I,D,L])
        cap=np.r_[np.tile(bounds.vel_limit,2*n-2),np.tile(bounds.acc_limit,2*n-4)]
        state=np.r_[D@q.ravel(),L@q.ravel()]
        # Share one deficit across contacts with the same physical minimum.
        floor=.042
        C=sp.bmat([[K,None,None],[-K,None,None],[-M,-S,None], [None,sp.eye(3*n),-sp.eye(3*n)]],format='csc')
        b=np.r_[hi,cap-state,-lo,cap+state,gap-.100,np.full(3*n,.1-floor)]
        P=sp.triu(sp.block_diag([H,buffer*sp.eye(3*n), (40 if it==0 else 200)*sp.eye(3*n)]),format='csc')
        result=clarabel.DefaultSolver(P,np.r_[f,np.zeros(n*6)],C,b,[clarabel.NonnegativeConeT(len(b))],opts).solve()
        if 'Solved' not in str(result.status):
            raise ArithmeticError(str(result.status))
        dq=np.asarray(result.x[:14*n]).reshape(n,14)
        q+=dq*(1 if it<2 else .77)
        if abs(dq).max()<.00015:
            break
    return q
