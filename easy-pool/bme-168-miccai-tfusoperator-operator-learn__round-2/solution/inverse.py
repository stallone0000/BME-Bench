from functools import lru_cache
import numpy as np

def fit_band(M,y,noise):
    # Balance weak columns and cap spectral influence of saturated peaks.
    rms=np.sqrt(np.sum(abs(M)**2,axis=0))
    A=M/rms
    yy=y.clip(0,1.8*np.median(y))
    cov=A.conj().T@((yy**2)[:,None]*A)
    init=np.linalg.eigh(cov)[1][:,-1]
    rng=np.random.default_rng(981)
    best=np.inf
    for trial in range(8):
        x=init if trial==0 else np.exp(2j*np.pi*rng.random(16))/4
        x=x*np.linalg.norm(yy)/np.linalg.norm(A@x)
        for t in range(36):
            p=A@x
            z=abs(p).clip(1e-10)
            e=z-y
            J=A*(p.conj()/z)[:,None]
            D=np.c_[J.real,-J.imag]
            scale=max(2.6*noise,1.9*np.median(abs(e)))
            w=1/(1+(e/scale)**2)
            G=D.T*w
            step=np.linalg.solve(G@D+.005*np.eye(32),G@e)
            x=x-(step[:16]+1j*step[16:])
            if np.linalg.norm(step)<1e-6: break
        score=np.median(abs(abs(A@x)-y))/noise
        if score<best:
            best=score
            out=x/rms
        if best<1.05: break
    return out

def unwrap(x,f):
    # Pick the wrap on every baseline separately. Take consensus over
    # reference channels so a faint reference cannot move the whole array.
    angle=np.angle(x[:,:,None]*x[:,None,:].conj())/(2*np.pi)
    seeds=(angle[0,:,:,None]+np.arange(-2,3))/f[0]
    y=angle[:,:,:,None]
    F=f[:,None,None,None]
    u=y+np.rint(F*seeds-y)
    t=(F*u).sum(0)/(f@f)
    err=((F*t-u)**2).sum(0)
    err[abs(t)>7.1]=np.inf
    d=np.take_along_axis(t,err.argmin(-1)[...,None],axis=-1)[...,0]
    d=np.median(d-d.mean(axis=0),axis=1)
    a=.4*(f@np.log(abs(x).clip(.1)))/(f@f)
    return np.r_[a.clip(-.7,.5),d-d.mean()]

def projection_bank():
    j=np.arange(7)
    X=np.stack([np.ones(7),j-3],1)
    out=[]
    for h in j:
        sub=np.eye(7)[(j-h)%7>=2]
        Z=sub@X
        out.append(sub.T@(np.eye(5)-Z@np.linalg.pinv(Z))@sub)
    return np.stack(out)

R=projection_bank()
shifts=(np.arange(7)[:,None]+np.arange(7))%7

def forward(A,x,f):
    z=A*np.exp(f*(x[:16]/.4+2j*np.pi*x[16:]))
    h=z.sum(-1)
    y=abs(h).clip(1e-12)
    g=z*(h.conj()/y)[...,None]
    return y,np.concatenate([g.real*2.5,g.imag*(-2*np.pi)],axis=-1)*f

def pilot_step(c,P,x,f):
    y,J=forward(P,x,f)
    e=(y-c['coarse'])/c['ps'][:,None]
    D=(J/c['ps'][:,None,None]).reshape(-1,32)
    e=e.ravel()
    G=D.T/(1+(e/2.7)**2)
    return G@D,G@e

def bursts(c,B,x,f,it):
    y,J=forward(B,x,f[:,None])
    b=y.reshape(-1,7)
    e=b[:,shifts]-c['fine'].reshape(-1,1,7)
    score=np.sum((e.reshape(-1,7)@R.reshape(-1,7).T).reshape(len(b),7,7,7)**2,axis=-1)
    idx=score.reshape(len(b),-1).argmin(-1)
    i=np.arange(len(b))
    shift=idx//7
    r=R[idx%7]
    res=(r@e[i,shift,:,None])[...,0]
    D=r@J.reshape(-1,7,32)[i[:,None],shifts[shift]]
    sigma=np.repeat(c['fs'],len(b)//3)
    chi=np.sum(res**2,1)/sigma**2
    weight=np.minimum(1.,max(15,90*.35**it)/chi)/sigma**2
    D=D.reshape(-1,32)
    G=D.T*np.repeat(weight,7)
    return G@D,G@res.ravel()

def recover(c,K):
    i=np.arange(3)[:,None]
    P=K[i,c['pv']]*c['pilot']
    B=K[i,c['bv']][:,:,None,:]*c['burst']
    f=c['hz']*1e-6
    x=unwrap(np.stack([fit_band(*row) for row in zip(P,c['coarse'],c['ps'])]),f)
    for it in range(-5,14):
        G,b=pilot_step(c,P,x,f[:,None,None])
        if it>=0:
            H,g=bursts(c,B,x,f[:,None,None],it)
            G+=H
            b+=g
        delta=np.linalg.solve(G+np.eye(32),b)
        x-=delta
        x[16:]-=x[16:].mean()
        if it>=4 and np.max(abs(delta))<2e-7: break
    return x[16:],x[:16].clip(-.8,.55)




@lru_cache(None)
def layouts(n,lag):
    j=np.arange(n)
    # Residual maker for the clock ramp and its rank-two deletion update.
    design=np.stack((np.ones(n),j),axis=1)
    P=np.eye(n)-design@np.linalg.pinv(design)
    pair=np.stack((j,(j+1)%n),axis=1)
    U=P[pair]
    V=np.linalg.inv(U@U.transpose(0,2,1))
    masks=P-U.transpose(0,2,1)@V@U
    W=np.linalg.cholesky(V)
    coeff=np.zeros((n,2,n))
    coeff[j,:,j]=W[:,0,:]
    coeff[j,:,(j+1)%n]=W[:,1,:]
    filt=(1-lag)*np.tril(lag**np.maximum(0,j[:,None]-j))
    return P,coeff.reshape(2*n,n).T,masks,(j[:,None]+j)%n,filt


def register(y,trace,layout):
    P,W,masks,idx,_=layout
    n=len(P)
    err=(y[:,:,idx]-trace[:,None,:])@P
    # For each slip, jointly profile the adjacent pair and unknown electronics.
    correction=(err@W).reshape(*err.shape[:-1],n,2)
    reduction=correction[...,0]**2+correction[...,1]**2
    cost=(err**2).sum(-1)-reduction.max(-1)
    slip=cost.argmin(-1)
    x,b=np.indices(slip.shape)
    bad=reduction[x,b,slip].argmax(-1)
    return cost[x,b,slip],idx[slip],masks[bad]


def thermal_step(case, temp, K, d, a):
    # Deposit the just-committed field. Use a simultaneous update on each face.
    amp = np.exp(case['hz'][:,None] * 1e-6 * (2j*np.pi*d + 2.5*a))
    p = np.abs((case['drive']*amp[:,None]) @ K.transpose(0,2,1))
    source = (case['dwell'].ravel() @ (p*p).reshape(-1,1728)).reshape(temp.shape)
    C = case['capacity']
    temp = temp + case['absorption'] * source / C
    for _ in range(3):
        delta = np.zeros_like(temp)
        for axis,weight in enumerate(case['conductance']):
            flow = np.diff(temp,axis=axis)*np.moveaxis(np.moveaxis(weight,axis,0)[:-1],0,axis)
            face = np.moveaxis(delta,axis,0)
            flux = np.moveaxis(flow,axis,0)
            face[:-1] += flux
            face[1:] -= flux
        temp += delta/C
    return temp * case['retain']


# Optical paths share an arbitrary piston. Work in differences from the last path.
DIFF = np.eye(8)[:-1] - np.eye(8)[-1]
OFFSETS = np.indices((3,)*7).reshape(7,-1).T.astype(float) - 1

def fuse(c,x,cov):
    # Resolve the lattice in the correlated posterior metric. All paths have
    # the same pitch. Compare lifts up to one cycle either side of each center.
    H = DIFF @ c['bridge']
    pitch = float(c['pitch'])
    v = DIFF @ c['fringe'] * (pitch/(2*np.pi)) - H@x
    v -= pitch*np.rint(v/pitch)
    S = H@cov@H.T + c['osd']**2 * (DIFF@DIFF.T)
    precision = np.linalg.inv(S)
    residuals = v + pitch*OFFSETS
    costs = np.einsum('ij,ij->i',residuals@precision,residuals)
    keep = costs < costs.min()+30.
    post = np.exp(-.5*(costs[keep]-costs.min()))
    post /= post.sum()
    gain = cov@H.T@precision
    mean = post@residuals[keep]
    centered = residuals[keep]-mean
    spread = centered.T@(post[:,None]*centered)
    return x + gain@mean, cov + gain@(spread-S)@gain.T


class Tracker:
    def __init__(self,d,a):
        self.base=np.r_[d,a]
        self.temp=np.zeros((12,)*3)
        self.reset_prior()

    def commit(self,c,k,d,a):
        self.temp=thermal_step(c,self.temp,k,d,a)
        return d,a

    def reset_prior(self):
        self.state=np.zeros(16)
        self.cov=np.zeros((16,16))

    def advance(self,c,k):
        # Keep the old endpoint in the state until all transit readings are processed.
        rho,beta,sd,lag=map(float,(c['rho'],c['beta'],c['sd'],c['lag']))
        I=np.eye(8)
        advance=np.block([[rho*I,np.zeros_like(I)],[(1-beta)*rho*I,beta*I]])
        F=np.column_stack((advance,np.vstack((I,(1-beta)*I))))
        h=c['response']
        t=c['fraction']
        layout=layouts(len(t),lag)
        filt=layout[-1]
        base=self.base+c['gain']@np.tanh(c['windows']@self.temp.ravel()/.55)
        old=np.eye(16,24)
        mix=np.column_stack((np.tile(t[:,None],(1,8)),np.tile(t[:,None]**2,(1,8))))
        design=h@(old+mix[:,:,None]*(F-old))
        kernel=c['monitor']*k[np.arange(3),c['mv']][:,None]
        f=c['hz'][:,None,None]*1e-6

        def model(xs,derivatives=False):
            phys=base+(xs@design.reshape(-1,24).T).reshape(len(xs),len(t),32)
            z=kernel*np.exp(f*(2j*np.pi*phys[:,None,:,:16]+2.5*phys[:,None,:,16:]))
            total=z.sum(-1)
            mag=abs(total)
            y=mag@filt.T
            if not derivatives:
                return y
            q=z[0]*(total[0].conj()/np.maximum(mag[0],1e-12))[...,None]
            jac=np.concatenate((-2*np.pi*q.imag,2.5*q.real),axis=2)*f
            return y,filt@np.einsum('bni,nip->bnp',jac,design)

        prior=np.r_[self.state,np.zeros(8)]
        jumps=np.vstack((np.zeros(8),c['shocks']))
        options=np.tile(prior,(len(jumps),1))
        options[:,16:]=jumps
        sigma=c['ms']
        score,_,_=register(model(options),c['trace'],layout)
        initial_cost=(score/sigma**2).sum(1)
        ranking=np.argsort(initial_cost)
        cov=np.zeros((24,24))
        cov[:16,:16]=self.cov
        cov[16:,16:]=sd**2*I
        precision=np.linalg.inv(cov+np.eye(24)*1.e-12)

        def fit(branch):
            prior=options[branch]
            x=prior
            for i in range(8):
                y,J=model(x[None],True)
                _,ind,M=register(y,c['trace'],layout)
                idx=(np.arange(3)[:,None],ind[0])
                R=M[0]/sigma[:,None,None]
                r=(R@(y[0][idx]-c['trace'])[...,None]).reshape(-1)
                D=(R@J[idx]).reshape(-1,24)
                post=np.linalg.inv(precision+D.T@D)
                delta=x-prior
                step=post@(D.T@r+precision@delta)
                x=x-step
                if abs(step).max()<1.e-6:
                    break
            cost=r@r+delta@precision@delta
            if branch:
                cost+=2*np.log(.55*8/.45)
            return cost,x,post

        # Compare competing load histories after accounting for the continuous
        # perturbation. Widen the search for a poorly explained scan.
        best=fit(ranking[0])
        for branch in ranking[1:]:
            if best[0]<1.65*(3*len(t)-12) and initial_cost[branch]>3*initial_cost[ranking[0]]:
                break
            trial=fit(branch)
            if trial[0]<best[0]:
                best=trial
        _,x,post=best
        self.state=F@x
        self.cov=F@post@F.T
        self.state,self.cov=fuse(c,self.state,self.cov)
        self.cov=(self.cov+self.cov.T)*.5
        current=base+h@self.state
        return self.commit(c,k,current[:16],current[16:].clip(-1.5,.95))
