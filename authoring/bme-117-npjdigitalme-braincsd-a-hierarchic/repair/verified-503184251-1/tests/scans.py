import numpy as np

# noise, gap, spike rate, delay, innovation, memory, second source, history retention
profiles = [
 (.055,5,.01,1.1,.21,.24,.12,.68),
 (.057,7,.013,1.3,.24,.23,.13,.72),
 (.076,5,.019,1.4,.28,.29,.14,.76),
 (.054,5,.035,1.1,.23,.18,.12,.65),
 (.056,5,.012,1.8,.21,.24,.13,.72),
 (.053,4,.012,1.2,.31,.32,.12,.86),
 (.057,4,.014,1.5,.24,.28,.17,.71),
 (.069,9,.018,1.3,.28,.25,.14,.77),
 (.055,4,.014,1.3,.32,.21,.13,.9),
 (.056,7,.021,1.4,.23,.26,.12,.68),
 (.053,5,.015,1.1,.25,.42,.12,.8),
 (.073,5,.032,1.7,.32,.29,.16,.82)]
T,V,L=200,160,60
def generate(i):
    noise,gap,p,span,sd,mem,mix2,dec=profiles[i//2]
    rng=np.random.default_rng(503184251+i)
    u,n=rng.uniform,rng.standard_normal
    t=np.arange(T)[:,None]
    v=np.arange(V)
    net=rng.permutation(np.repeat(np.arange(6),[18,32,34,22,21,33]))
    packet=rng.permutation(v%5)
    lag=t-(np.arange(L)+.48)*T/L-u(-.38,.38,L)
    width=u(1.04,1.39,L)
    basis=1.28*(np.exp(-.5*(lag/width)**2)-.20*np.exp(-.5*((lag-4)/2.1)**2))
    H=np.eye(6)[net]
    lib=[]
    for k in range(14):
        f=n((V,12))
        f/=np.linalg.norm(f,axis=1,keepdims=True)
        lib.append(.51*(f@f.T)+.11*(H@H.T)+.38*np.eye(V))
    lib=np.stack(lib)
    pairs=[rng.choice(14,2,replace=False) for _ in range(12)]
    block=np.arange(L)//5
    gate=u(.12,.88,(12,6))
    memory=u(.25*mem,mem,(L,6))
    memory[0]=0
    chol=np.linalg.cholesky(lib)
    z=np.empty((25,L,V))
    for l,b in enumerate(block):
        j,k=pairs[b]
        a,h=gate[b,net],memory[l,net]
        e=np.sqrt(a)*(n((25,V))@chol[j].T)+np.sqrt(1-a)*(n((25,V))@chol[k].T)
        z[:,l]=e if not l else h*z[:,l-1]+np.sqrt(1-h*h)*e
    clean=basis@z
    x=clean[0]
    shift=u(0,.96,V)
    rtime=np.maximum(0,t-u(0,span,V))
    low=rtime.astype(int)
    Z=x[low,v]+(rtime-low)*(x[np.minimum(low+1,T-1),v]-x[low,v])
    F=(1-shift)*Z+shift*Z[np.minimum(np.arange(T)+1,T-1)]
    ar=.76 if i//2!=8 else .94
    decay=u(dec-.08,dec+.05,5)
    d=np.zeros((T,5))
    hist=np.zeros_like(d)
    for j in range(T):
        d[j]=np.clip(ar*d[j-1]+sd*n(5),-1,1)
        hist[j]=decay*hist[j-1]+d[j]-d[j-1]
    index=np.empty((T,V,3),int)
    index[:,:,0]=v
    index[:,:,1]=(v+rng.choice([-2,-1,1,2],V))%V
    index[:,:,2]=rng.integers(V,size=(T,V))
    mix=np.empty_like(index,float)
    mix[:,:,1]=mix2*u(.85,1.15,(T,V))
    mix[:,:,2]=u(.016,.06,(T,V))
    mix[:,:,0]=1-mix[:,:,1:].sum(2)
    slope=mix[:,:,1]*rng.choice([-1,1],V)*u(.48,.88,(T,V))
    sensitivity=u(.28,.65,V)*rng.choice([-1,1],V)
    q=slope*d[:,packet]
    w=mix.copy()
    w[:,:,0]-=q
    w[:,:,1]+=q
    nuisance=np.column_stack([np.ones(T),t/100-1,np.sin(t*np.array([.056,.14,.41,1.2,2.2])),n((T,2))])*.075
    sigma=noise*u(.7,1.3,(T,V))
    Y=(F[t,index.reshape(T,-1)].reshape(index.shape)*w).sum(2)+sensitivity*hist[:,packet]
    Y+=nuisance@n((9,V))+sigma*n((T,V))+(rng.random((T,V))<p)*rng.choice([-1,1],(T,V))*u(.9,4,(T,V))
    valid=rng.random((T,V))>.09
    valid[[0 if i%2 else 199,39,121]]=False
    for g in range(6):
        j=12+30*g+rng.integers(-7,8)
        valid[j:j+gap,net==g]=False
    scan=dict(network=net,basis=basis,block=block,library=lib,gate=gate,memory=memory,span=np.array(span),
              shift=shift,index=index,mix=mix,slope=slope,packet=packet,ar=np.array(ar),sd=np.array(sd),
              decay=decay,sensitivity=sensitivity,nuisance=nuisance,sigma=sigma,valid=valid)
    te=np.array([.5,1.,1.5])+u(-.04,.04,(T,3))
    gain=u(.8,1.2,6)
    nav=.12*n((T,V))
    pol=rng.choice([-1.,1.],T)
    echo=(Y*gain[net]+nav*pol[:,None])[...,None]*te[:,None,:]+n((T,V,1))
    return scan,clean,Y,(echo,nav,pol,te,gain)
