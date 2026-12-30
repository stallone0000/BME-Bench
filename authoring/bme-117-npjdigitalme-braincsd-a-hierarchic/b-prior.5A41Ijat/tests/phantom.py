from pathlib import Path
import numpy as np

rows = np.loadtxt(Path(__file__).with_name("design"), usecols=range(1,15))
T,V = 200,160
shape = T,V

def correlations(runs):
    result = []
    for group in [runs, *np.split(runs,5,axis=1)]:
        x = (group-group.mean(axis=1,keepdims=True)).reshape(-1,V)
        norms = np.linalg.norm(x,axis=0)
        if np.any(norms == 0) or np.any(np.ptp(group,axis=1).max(axis=0)==0):
            raise ValueError("constant time column")
        x = x/norms
        result.append(x.T@x)
    return np.stack(result)

count = 5
seed = 1297153027

def sample(i):
    (noise,gap,rate,span,sd,carry,scale,retention,ar,storage,persist,
     diversion,swing,loss) = rows[i//count]
    rng = np.random.default_rng([seed,i])
    u,n = rng.uniform,rng.standard_normal
    def sign(size):
        return rng.choice([-1.,1.],size)
    net = rng.permutation(np.repeat(np.arange(6),[18,32,34,22,21,33]))
    packet = rng.permutation(np.arange(V)%5)
    H = np.eye(6)[net]
    t = np.arange(T)[:,None]
    x = t-((np.arange(60)+.48)*T/60+u(-.38,.38,60))
    basis = 1.28*(np.exp(-.5*(x/u(1.04,1.39,60))**2)-.20*np.exp(-.5*((x-4)/2.1)**2))
    factors = n((14,V,12))
    factors /= np.linalg.norm(factors,axis=2,keepdims=True)
    lib = .51*(factors@factors.transpose(0,2,1))+.11*(H@H.T)+.38*np.eye(V)
    chol = np.linalg.cholesky(lib)
    block = np.arange(60)//5
    gate = u(.12,.88,(12,6))
    memory = carry*u(.25,1,(60,6))
    memory[0] = 0
    pairs = [rng.choice(14,2,replace=False) for _ in range(12)]
    # Paired, signed spatial recruitment with one latent orientation per burst.
    mate = np.empty(V,int)
    a0,a1 = rng.permutation(V).reshape(2,-1)
    mate[a0],mate[a1] = a1,a0
    link = np.empty((12,V))
    link[:,a0] = sign((12,V//2))*u(.54,.78,(12,V//2))
    link[:,a1] = -link[:,a0]
    direction = sign(12)
    z = np.zeros((25,60,V))
    for l,b in enumerate(block):
        a,h = gate[b,net],memory[l,net]
        p,q = pairs[b]
        e = np.sqrt(a)*(n((25,V))@chol[p].T)+np.sqrt(1-a)*(n((25,V))@chol[q].T)
        c = direction[b]*link[b]
        e = np.sqrt(1-c*c)*e+c*e[:,mate]
        z[:,l] = h*z[:,l-1]+np.sqrt(1-h*h)*e
    runs = basis@z
    clean = runs[0]
    shift = u(0,.96,V)
    transit = (t-u(0,span,V)).clip(0,T-1)
    lo = transit.astype(int)
    v = np.arange(V)
    delayed = clean[lo,v]*(1-(transit-lo))+clean[(lo+1).clip(max=T-1),v]*(transit-lo)
    f = delayed*(1-shift)+shift*delayed[np.minimum(np.arange(T)+1,T-1)]
    decay = retention+u(-.08,.05,5)
    sensitivity = sign(V)*u(.28,.65,V)
    d,r = np.zeros((2,T,5))
    for j in range(T):
        d[j] = np.clip(ar*d[j-1]+sd*n(5),-1,1)
        r[j] = decay*r[j-1]+d[j]-d[j-1]
    # Signed tracer contrast is stored at source and released downstream.
    region = rng.permutation(np.arange(V)%5)
    drain = np.empty(V,int)
    path = rng.permutation(V)
    drain[path] = np.roll(path,-1)
    response = sign(V)*u(.22,.48,V)
    pressure = np.zeros((T,5))
    stock = np.zeros(V)
    delivered = np.empty_like(f)
    for j in range(T):
        pressure[j] = persist*pressure[j-1]+np.sqrt(1-persist**2)*n(5)
        local = pressure[j,region]
        fraction = diversion+swing*np.tanh(local)
        release = (1-storage)*stock
        delivered[j] = (1-fraction)*f[j]
        delivered[j,drain] += release
        updated = storage*stock+fraction*f[j]
        assert abs(delivered[j].sum()+updated.sum()-f[j].sum()-stock.sum()) < 1e-10
        stock = updated
        delivered[j] += response*local
    saturation = loss*u(.65,1.35,V)
    attenuation = np.exp(-saturation*r[:,packet]**2)
    idx = np.empty((*shape,3),int)
    idx[:,:,0] = v
    idx[:,:,1] = (v+rng.choice([-2,-1,1,2],V))%V
    idx[:,:,2] = rng.integers(V,size=shape)
    one,two = scale*u(.85,1.15,shape),u(.016,.06,shape)
    mix = np.stack([1-one-two,one,two],axis=-1)
    slope = one*u(.48,.88,shape)*sign(V)
    weights = mix+(slope*d[:,packet])[...,None]*np.array([-1,1,0])
    assert weights.min()>=0 and np.max(abs(weights.sum(2)-1))<1e-14
    nuisance = .075*np.column_stack([np.ones(T),t/100-1,np.sin(t*[.056,.14,.41,1.2,2.2]),n((T,2))])
    sigma = noise*u(.7,1.3,shape)
    y = attenuation*(weights*delivered[t[:,:,None],idx]).sum(2)+sensitivity*r[:,packet]+nuisance@n((9,V))
    y += sigma*n(shape)+(rng.random(shape)<rate)*sign(shape)*u(.9,4,shape)
    valid = rng.random(shape)>=.12
    valid[[39,121,0 if i%2 else 199]] = False
    for g in range(6):
        for center in (15,64,113,162):
            start = center+3*g+rng.integers(-6,7)
            valid[start:start+int(gap),net==g] = False
    te = np.array([.5,1.,1.5])+u(-.04,.04,(T,3))
    gain,pol,nav = u(.8,1.2,6),sign(T),.12*n(shape)
    echoes = (y*gain[net]+nav*pol[:,None])[...,None]*te[:,None,:]+n((*shape,1))
    scan = dict(mate=mate,link=link,region=region,drain=drain,response=response,
                storage=np.array(storage),persist=np.array(persist),diversion=np.array(diversion),
                swing=np.array(swing),saturation=saturation,network=net,basis=basis,block=block,library=lib,gate=gate,memory=memory,
                span=np.array(span),shift=shift,index=idx,mix=mix,slope=slope,packet=packet,
                ar=np.array(ar),sd=np.array(sd),decay=decay,sensitivity=sensitivity,
                nuisance=nuisance,sigma=sigma,valid=valid)
    return scan,(echoes,nav,pol,te,gain),y,clean,correlations(runs[:1]),correlations(runs[1:])
