from pathlib import Path
import numpy as np

design = np.loadtxt(Path(__file__).with_name("design"))
T, V = 200, 160
shape = T, V
v = np.arange(V)
t = np.arange(T)[:, None]


def correlations(runs):
    # Keep realizations separate when centering.
    def gram(y):
        z = (y - y.mean(axis=1, keepdims=True)).reshape(-1, V)
        norms = np.linalg.norm(z, axis=0)
        if (norms == 0).any() or not np.isfinite(norms).all():
            raise ValueError("invalid temporal norm")
        z /= norms
        return z.T @ z
    return np.stack([gram(runs)] + [gram(w) for w in np.split(runs, 5, axis=1)])


def generate(i):
    noise, gap, spikes, span, sd, carry, scale, retention, ar, storage, persist, diversion, swing, loss = design[i//3]
    rng = np.random.default_rng([0x39f85a81, 0xd2b701cc, i])
    U, N = rng.uniform, rng.standard_normal

    def signs(size):
        return rng.choice([-1., 1.], size=size)

    net = rng.permutation(np.repeat(np.arange(6), [18,32,34,22,21,33]))
    membership = np.eye(6)[net]
    x = t - ((np.arange(60)+.48)*200/60 + U(-.38,.38,60))
    basis = 1.28*(np.exp(-.5*(x/U(1.04,1.39,60))**2) - .2*np.exp(-.5*((x-4)/2.1)**2))
    f = N((14,V,12))
    f /= np.linalg.norm(f, axis=2, keepdims=True)
    mode = signs((14,V,1))
    u = np.repeat([0.,.59],7)[:,None,None]
    library = ((.875-u)*(f @ f.transpose(0,2,1)) + .11*(membership @ membership.T)
               + .015*np.eye(V) + u*(mode @ mode.transpose(0,2,1)))
    chol = np.linalg.cholesky(library)
    block = np.arange(60)//5
    gate = U(.12,.88,(12,6))
    memory = carry*U(.25,1,(60,6))
    memory[0] = 0
    left,right = rng.permutation(V).reshape(2,-1)
    mate = np.empty_like(v)
    mate[left],mate[right] = right,left
    link = np.empty((12,V))
    link[:,left] = signs((12,80))*U(.54,.78,(12,80))
    link[:,right] = -link[:,left]
    z = np.empty((25,60,V))
    prev = 0.
    for b in range(12):
        j,k = rng.choice(14,2,replace=False)
        a = gate[b,net]
        c = signs(1)*link[b]
        for l in range(5*b,5*b+5):
            e = np.sqrt(a)*(N((25,V)) @ chol[j].T) + np.sqrt(1-a)*(N((25,V)) @ chol[k].T)
            rotated = np.sqrt(1-c*c)*e + c*e[:,mate]
            assert np.max(abs((rotated**2-e**2).sum(1))) < 1e-10
            h = memory[l,net]
            z[:,l] = prev = h*prev + np.sqrt(1-h*h)*rotated
    runs = basis @ z
    X = runs[0]
    region = rng.permutation(v//32)
    cycle = rng.permutation(V)
    drain = np.empty_like(v)
    drain[cycle] = np.roll(cycle,-1)
    response = signs(V)*U(.22,.48,V)
    saturation = loss*U(.65,1.35,V)
    shift = U(0,.96,V)
    time = np.clip(t-U(0,span,V),0,T-1)
    lower = time.astype(int)
    frac = time-lower
    Z = (1-frac)*X[lower,v] + frac*X[np.ceil(time).astype(int),v]
    F = (1-shift)*Z + shift*Z[np.minimum(np.arange(T)+1,T-1)]
    packet = rng.permutation(v//32)
    decay = retention + U(-.08,.05,5)
    sensitivity = signs(V)*U(.28,.65,V)
    H = np.empty(shape)
    d,r = np.zeros((2,T,5))
    p = np.zeros(5)
    S = np.zeros(V)
    upstream = drain.argsort()
    for j in range(T):
        p = persist*p + np.sqrt(1-persist**2)*N(5)
        alpha = diversion + swing*np.tanh(p[region])
        D = (1-alpha)*F[j] + (1-storage)*S[upstream]
        old,S = S,storage*S+alpha*F[j]
        assert abs((D+S-F[j]-old).sum()) < 1e-10
        H[j] = D + response*p[region]
        d[j] = np.clip(ar*d[j-1]+sd*N(5),-1,1)
        r[j] = decay*r[j-1]+d[j]-d[j-1]
    index = rng.integers(V,size=(*shape,3))
    index[:,:,0] = v
    index[:,:,1] = (v+rng.choice([-2,-1,1,2],V))%V
    one,two = scale*U(.85,1.15,shape), U(.016,.06,shape)
    mix = np.stack([1-one-two,one,two],axis=-1)
    slope = one*U(.48,.88,shape)*signs(V)
    weights = mix + (slope*d[:,packet])[:,:,None]*np.array([-1.,1.,0.])
    assert weights.min() >= 0 and np.max(abs(weights.sum(2)-1)) < 1e-14
    nuisance = .075*np.column_stack([np.ones(T), t/100-1, np.sin(t*[.056,.14,.41,1.2,2.2]), N((T,2))])
    sigma = noise*U(.7,1.3,shape)
    history = r[:,packet]
    Y = (np.exp(-saturation*history**2)*(weights*H[t[:,:,None],index]).sum(2)
         + sensitivity*history + nuisance @ N((9,V)) + sigma*N(shape)
         + (rng.random(shape)<spikes)*signs(shape)*U(.9,4,shape))
    valid = rng.random(shape)>=.12
    valid[[39,121,0 if i%2 else 199]] = False
    for center in (15,64,113,162):
        for g in range(6):
            start = center+3*g+rng.integers(-6,7)
            valid[start:start+int(gap),net==g] = False
    te = [.5,1.,1.5]+U(-.04,.04,(T,3))
    gain,pol,nav = U(.8,1.2,6),signs(T),.12*N(shape)
    echoes = N((*shape,1)) + te[:,None,:]*(Y*gain[net]+pol[:,None]*nav)[:,:,None]
    scan = dict(network=net,basis=basis,block=block,library=library,gate=gate,memory=memory,
                mate=mate,link=link,region=region,response=response,drain=drain,saturation=saturation,
                shift=shift,index=index,mix=mix,slope=slope,packet=packet,decay=decay,
                sensitivity=sensitivity,nuisance=nuisance,sigma=sigma,valid=valid)
    for name,value in zip("persist diversion swing storage span ar sd".split(),
                          (persist,diversion,swing,storage,span,ar,sd)):
        scan[name] = np.array(value)
    return scan,(echoes,nav,pol,te,gain),Y,X,correlations(runs[:1]),correlations(runs[1:])
