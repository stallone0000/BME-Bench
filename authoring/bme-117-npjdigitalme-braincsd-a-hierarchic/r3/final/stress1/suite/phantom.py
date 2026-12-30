"""Independent acquisition simulator. Only scan and echo arrays cross the worker boundary."""
import numpy as np

ROWS = [
 (.048,4,.010,1.15,.23,.36,.12,.68,.76,.43,.74,.25,.22,.50),
 (.050,6,.014,1.35,.24,.42,.13,.72,.78,.57,.81,.28,.25,.60),
 (.063,4,.018,1.55,.27,.39,.14,.77,.82,.64,.85,.26,.24,.65),
 (.048,5,.029,1.25,.25,.32,.13,.65,.73,.50,.68,.29,.26,.55),
 (.049,4,.013,1.65,.30,.38,.15,.87,.92,.38,.79,.25,.23,.80),
 (.056,5,.020,1.45,.28,.50,.16,.81,.86,.60,.89,.30,.27,.70),
 (.059,6,.026,1.60,.26,.47,.14,.69,.88,.48,.87,.27,.24,.85),
 (.053,5,.032,1.20,.31,.44,.16,.80,.77,.65,.70,.26,.22,.75),
 (.061,5,.012,1.50,.24,.49,.12,.84,.90,.41,.82,.31,.28,.55),
 (.055,6,.022,1.40,.29,.37,.15,.75,.83,.55,.76,.29,.25,.65)]
T,V = 200,160
TV = T,V
ranges = [slice(None)] + [slice(i,i+40) for i in range(0,T,40)]

def correlations(runs):
    matrices = []
    for sl in ranges:
        part = runs[:,sl,:]
        centered = (part-part.mean(1,keepdims=True)).reshape(-1,V)
        assert np.all(np.ptp(part,axis=1) > 0)
        unit = centered / np.linalg.norm(centered,axis=0)
        matrices.append(unit.T @ unit)
    return np.stack(matrices)

def generate(i):
    rng = np.random.default_rng([2390607192,0xff8201ab,i])
    U,N,P = rng.uniform,rng.standard_normal,rng.permutation
    def sign(shape):
        return rng.choice([-1.,1.],shape)
    noise,gap,prob,span,sd,carry,scale,ret,ar,rho,b,div,swing,loss = ROWS[i//3]
    v = np.arange(V)
    t = np.arange(T)[:,None]
    net = P(np.repeat(np.arange(6),[18,32,34,22,21,33]))
    packet,region = [P(v%5) for _ in range(2)]
    centers = (np.arange(60)+.48)*T/60 + U(-.38,.38,60)
    x = t-centers
    basis = 1.28*(np.exp(-.5*(x/U(1.04,1.39,60))**2)-.2*np.exp(-.5*((x-4)/2.1)**2))
    H = np.eye(6)[net]
    factors = N((14,V,12))
    factors /= np.linalg.norm(factors,axis=2,keepdims=True)
    # Alternate distributed and coherent recruitment states. The leading
    # pattern has signed lobes and is shared across events of that state.
    leading = sign((14,V,1))
    strength = np.repeat([0.,.59],7)[:,None,None]
    library = ((.875-strength)*(factors @ factors.transpose(0,2,1))
               + strength*(leading @ leading.transpose(0,2,1))
               + .11*(H@H.T)+.015*np.eye(V))
    root = np.linalg.cholesky(library)
    block = np.arange(60)//5
    gate = U(.12,.88,(12,6))
    memory = carry*U(.25,1,(60,6))
    memory[0] = 0
    left,right = P(V).reshape(2,-1)
    mate = np.empty_like(v)
    mate[left],mate[right] = right,left
    link = np.empty((12,V))
    link[:,left] = sign((12,80))*U(.54,.78,(12,80))
    link[:,right] = -link[:,left]
    z = np.zeros((25,60,V))
    for j in range(12):
        first,second = rng.choice(14,2,replace=False)
        a = gate[j,net]
        c = sign(())*link[j]
        for l in range(5*j,5*j+5):
            e = np.sqrt(a)*(N((25,V)) @ root[first].T)
            e += np.sqrt(1-a)*(N((25,V)) @ root[second].T)
            coupled = np.sqrt(1-c*c)*e+c*e[:,mate]
            assert np.max(abs((coupled**2-e**2).sum(1))) < 1e-10
            h = memory[l,net]
            z[:,l] = h*z[:,l-1]+np.sqrt(1-h*h)*coupled
    runs = basis @ z
    X = runs[0].copy()
    targets = X,correlations(runs[:1]),correlations(runs[1:])
    order = P(V)
    drain = np.empty_like(order)
    drain[order] = np.roll(order,-1)
    response = sign(V)*U(.22,.48,V)
    saturation = loss*U(.65,1.35,V)
    shift = U(0,.96,V)
    decay = ret+U(-.08,.05,5)
    sensitivity = sign(V)*U(.28,.65,V)
    pos = np.maximum(t-U(0,span,V),0)
    lo = pos.astype(int)
    Z = X[lo,v]+(pos-lo)*(X[np.minimum(lo+1,T-1),v]-X[lo,v])
    F = (1-shift)*Z+shift*Z[np.minimum(np.arange(T)+1,T-1)]
    signal = np.empty(TV)
    motion,history = np.zeros((2,T,5))
    tone = np.zeros(5)
    reservoir = np.zeros(V)
    for k in range(T):
        tone = b*tone+np.sqrt(1-b*b)*N(5)
        p = tone[region]
        diverted = (div+swing*np.tanh(p))*F[k]
        out = F[k]-diverted
        out[drain] += (1-rho)*reservoir
        new = rho*reservoir+diverted
        assert abs((out+new).sum()-(F[k]+reservoir).sum()) < 1e-10
        reservoir = new
        signal[k] = out+response*p
        motion[k] = np.clip(ar*motion[k-1]+sd*N(5),-1,1)
        history[k] = decay*history[k-1]+motion[k]-motion[k-1]
    index = np.empty((T,V,3),int)
    index[:,:,0] = v
    index[:,:,1] = (v+rng.choice([-2,-1,1,2],V))%V
    index[:,:,2] = rng.integers(V,size=TV)
    one,two = scale*U(.85,1.15,TV),U(.016,.06,TV)
    mix = np.stack((1-one-two,one,two),axis=2)
    slope = one*U(.48,.88,TV)*sign(V)
    weights = mix+slope[:,:,None]*motion[:,packet,None]*np.array([-1,1,0])
    assert weights.min() >= 0 and abs(weights.sum(2)-1).max()<1e-14
    r = history[:,packet]
    Y = np.exp(-saturation*r*r)*(weights*signal[t[:,:,None],index]).sum(2)+r*sensitivity
    nuisance = .075*np.column_stack((np.ones(T),t/100-1,np.sin(t*[.056,.14,.41,1.2,2.2]),N((T,2))))
    sigma = noise*U(.7,1.3,TV)
    Y += nuisance@N((9,V))+sigma*N(TV)+(rng.random(TV)<prob)*sign(TV)*U(.9,4,TV)
    valid = rng.random(TV)>=.12
    valid[[39,121,199 if i%2==0 else 0]] = False
    for g in range(6):
        for start in np.array([15,64,113,162])+3*g+rng.integers(-6,7,4):
            valid[start:start+gap,net==g] = False
    te = [.5,1,1.5]+U(-.04,.04,(T,3))
    gain,polarity,nav = U(.8,1.2,6),sign(T),.12*N(TV)
    echoes = (Y*gain[net]+nav*polarity[:,None])[:,:,None]*te[:,None,:]+N((*TV,1))
    scan = dict(network=net,basis=basis,block=block,library=library,gate=gate,memory=memory,
                mate=mate,link=link,region=region,response=response,drain=drain,saturation=saturation,
                shift=shift,index=index,mix=mix,slope=slope,packet=packet,decay=decay,
                sensitivity=sensitivity,nuisance=nuisance,sigma=sigma,valid=valid)
    scan.update({k:np.array(value) for k,value in dict(persist=b,diversion=div,swing=swing,
                storage=rho,span=span,ar=ar,sd=sd).items()})
    return scan,(echoes,nav,polarity,te,gain),np.where(valid,Y,0.),targets
