"""Deterministic hidden workload generator: 3 boundary batches + 6 scored adversarial regimes."""
import numpy as np
from reference import B_BITS, B_SUM, ref_atlas


def _sample_bijection(rng, routing):
    N = routing.shape[0]
    valid = routing > 0.0
    dp = [dict() for _ in range(N + 1)]
    dp[N][0] = 1.0
    for n in range(N - 1, -1, -1):
        cols = np.flatnonzero(valid[n])
        for mask, val in dp[n + 1].items():
            for q in cols:
                bit = 1 << int(q)
                if not (mask & bit):
                    dp[n][mask | bit] = dp[n].get(mask | bit, 0.0) + val * float(routing[n, q])
    full = (1 << N) - 1
    rem = full
    pi = np.zeros(N, dtype=np.int64)
    for n in range(N):
        cols = [int(q) for q in np.flatnonzero(valid[n]) if (rem & (1 << int(q)))]
        ws = np.array([routing[n, q] * dp[n + 1].get(rem ^ (1 << q), 0.0) for q in cols], dtype=np.float64)
        ws /= ws.sum()
        q_pick = int(rng.choice(cols, p=ws))
        pi[n] = q_pick
        rem ^= 1 << q_pick
    return pi


def build_edge_batches(model, clock):
    """Three unscored boundary & interface batches covering extreme valid shapes and zeros."""
    edges = []

    # Edge 1: Minimal N=1, T=1, K=1, Q=1, zero observations, window=[0]
    r1 = np.random.default_rng(701)
    s1 = r1.uniform(0.1, 1.8, (1, 3, 24)).astype(np.float32)
    f1 = r1.uniform(0.1, 1.8, (1, 3, 24)).astype(np.float32)
    X1 = ref_atlas(model, clock, s1, f1)
    b1 = dict(
        start=s1, finish=f1,
        prior=np.full((1, 3, 22), 1.0 / 22.0, dtype=np.float64),
        initial=np.array([0.5, 0.3, 0.2], dtype=np.float64),
        step=np.full((1, 3, 22, 22), 1.0 / 22.0, dtype=np.float64),
        switch=np.array([[[0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]]], dtype=np.float64),
        accept=np.ones((1, 2, 3, 8), dtype=np.float64),
        mix=np.array([[[0.7, 0.15, 0.15], [0.15, 0.7, 0.15], [0.15, 0.15, 0.7]]], dtype=np.float64),
        panel=np.array([[17]], dtype=np.int64),
        gain=np.array([[1.5]], dtype=np.float64),
        background=np.array([[0.4]], dtype=np.float64),
        y=np.array([[[0]]], dtype=np.int64),
        meter=np.array([[1]], dtype=np.int64),
        signal=np.full((1, 2, 3, 3, 2, 8, 2), 1.2, dtype=np.float64),
        pulse=np.array([[[0, 0]]], dtype=np.int64),
        window=np.array([0], dtype=np.int64),
        routing=np.array([[1.0]], dtype=np.float64),
    )
    edges.append(("edge_minimal_single_well", b1, X1))

    # Edge 2: N=3, T=3, K=1, Q=3, full handover window=[1,1,1], forced non-identity cyclic bijection + zero counts + meter=0 and Q
    r2 = np.random.default_rng(702)
    s2 = r2.uniform(0.05, 2.2, (3, 3, 24)).astype(np.float32)
    f2 = r2.uniform(0.05, 2.2, (3, 3, 24)).astype(np.float32)
    X2 = ref_atlas(model, clock, s2, f2)
    step2 = np.full((3, 3, 22, 22), 1.0 / 22.0, dtype=np.float64)
    routing2 = np.array([
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
    ], dtype=np.float64)
    b2 = dict(
        start=s2, finish=f2,
        prior=np.full((3, 3, 22), 1.0 / 22.0, dtype=np.float64),
        initial=np.array([0.2, 0.5, 0.3], dtype=np.float64),
        step=step2,
        switch=np.tile(np.array([[0.5, 0.3, 0.2], [0.2, 0.5, 0.3], [0.3, 0.2, 0.5]]), (3, 1, 1)),
        accept=r2.uniform(0.4, 2.0, (3, 4, 3, 8)),
        mix=np.tile(np.array([[0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]]), (3, 1, 1)),
        panel=np.array([[0], [11], [23]], dtype=np.int64),
        gain=np.full((3, 1), 1.8, dtype=np.float64),
        background=np.full((3, 1), 0.3, dtype=np.float64),
        y=np.zeros((3, 3, 1), dtype=np.int64),
        meter=np.array([[0, -1, 3], [0, 1, 2], [-1, 0, 0]], dtype=np.int64),
        signal=r2.uniform(0.5, 5.0, (3, 4, 3, 3, 2, 8, 2)),
        pulse=np.zeros((3, 3, 2), dtype=np.int64),
        window=np.array([1, 1, 1], dtype=np.int64),
        routing=routing2,
    )
    edges.append(("edge_full_handover_forced_cycle", b2, X2))

    # Edge 3: N=2, T=4, K=24, Q=2, window=[0,0,0,0] (no handover), all visits metered, phase reversals
    r3 = np.random.default_rng(703)
    s3 = r3.uniform(0.05, 2.4, (2, 3, 24)).astype(np.float32)
    f3 = r3.uniform(0.05, 2.4, (2, 3, 24)).astype(np.float32)
    X3 = ref_atlas(model, clock, s3, f3)
    step3 = np.zeros((4, 3, 22, 22), dtype=np.float64)
    for t in range(4):
        for c in range(3):
            for s in range(22):
                p = s // 2
                for dp, w in [(-2, 0.2), (-1, 0.3), (0, 0.3), (1, 0.2)]:
                    pn = int(np.clip(p + dp, 0, 10))
                    step3[t, c, s, 2 * pn] += 0.6 * w
                    step3[t, c, s, 2 * pn + 1] += 0.4 * w
    b3 = dict(
        start=s3, finish=f3,
        prior=np.full((2, 3, 22), 1.0 / 22.0, dtype=np.float64),
        initial=np.array([0.4, 0.4, 0.2], dtype=np.float64),
        step=step3,
        switch=np.tile(np.array([[0.4, 0.3, 0.3], [0.3, 0.4, 0.3], [0.3, 0.3, 0.4]]), (4, 1, 1)),
        accept=r3.uniform(0.5, 1.8, (4, 3, 3, 8)),
        mix=np.tile(np.array([[0.5, 0.3, 0.2], [0.2, 0.5, 0.3], [0.3, 0.2, 0.5]]), (4, 1, 1)),
        panel=np.tile(np.arange(24, dtype=np.int64), (4, 1)),
        gain=r3.uniform(0.8, 1.5, (4, 24)),
        background=r3.uniform(0.3, 0.9, (4, 24)),
        y=r3.integers(0, 4, (2, 4, 24), dtype=np.int64),
        meter=np.array([[0, 1, 1, 2], [0, 0, 0, 0]], dtype=np.int64),
        signal=r3.uniform(0.5, 4.0, (4, 3, 3, 3, 2, 8, 2)),
        pulse=r3.integers(0, 5, (2, 4, 2), dtype=np.int64),
        window=np.zeros(4, dtype=np.int64),
        routing=np.array([[0.6, 0.4], [0.4, 0.6]], dtype=np.float64),
    )
    edges.append(("edge_no_handover_reversals", b3, X3))

    for i,(_,b,_) in enumerate(edges):
        N,T,_ = b["y"].shape
        R = b["accept"].shape[1]
        rng = np.random.default_rng(443+i)
        b.update(cut=np.array([0]),balance=np.array([1 if i==0 else 0]),
                 order=np.stack([rng.permutation(3) for _ in range(T)]),
                 flow=rng.uniform(.2,2,(T,3,22,22,22)),
                 seal=rng.uniform(.05,1,(N,N,R)), reset=np.eye(N)[::-1].copy())
    return edges


SEED = 348350398
SPECS = [
    # name, wells, visits, genes, supply, last visit before service, socket width
    ('return_lag',6,5,4,5,1,2),
    ('direction_changes',6,6,7,5,2,2),
    ('depletion_front',6,6,5,4,1,3),
    ('delayed_panel',6,10,24,10,4,2),
    ('optical_continuity',8,4,2,4,1,2),
    ('crossed_banks',12,10,24,10,4,4),
]


def simulate(rng,b,X):
    N,T,K = b['y'].shape
    Q = len(b['accept'][0])-1
    C = b['cut'][0]
    left,right = [_sample_bijection(rng,b[key]) for key in ('routing','reset')]
    c = np.arange(3)
    d = np.indices((22,)*3).reshape(3,-1)
    pattern = np.array([4,2,1]) @ (d%2)
    cost = B_SUM[pattern]
    for n in range(N):
        old = [rng.choice(22,p=w) for w in b['prior'][n]]
        m = rng.choice(3,p=b['initial'])
        r = 0
        for t in range(T):
            prob = b['accept'][t,r,m,pattern]*(r+cost<=Q)
            a,f,g = b['order'][t]
            for h,u in ((a,old[g]),(f,d[a]),(g,d[f])):
                prob *= b['step'][t,h,old[h],d[h]]*b['flow'][t,h,u,old[h],d[h]]
            idx = rng.choice(len(prob),p=prob/prob.sum())
            new = d[:,idx]
            j = rng.choice(3,p=b['switch'][t,m])
            means = b['signal'][t,r,m,j,old[m]%2,pattern[idx]]
            row = (left if t<=C else right)[n] if b['window'][t] else n
            b['pulse'][row,t] = rng.poisson(means)
            expr = b['mix'][t,j] @ np.expm1(X[n,c,new//2])
            b['y'][n,t] = rng.poisson(b['background'][t]+b['gain'][t]*expr[b['panel'][t]])
            r += cost[idx]
            if t==C:
                b['balance'][0] += r
                # A noisy observed peak in the continuity scan. Its
                # likelihood is tabulated for all possible row pairs.
                b['seal'][left[n],right[n],r] = .99
            if t==T-1 or (t!=C and rng.random()<.1):
                b['meter'][n,t] = r
            old,m = new,j


def plate(model,clock,seed,name,N,T,K,Q,C,width):
    rng = np.random.default_rng(seed)
    R = Q+1
    def norm(x):
        return x/x.sum(-1,keepdims=True)
    def bank(offset):
        group = (np.arange(N)+offset)%N//width
        mask = group[:,None]==group[rng.permutation(N)]
        return mask*rng.uniform(.65,1.35,(N,N))
    start,finish = rng.uniform(.08,.5,(2,N,3,24)).astype(np.float32)
    for n in range(N):
        for c in range(3):
            ix = rng.permutation(24)
            start[n,c,ix[:8]] += rng.uniform(1.4,2.5,8)
            finish[n,c,ix[8:16]] += rng.uniform(1.4,2.5,8)
    X = ref_atlas(model,clock,start,finish)
    optical = name=='optical_continuity'
    prior = norm(rng.uniform(.1,1,(N,3,22)))
    step = np.empty((T,3,22,22))
    flow = np.empty((T,3,22,22,22))
    order = np.stack([rng.permutation(3) for _ in range(T)])
    u,s,d = np.indices((22,)*3)
    for t in range(T):
        for c in range(3):
            jump = d//2-s//2
            base = .22+np.exp(-.5*((jump[0]-1)/2.5)**2)
            step[t,c] = norm(base*np.where(d[0]%2, .28+.35*(s[0]%2),1.))
            # Chamber response to upstream maturation and uptake, with
            # alternating excitatory and inhibitory perfusion conditions.
            target = u//2 if (c+t)%3 else 10-u//2
            if name=='return_lag':
                target = u//2
            if name=='direction_changes':
                target = 10-u//2 if t%2 else u//2
            center = .86*target+.14*(s//2)+.35*(2*(s%2)-1)
            phase = .00015+np.exp(-.5*((d//2-center)/.58)**2)
            active = ((u%2)==0) & (u//2>=4)
            if name=='depletion_front':
                active = (u%2)==0
            response = np.where(d%2==active,1.,.024)
            flow[t,c] = phase*response
    stay = .99 if optical else .45
    switch = np.tile(stay*np.eye(3)+(1-stay)/3,(T,1,1))
    mix = np.tile(.5*np.eye(3)+.5/3,(T,1,1))
    gain = rng.uniform(.08,.25,(T,K))
    if name=='delayed_panel':
        gain[:-2] *= .02
        gain[-2:] *= 5
    if optical:
        gain *= .001
    accept = rng.uniform(.6,1.4,(T,R,3,8))
    if name=='depletion_front':
        accept *= np.where(B_SUM==1,7.,.3)
    signal = rng.uniform(1.,4.,(T,R,3,3,2,8,2))
    signal[...,0] += B_SUM*1.4
    signal[...,1] += np.arange(2)[:,None]*2.5
    if optical:
        signal[:] = np.array([[1.,1.],[21.,1.],[1.,21.]])[:,None,None,:]
    if name=='crossed_banks':
        signal[...,1] += np.arange(3)[:,None,None]*7
    b = dict(start=start,finish=finish,prior=prior,initial=np.full(3,1/3),
             step=step,order=order,flow=flow,switch=switch,mix=mix,accept=accept,
             gain=gain,background=rng.uniform(.1,.6,(T,K)),
             panel=np.stack([rng.choice(24,K,replace=False) for _ in range(T)]),
             signal=signal,y=np.zeros((N,T,K),dtype=np.int64),
             meter=np.full((N,T),-1),pulse=np.zeros((N,T,2),dtype=np.int64),
             routing=bank(0),reset=bank(width//2),cut=np.array([C]),
             window=np.ones(T,dtype=np.int64),balance=np.zeros(1,dtype=np.int64),
             seal=rng.uniform(.00002,.0004,(N,N,R)))
    if name in ('delayed_panel','direction_changes'):
        b['window'][::3] = 0
    if optical:
        b['routing'] = np.eye(N)[rng.permutation(N)]
        b['switch'][:] = np.eye(3)
        # Near-complete loss of first-cartridge sensitivity.
        b['signal'][:C+1] = 1.
        b['reset'] = np.eye(N)+np.eye(N)[[1,2,3,4,5,0,7,6]]
    if not optical:
        # Other compatible peaks keep the volume and row constraints active.
        b["seal"] += .65*(rng.random(b["seal"].shape)<.22)
    simulate(rng,b,X)
    if optical:
        # A calibrated ambiguity fixture. Six sockets share one offset.
        # Two more can be swapped as a pair. First-cartridge reads are
        # uninformative. Consecutive second rows show distinct valve states.
        b['accept'][:] = 1.
        b['mix'][:] = 1/3
        b['seal'][:] = .50
        for n,i in enumerate(np.argmax(b['routing'],axis=1)):
            b['seal'][i,n,:] = .895 if n<6 else .515
            b['pulse'][n,C+1:] = rng.poisson([21,1] if n%2 else [1,21],(T-C-1,2))
    return b,X


def build_scored_batches(model,clock):
    return [(spec[0],*plate(model,clock,SEED+i,*spec)) for i,spec in enumerate(SPECS)]
