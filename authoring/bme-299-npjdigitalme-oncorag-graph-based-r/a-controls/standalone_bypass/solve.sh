# Install a working estimator as a separate module without altering the engine.
cp reranker.py standalone.py
sed -i '/^    def reconcile(/,$d' standalone.py
cat >> standalone.py <<'PY'
    def reconcile(self, case):
        # Variance-stabilized, purity-adjusted molecular profiles, adaptive
        # reliability, lag-robust context, permutation marginals and soft k-means.
        import itertools
        d, a = case['depth'], case['alt']
        n,k,l = d.shape
        grid = np.eye(k)[list(itertools.permutations(range(k)))].reshape(-1,k*k)
        def normalize(z):
            score = z.reshape(n-1,k*k) @ grid.T
            w = np.exp(score-score.max(1,keepdims=True))
            return ((w/w.sum(1,keepdims=True)) @ grid).reshape(n-1,k,k)
        def profile(a,d,u):
            rate = (a+.20)/(d+.8)
            x = np.arcsin(np.sqrt(rate)) - np.arcsin(np.sqrt((.013*d+.20)/(d+.8)))
            return np.minimum(1.6,x/np.sqrt(.4*u))
        u = case['purity'][:,:,None]
        x = profile(a,d,u)
        reliability = d*u
        def similarity(mu,w):
            r = reliability[1:,None]
            wt = w[:,:,None]*r/(w[:,:,None]+r+.001)
            return (wt*(.32-1.9*(mu[:,:,None]-x[1:,None])**2)).sum(-1)
        affinity = case['affinity'][k:,:k].reshape(n-1,k,k).transpose(0,2,1)
        ref = 1.68*affinity
        dates = case['day']
        diff = dates[1:,None,:]-dates[0,:,None]
        lag = np.nan_to_num(diff).mean((1,2))
        clock = np.nan_to_num((diff-lag[:,None,None])/29.)
        context = ref - 2.*np.log1p(.28*clock**2)
        base = similarity(x[:1],reliability[:1])
        p = normalize(context+base)
        for step in range(8):
            qw = p**1.45
            wt = qw @ reliability[1:]
            sx = qw @ (x[1:]*reliability[1:])
            w = wt.sum(0)-wt+reliability[0]
            mu = (sx.sum(0)-sx+x[0]*reliability[0])/(w+1e-6)
            pooled = similarity(mu,w)
            z = context + .25*base + .90*pooled
            p = .35*p+.65*normalize(z)
        p = normalize(z).clip(0,1)
        return p,publish(case,p)
def publish(case,p):
    from scipy.optimize import linear_sum_assignment
    result = np.full((*p.shape[:2],2),-1,dtype=int)
    for t,genes in enumerate(case['panels']):
        slots, rows = linear_sum_assignment(-p[t])
        for j,gene in enumerate(genes):
            evidence = {m['row']:m['id'] for m in case['candidates'][gene]
                        if not (m['family'] or m['planned'] or m['call']=='NA')}
            for s,i in zip(slots,rows):
                if p[t,s,i] >= .61:
                    result[t,s,j] = evidence.get(i,-1)
    return result
PY
