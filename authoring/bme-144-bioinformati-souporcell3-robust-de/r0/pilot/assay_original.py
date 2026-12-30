import numpy as np

# donors, loci, mean singlets, coverage, ambient, mixed fraction,
# related pairs, expression contrast, abundance skew, readout sites,
# repeat dependence, enrichment, minority share
PANELS = [
    (16,1024,68,110,.05,.00,0,.35,.20,26,.18,.20,.40),
    (20,1152,74,119,.08,.05,2,.40,.30,34,.35,.25,.30),
    (24,1280,78,130,.10,.10,0,.50,.42,43,.50,.30,.35),
    (28,1152,66,116,.06,.10,3,.32,.35,30,.22,.24,.25),
    (32,1408,76,140,.08,.05,2,.48,.32,38,.42,.28,.35),
    (18,1024,82,105,.14,.10,1,.35,.38,39,.46,.20,.30),
    (26,1280,75,132,.11,.05,4,.48,.20,46,.60,.32,.25),
    (22,1152,68,116,.08,.00,1,.55,.42,25,.40,.30,.40),
    (30,1280,74,120,.06,.10,0,.48,.40,36,.53,.22,.25),
    (24,1408,80,140,.12,.10,2,.30,.32,42,.32,.30,.40),
    (32,1152,66,113,.07,.05,3,.38,.36,31,.20,.26,.30),
    (28,1408,82,142,.10,.10,1,.55,.38,44,.56,.32,.35),
]


def generate(seed, panel):
    k,l,n,sites,rho,rate,siblings,contrast,skew,qs,burst,prior,minor = PANELS[panel]
    rng = np.random.default_rng([seed, panel])
    freq = rng.uniform(.12,.50,l)
    freq = np.where(rng.random(l)<.5, freq, 1-freq)
    h = rng.binomial(1,freq,(k,2,l))
    for j in range(0,2*siblings,2):
        inherit = rng.random((2,l)) < .5
        h[j+1] = np.where(inherit,h[j],h[j+1])
    geno = h.mean(1)
    het = np.clip(rng.normal(.48,.069,l),.28,.68)
    expressed = np.where(geno==.5,het,geno)
    abundance = np.linspace(1-skew,1+skew,k)
    rng.shuffle(abundance)
    ambient = np.average(expressed, axis=0, weights=abundance)
    expression = np.clip(rng.lognormal(0,.46,l),.35,2.1)
    marker = rng.choice([-1,1],l)
    def capture(x,y,depth,background,dependence,share):
        m = len(x)
        phenotype = rng.choice([-1,1],(m,1))
        load = np.clip(rng.lognormal(-.03,.24,(m,1)),.48,1.6)
        prob = expression*(1+contrast*phenotype*marker)*load*(depth/expression.sum())
        i,j = np.nonzero(rng.random((m,l)) < prob)
        d = 1 + rng.binomial(3,.44 if dependence else .21,len(i))
        f = np.where(x==y,1.,rng.choice([share,1-share],m))[i]
        p = f*expressed[x[i],j]+(1-f)*expressed[y[i],j]
        p = .009 + .982*((1-background)*p+background*ambient[j])
        a = rng.binomial(d,p)
        if dependence:
            a = np.where(rng.random(len(i))<dependence, d*rng.binomial(1,p), a)
        alt = np.zeros((m,l),np.uint8)
        ref = np.zeros_like(alt)
        alt[i,j],ref[i,j] = a,d-a
        return alt,ref
    def pairs(m):
        x = rng.integers(k,size=m)
        y = rng.integers(k-1,size=m)
        return x,y+(y>=x)
    sx = np.repeat(np.arange(k), np.rint(n*abundance).astype(int))
    x,y = pairs(round(len(sx)*rate/(1-rate)))
    shuffle = rng.permutation(len(sx)+len(x))
    ax,ay = np.r_[sx,x][shuffle],np.r_[sx,y][shuffle]
    alt,ref = capture(ax,ay,sites,rho,0,.5)
    m = 3200
    # Independent enrichment and lane-specific ambient contamination.
    qx,qy = pairs(m)
    single = rng.permutation(m)[round(m*prior):]
    qy[single] = qx[single]
    qa,qr = capture(qx,qy,qs,rho+.04,burst,minor)
    info = dict(k=k, freq=freq, het=het, ambient=ambient, rho=rho, rate=rate)
    return (dict(alt=alt,ref=ref,**info),
            dict(alt=qa,ref=qr,burst=burst,minor=minor,prior=prior,**info),
            (geno,ax,ay,qx,qy))
