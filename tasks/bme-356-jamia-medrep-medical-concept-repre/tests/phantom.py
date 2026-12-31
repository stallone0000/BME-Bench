"""Matched clinical catalogs and independent two-day inpatient cohorts."""
import numpy as np

# name, description noise, site drift, pathway width, reassessment jumps,
# edge retention, admissions per pathway, treatment shift, cohort tilt
CASES = [
    ('admission_mix', .83,.14,1.35,.18,.73,240,.45,.9),
    ('order_set_change', .78,.18,1.6,.13,.73,260,1.05,.35),
    ('lab_instability', .80,.15,1.2,.41,.75,280,.4,.4),
    ('thinned_ontology', .76,.14,1.45,.17,.42,320,.55,.55),
    ('specialty_transfer', .74,.32,1.45,.19,.75,230,.42,.65),
    ('terse_descriptions', .97,.13,1.05,.14,.83,320,.45,.32),
    ('small_ward', .75,.13,1.55,.14,.8,130,.46,.65),
    ('multimorbidity', .74,.15,2.15,.19,.69,340,.45,.5),
    ('formulary_gap', .84,.18,1.3,.22,.64,310,.8,.55),
    ('assay_migration', .87,.23,1.25,.26,.77,270,.58,.34),
    ('low_acuity', .8,.14,1.6,.14,.8,230,.35,1.1),
    ('coding_transition', .89,.2,1.45,.12,.66,270,.48,.4),
]


def sample(seed, case, panels=12):
    name, noise, drift, width, jump, retain, count, shift, tilt = CASES[case]
    rng = np.random.default_rng([seed, case])
    draw = rng.standard_normal
    f, h = 4*panels, 24
    family = np.arange(f)
    row = family[:, None]
    # Within each specialty, subtype and procedure identifiers are unordered.
    # Drug strength and measured value follow ascending ranks in the reference.
    ranks = np.tile(np.arange(10), (f, 1))
    for i in family:
        if i % 4 in (0, 3):
            rng.shuffle(ranks[i])
    inverse = ranks.argsort(1)
    severity = (ranks[..., None]-4.5)/3
    center = .58*draw((f,1,h)) + .34*draw((panels,1,h)).repeat(4,0)
    variants = .46*draw((f,10,h)) + .29*severity*draw((f,1,h))
    text = center + variants
    perm = np.array([rng.permutation(10) for _ in family])
    pins = np.full_like(perm, -1)
    for i in family:
        chosen = rng.choice(10, 2, replace=False)
        pins[i,chosen] = perm[i,chosen]
    out = dict(pins=pins)

    # Shared taxonomy, close strength/assay variants and cross-panel mappings.
    edges = set()
    for i in family:
        for k in range(10):
            j = i*10 + inverse[i,k]
            if k:
                parent = k-1 if i%4 in (1,2) else rng.integers(k)
                edges.add((j,i*10 + inverse[i,parent]))
            if rng.random() < .73:
                other = (i+4*rng.integers(1,panels)) % f
                edges.add((j,other*10+inverse[other,np.clip(k+rng.integers(-2,3),0,9)]))
    pairs = np.array(sorted(edges))
    prevalence = draw((panels,10))*.48
    pathways = draw((panels,4,10,10))*.82
    for external, key in enumerate(('ref', 'ext')):
        order = perm if external else np.tile(np.arange(10),(f,1))
        flat = (row*10+order).ravel()
        # Different encoders, specialty language and template collisions.
        x = text + noise*.92*draw(text.shape)
        if external:
            x += drift * draw((4,1,h))[family%4]
            for d in range(4):
                x[d::4] += drift * text[d::4] @ draw((h,h))/np.sqrt(h)
            x = x @ np.linalg.qr(draw((h,h)))[0]
        out[key+'_x'] = x.reshape(-1,h)[flat].astype('f')
        a = np.zeros((10*f,10*f), dtype='f')
        keep = pairs[rng.random(len(pairs)) < retain*.8]
        a[tuple(keep.T)] = 1
        for i in family:
            u,v = rng.integers(10,size=(2,2))
            a[10*i+u,10*i+v] = 1
        np.fill_diagonal(a,0)
        out[key+'_adj'] = np.maximum(a,a.T)[np.ix_(flat,flat)]
        # Admissions follow syndrome-specific care pathways with site-dependent
        # case mix, prescription policy and repeat laboratory measurement.
        visits = []
        for b in range(panels):
            n = int(.34*count*rng.uniform(.7,1.3))
            grid = np.arange(10)
            logp = prevalence[b]+tilt*(grid-4.5)/3*rng.choice([-1,1])
            stage = rng.choice(10,n,p=np.exp(logp)/np.exp(logp).sum())
            indices = np.empty((n,2,4),int)
            for d in range(4):
                offset = shift*draw(1) if d==1 else 0.
                w = width * [1.,.92,.86,1.12][d]
                prob = np.exp(pathways[b,d] + .55*draw((10,10)) - .5*((grid-grid[:,None]-offset)/w)**2)
                cdf = prob.cumsum(1)/prob.sum(1,keepdims=True)
                pick = lambda: (rng.random((n,1)) > cdf[stage]).sum(1)
                first, second = pick(), pick()
                if d == 2:
                    follow = np.clip(first+rng.choice([-1,0,1],n,p=[.32,.41,.27]),0,9)
                    second = np.where(rng.random(n)<jump+.43,second,follow)
                else:
                    second = np.where(rng.random(n)<[.93,.66,0,.46][d],first,second)
                i = 4*b+d
                indices[:,:,d] = i*10 + inverse[i,np.stack([first,second],axis=1)]
            visits.append(indices)
        out[key+'_visits'] = flat.argsort()[np.concatenate(visits)]
    return out, perm
