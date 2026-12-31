"""Synthetic charting cohorts. No clinical records."""
import numpy as np

# acute mix, persistence, noise, loss, copy, drift, breakthrough exposures
SITES = [
    ([5,2,1], .59, .29, .12, .33, .31, .09),
    ([1,5,3], .70, .28, .14, .47, .12, .08),
    ([3,1,6], .64, .31, .10, .26, .35, .10),
    ([5,4,1], .55, .34, .15, .22, .25, .12),
    ([1,4,5], .71, .27, .21, .51, .20, .09),
    ([5,1,4], .65, .30, .16, .33, .46, .15),
    ([2,2,1], .49, .32, .19, .17, .43, .11),
    ([1,1,2], .73, .28, .13, .52, .39, .12),
    ([1,2,1], .57, .33, .12, .44, .24, .17),
    ([3,4,3], .68, .30, .16, .39, .32, .13),
    ([4,3,3], .54, .30, .22, .29, .38, .16),
    ([3,3,4], .66, .31, .18, .31, .28, .14),
]


def cohort(seed, site, n=5120, t=9):
    rng = np.random.default_rng([seed,site])
    mix, persist, sd, drop, copy, drift, spikes = SITES[site]
    tier = rng.integers(3, size=n)
    gaps = rng.integers(16, 61, (n,t))
    day = gaps.cumsum(1)
    rate = (.24+.21*tier[:,None])*rng.uniform(.6,1.4,(n,3))
    onset = rng.exponential(size=(n,1,3)) < day[:,:,None]*rate[:,None,:]/365
    first = 1+(~onset).sum(1)

    # Transient multisystem stress with uneven admission intensity.
    mix = np.array(mix)/sum(mix)
    load = np.clip(.36+.14*np.sin(np.linspace(0,5,t)+site),.21,.55)
    draw = rng.choice(3, (n,t), p=mix)+1
    draw[rng.random((n,t))>load] = 0
    for j in range(1,t):
        retain = rng.random(n) < persist**(gaps[:,j]/38)
        draw[retain,j] = draw[retain,j-1]
    signature = np.array([[0,0,0,0],[1,.95,-.48,.32],[-.54,.97,1,-.18],[.96,-.51,1,.13]])
    signature[1:] += rng.normal(0,.035,(3,4))
    stress = signature[draw]
    lab = stress.copy()
    lab[:,:,:3] += onset
    # Uneven assay lots, control replicates with occasional contamination.
    lot = (day+rng.integers(0,140,(n,1)))//22
    lot = 8*lot + rng.integers(0,8,(n,1))
    shifts = rng.normal(0,drift,(lot.max()+1,4))
    L = len(shifts)
    gain = rng.uniform(.72,1.3,(L,4))
    matrix = rng.normal(0,.115,(L,4,4)).clip(-.23,.23)
    matrix[:,np.arange(4),np.arange(4)] = gain
    reference = rng.uniform(-1,2.3,(L,48,4))
    qc = shifts[:,None,:]+reference@matrix+rng.normal(0,.105,reference.shape)
    qc += (rng.random(qc.shape)<.08)*rng.normal(0,1.9,qc.shape)
    noise = np.array([sd]*3+[.47])
    lab = shifts[lot]+np.einsum('nti,ntij->ntj',lab,matrix[lot])
    lab += rng.normal(size=lab.shape)*noise
    lab += (rng.random(lab.shape)<.025)*rng.normal(0,1.25,lab.shape)
    lab[rng.random(lab.shape)<drop] = np.nan

    # Chronic and acute coding overlap. Independent billing carry-forward.
    sens = rng.uniform(.66,.82,3)
    fp = rng.uniform(.025,.07,3)
    coding = np.where(onset,sens,np.where(stress[:,:,:3]>.6,sens-.07,fp))
    claim = (rng.random(coding.shape)<coding).astype(int)
    for j in range(1,t):
        echo = rng.random((n,3))<copy
        claim[:,j][echo] = claim[:,j-1][echo]
    # Brief loss of entire analyzer panels on some encounters.
    lab[rng.random((n,t))<spikes] = np.nan
    return dict(day=day,tier=tier,annual=rate,lab=lab,lot=lot,qc=qc,reference=reference,claim=claim,
                sigma=noise,signature=signature,burden=load[:,None]*mix,
                persist=np.array(persist),copy=np.array(copy),sens=sens,fp=fp),first
