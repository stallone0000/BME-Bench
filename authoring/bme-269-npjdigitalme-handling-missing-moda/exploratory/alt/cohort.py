"""Private paired acquisition experiments. Time in months."""
import numpy as np
from scipy.special import expit

# CT and slide coverage, clinical sparsity, batch amplitude, spike rate,
# case mix, event intensity, follow-up attrition, phase
SITES = [
    (.97,.34,.19,.80,.063, .00,.94,.35,0),  # archival
    (.56,.29,.22,.94,.056, .35,1.1,.40,1),  # external planning
    (.89,.13,.17,.92,.066,-.22,.86,.47,2),  # limited tissue
    (.79,.71,.25,.85,.078, .08,1.2,.33,3),  # digital referral
    (.94,.46,.33,.86,.059, .18,.88,.50,4),  # thin charts
    (.81,.45,.18,1.20,.061,-.14,1.1,.37,5), # reconstruction change
    (.71,.64,.21,1.08,.072,.33,1.0,.51,6),   # staining change
    (.62,.51,.26,.87,.064,-.24,.87,.32,7),   # mixed referrals
    (.93,.28,.20,.95,.085, .24,1.2,.44,8),   # focal extraction failure
    (.84,.57,.23,.98,.066,-.18,.95,.60,9),   # truncated follow-up
    (.75,.39,.27,1.11,.060,.40,1.1,.49,10),  # advanced case mix
    (.87,.68,.16,.95,.078,-.32,.81,.42,11),  # early case mix
]
H = np.array([12., 36., 60.])
N, Q, P = 1024, 1536, 512


def cohort(seed, site, net):
    ct, slide, sparse, amp, spikes, shift, rate, loss, phase = SITES[site]
    rng = np.random.default_rng([seed, site])
    normal = rng.standard_normal
    n = P + N + Q
    epoch = np.concatenate([rng.random(k) for k in (P, N, Q)])
    # Patient factors: thoracic burden, proliferative phenotype, frailty.
    burden, grade, frail = normal((3,n))
    burden += shift + .17*np.sin(6*epoch+phase)
    grade = .33*burden + .94*grade
    frail += .18*burden
    drive = np.stack([.76*frail+.36*burden, burden+.18*grade, grade], 1)
    second = np.stack([burden, grade, frail], 1)
    factors = np.stack([drive, second, normal((n,3)), normal((n,3))], 2)
    # Correlated clinical severity indices, CT texture and histology channels.
    loading = normal((3,4,16))
    loading[:,0] = rng.uniform(.34,.79,(3,16))
    loading[:,1:] *= .79 / np.linalg.norm(loading[:,1:],axis=1,keepdims=True)
    ref = np.einsum('nmk,mkd->nmd', factors, loading) + .033*normal((n,3,16))
    # Protocol and specimen-dependent nuisance, nonstationary case acquisition.
    state = normal((n,3,2))
    state[:,:,0] += np.sin(9*epoch[:,None]+np.arange(3)+phase)
    state[:,:,1] += 1.35*(epoch[:,None] > .62)-.55
    state[P:] *= (1 + .48*(epoch[P:,None,None] < .35))
    state[:,phase%3] *= 1.35
    mix = normal((3,2,16)) * amp*.41
    local = ref + np.einsum('nmk,mkd->nmd', state, mix)
    local += normal((3,16))*.28 + .047*normal(ref.shape)
    failure = rng.random(ref.shape) < spikes*(.75+.65*(epoch[:,None,None]>.57))
    local += failure * rng.choice([-1,1], ref.shape) * rng.uniform(1.4,5.8,ref.shape)
    # Structural missingness and within-stream attrition. QC pairs are complete.
    missing = rng.random(ref.shape) < np.array([sparse,.06,.10])[None,:,None]
    missing[:,0,:2] = False
    missing[:,0,-3:] |= rng.random((n,3)) < expit(.72*frail[:,None]-.25)
    for m, p in [(1,ct),(2,slide)]:
        prop = expit(np.log(p/(1-p)) - .54*burden + .39*np.cos(7*epoch+phase+m))
        missing[:,m] |= (rng.random(n)>prop)[:,None]
    mask = missing[P:]
    x, clean = local[P:].copy(), ref[P:].copy()
    x[mask] = clean[mask] = np.nan
    score = net.scores(clean[:N])
    # Continuous event times, independent censoring conditional on baseline,
    # administrative stop at 72 months and grouped recording.
    slope = .82 + .26*rng.random()
    event = 48*(rng.exponential(size=N)/rate/np.exp(slope*score))**(1/(1+.25*np.sin(phase)))
    censor = np.minimum(72., 4+rng.exponential(40/loss,size=N))
    labels = np.column_stack([event <= censor, np.ceil(np.minimum(event,censor))])
    return (ref[:P],local[:P],x,labels), clean
