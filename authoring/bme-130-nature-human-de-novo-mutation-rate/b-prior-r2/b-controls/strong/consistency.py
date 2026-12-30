import numpy as np


def eval_assignment(expected, observed):
    """Pure repeat lengths in copies. Preserve both diploid assignments."""
    def get_dist(seq1, seq2):
        return abs(seq1 - seq2)

    dist_00 = get_dist(expected[0], observed[0])
    dist_11 = get_dist(expected[1], observed[1])
    dist_curr = dist_00 + dist_11

    dist_01 = get_dist(expected[0], observed[1])
    dist_10 = get_dist(expected[1], observed[0])
    dist_swap = dist_01 + dist_10
    return np.stack((dist_00, dist_01, dist_10, dist_11), axis=-1).reshape(
        dist_curr.shape + (2, 2)), np.minimum(dist_curr, dist_swap)


def residuals(raw):
    """All parental index pairs, independent of grandparental orientation."""
    delta = np.array([-4,-2,-1,1,2,4])
    steps = np.zeros((13,2), dtype=int)
    steps[1:7,0] = steps[7:,1] = delta
    copies = raw.parents // raw.unit[:,None,None]
    pair = np.stack([copies[:,[0,1],[i,j]] for i in range(2) for j in range(2)], 1)
    means = pair[:,:,None,:] + steps
    bias = np.array([[-1,0],[0,0],[1,0]])
    expected = (
        means[:,None,:,:,None,None,:] + bias[None,None,None,None,:,:,None])
    observed = (raw.calls // raw.unit[:,None,None,None])[:,:,None,None,None,:,:]
    distances, best = eval_assignment(expected.transpose(6,0,1,2,3,4,5).astype(np.int16),
                                      observed.transpose(6,0,1,2,3,4,5).astype(np.int16))
    return means, distances, best


# EDIT BELOW
def measure(p,means,distances,best):
    t,n=p.valid.shape
    q=p.decay[:,:,None,None,None,:,None,None]
    z=.01/64+.99*(distances<=2)*q**distances/(1+2*q+2*q*q)
    loss=p.dropout[:,:,None,None,None,:]
    l=((1-loss)*(z[...,0,0]*z[...,1,1]+z[...,0,1]*z[...,1,0])
       +loss*z.prod(-1).sum(-1))*.5
    l[...,1]=np.where(p.calls[:,:,1,0,None,None,None]>0,l[...,1],1)
    bias=np.stack([p.slip/2,1-p.slip,p.slip/2],1)
    like=(l.prod(-1)*bias[:,None,None,None,:]).sum(-1)
    prob=.025+.875*(means[:,None]==(p.probe//p.unit[:,None])[:,:,None,None,None]).mean(-1)
    like*=prob**p.support[:,:,None,None]*(1-prob)**(p.reads-p.support)[:,:,None,None]
    prior=np.empty((t,13))
    prior[:,0]=1-p.risk
    for a,r in enumerate((p.father,1-p.father)):
        prior[:,1+6*a:7+6*a]=(p.risk*r)[:,None]*[.06,.14,.3,.3,.14,.06]
    ix=np.arange(4)[None,:] >> (p.candidate<=6)[:,None].astype(int) & 1
    rate=(p.mosaic*p.fraction)[:,None]*np.where(ix,1-p.allele[:,None],p.allele[:,None])
    weights=(1-rate[:,:,None])*prior[:,None]+rate[:,:,None]*np.eye(13)[p.candidate,None]
    like*=weights[:,None]
    # Smooth the two independent offspring meioses using local linkage.
    w=p.link[:,p.tracked].copy()
    left=np.zeros_like(w)
    for i in range(t):
        a=.5 if not i else p.relay[i]+(1-2*p.relay[i])*left[i-1]
        left[i]=a*w[i]/(a*w[i]+(1-a)*(1-w[i]))
    future=.5
    for i in range(t-1,-1,-1):
        a=left[i]
        left[i]=a*future/(a*future+(1-a)*(1-future))
        a=w[i]*future/(w[i]*future+(1-w[i])*(1-future))
        future=p.relay[i]+(1-2*p.relay[i])*a
    observed=p.desc[:,p.tracked]//p.unit[:,None]
    def density(v):
        delta=abs(observed[:,:,None,None,None]-v[:,None])
        return .01/64+.99*.04**delta*(delta<=2)/(1+2*.04+2*.04**2)
    sign=np.sign(means-means[:,:,:1])
    recur=(sign!=0)[:,None]*p.recur[:,None,None,None,None]
    likelihood=(1-recur)*density(means)+recur*(.82*density(means+sign)+.18*density(means-sign))
    likelihood=(likelihood*np.stack([left,1-left],-1)[:,:,None,None]).sum(-1)
    like[:,p.tracked]*=np.where(observed[:,:,None,None]>0,likelihood,1)
    return like,left
