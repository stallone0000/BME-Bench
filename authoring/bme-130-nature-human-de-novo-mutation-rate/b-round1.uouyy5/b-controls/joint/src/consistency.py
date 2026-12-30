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
def measure(p,mean,dist,best):
    t,n=p.valid.shape

    def mass(d,q):
        return .01/64+.99*(d<=2)*q**np.minimum(d,3)/(1+2*q+2*q*q)
    w=mass(dist,p.decay[:,:,None,None,None,:,None,None])
    dr=p.dropout[:,:,None,None,None,:]
    both=(1-dr)*(w[...,0,0]*w[...,1,1]+w[...,0,1]*w[...,1,0])+dr*(w[...,0,0]*w[...,0,1]+w[...,1,0]*w[...,1,1])
    both[...,1]=np.where(p.calls[:,:,None,None,None,1,0]>0,both[...,1],1)
    child=mass(abs(mean[:,None]- (p.desc//p.unit[:,None])[:,:,None,None,None]),.04)
    child=child[...,1]+p.link[:,:,None,None]*(child[...,0]-child[...,1])
    prior=np.column_stack([1-p.risk,np.outer(p.risk*p.father,[.06,.14,.3,.3,.14,.06]),np.outer(p.risk*(1-p.father),[.06,.14,.3,.3,.14,.06])])
    return (both.prod(-1)*np.where(p.desc[:,:,None,None]>0,child,1)[...,None]*prior[:,None,None,:,None]).transpose(0,1,2,4,3)
