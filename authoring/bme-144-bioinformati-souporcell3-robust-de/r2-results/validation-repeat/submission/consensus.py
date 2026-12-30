"""Rolling inference with latent expression states and diploid uncertainty."""
from itertools import permutations
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import logsumexp, softmax


def inherited_anchor(count, total, freq, het, ambient, rho):
    """Infer one count source for the overlap, leaving new loci at their prior."""
    w = count.shape[1] // 2
    f = np.clip(freq, 1e-8, 1-1e-8)
    base = np.log(np.stack(((1-f)**2, 2*f*(1-f), f**2), axis=1))
    alt = count[:, :w, None]
    ref = total[:, :w, None] - alt

    def joint(heterozygote, background):
        expression = np.column_stack((np.zeros(w), heterozygote, np.ones(w)))
        p = .009 + .982*((1-background)*expression + background*ambient[:w, None])
        # Temper the effective counts to allow for uncertain donor assignments.
        return base[:w] + .83*(alt*np.log(p) + ref*np.log1p(-p))

    # Only discovery has a fixed expression state. Later transfers pool both
    # states. Compare genotype-marginal evidence over the whole shared block.
    discovery = joint(het[:w], rho)
    readout = joint(np.full(w, .5), rho + .04)
    anchor = np.broadcast_to(base, count.shape + (3,)).copy()
    anchor[:, :w] = max((readout, discovery), key=lambda x: logsumexp(x, axis=-1).sum())
    return anchor


def resolve(count, total, alt, ref, k, freq, het, ambient, rho, rate, burst, minor, prior):
    m, l = alt.shape
    row, col = np.nonzero(alt+ref)
    depth = np.repeat(np.arange(1,5), np.arange(2,6))
    a = np.concatenate([np.arange(i+1) for i in range(1,5)])
    r = depth-a
    d = (alt+ref)[row,col].astype(int)
    code = 14*col + d*(d+1)//2-1 + alt[row,col]
    features = csr_matrix((np.ones(len(row), 'f'), (row,code)), shape=(m,l*14))

    anchor = inherited_anchor(count, total, freq, het, ambient, rho)
    post = softmax(anchor,axis=-1).astype('f')
    b = rho+.04
    h = np.stack((het,1-het))
    expr = np.stack((0*h,h,1+0*h),axis=-1)
    p = .009+.982*((1-b)*expr+b*ambient[None,:,None])

    def kernel(q):
        # Shape (locus, category, ...genotypes). Binomial coefficient cancels.
        x = q[:,None]
        shape = (1,14)+(1,)*(q.ndim-1)
        i,j = a.reshape(shape),r.reshape(shape)
        return ((1-burst)*x**i*(1-x)**j+burst*((j==0)*x+(i==0)*(1-x))).astype('f')

    likelihood = np.stack([kernel(q).reshape(-1,3) for q in p])
    loglike = np.log(likelihood)
    offsets = features.indptr[:-1]
    cells = np.arange(m)
    chosen = np.zeros(m, int)
    message = np.zeros((len(row),3),'f')

    def exclude():
        z = post[chosen[row],col]*np.exp(-message)
        return z/z.sum(1,keepdims=True)

    def single_scores(cavity):
        scores = np.empty((m,2,k))
        for t in range(2):
            pred = np.einsum('lcg,klg->lck',likelihood[t].reshape(l,14,3),post)
            scores[:,t] = features @ np.log(pred.reshape(-1,k))
            own = np.einsum('ig,ig->i',cavity,likelihood[t,code])
            scores[cells,t,chosen] = np.bincount(row,np.log(own),minlength=m)
        return scores.reshape(m,-1)

    def update(weights, major_mass=None):
        nonlocal chosen, message, post
        weights = weights.reshape(m,2,k)
        mass = weights.sum(1)
        if major_mass is not None:
            mass += major_mass.sum(1)
        chosen = mass.argmax(1)
        # Only use a droplet's leading donor for panel adaptation.
        state = weights[cells,:,chosen].astype('f')
        message = sum(state[row,t,None]*loglike[t,code] for t in range(2))
        if major_mass is not None:
            # Doublets also inform the major donor's genotype. Approximate
            # the unknown minor contribution by its population mean here.
            background = .009 + .982*((1-b)*freq + b*ambient)
            state = major_mass[cells,:,chosen].astype('f')
            for t in range(2):
                mixed = (1-minor)*p[t] + minor*background[:,None]
                message += state[row,t,None]*np.log(kernel(mixed).reshape(-1,3)[code])
        index = chosen[row]*l+col
        evidence = np.stack([np.bincount(index,x,minlength=l*k).reshape(k,l)
                             for x in message.T],axis=-1)
        post = softmax(anchor+evidence,axis=-1).astype('f')

    for temp in (1.25,1.,1.):
        update(.80*softmax(single_scores(exclude())/temp,axis=1))

    i,j = np.triu_indices(k,1)
    n = len(i)
    kernels = [[kernel((1-minor)*x[:,:,None] + minor*y[:,None,:]).reshape(l,14*3,3)
                for y in p] for x in p]

    def classify():
        # Conditional on the major contributor, integrate over both possible
        # expression states and all genotypes of each minor partner.
        cavity = exclude()
        single = single_scores(cavity)
        pair = np.zeros((m,2,k,2,k))
        best = single.max(1)
        genotype = np.ascontiguousarray(post.transpose(1,2,0))
        for t in range(2):
            matrices = [(q @ genotype).reshape(-1,3,k) for q in kernels[t]]
            table = np.concatenate(matrices,axis=2)
            rr,major = np.nonzero(single[:,t*k:(t+1)*k] >= best[:,None]-10)
            for start in range(0,len(rr),128):
                rows = rr[start:start+128]
                dom = major[start:start+128]
                feat = features[rows]
                ix = np.repeat(np.arange(len(rows)), np.diff(feat.indptr))
                obs = offsets[rows[ix]]+np.arange(len(ix))-feat.indptr[ix]
                leading = dom[ix]
                q = post[leading,col[obs]]
                same = leading == chosen[row[obs]]
                q[same] = cavity[obs[same]]
                pred = np.einsum('ig,igk->ik',q,table[code[obs]])
                ll = np.add.reduceat(np.log(pred),feat.indptr[:-1],axis=0)
                pair[rows,t,dom] = np.exp(ll.astype(float)-best[rows,None]).reshape(-1,2,k)
        for donor in range(k):
            pair[:,:,donor,:,donor] = 0
        return np.exp(single-best[:,None]), pair.reshape(m,2*k,2*k)

    def link(single, pair, odds, condition=False):
        # Assignment weights integrate a shared event across the two libraries.
        # Swapping the ordered state/donor axes makes the second view comparable.
        scale = np.sqrt(odds / (2*(k-1)))
        u = np.column_stack((single, pair.reshape(m,-1)*scale))
        u = u.reshape(-1,10,u.shape[-1])
        left = u[:,:5]
        right = u[:,5:].copy()
        right[:,:,2*k:] = right[:,:,2*k:].reshape(-1,5,2*k,2*k).swapaxes(2,3).reshape(len(u),5,-1)
        same = left[:,:,:2*k] @ right[:,:,:2*k].swapaxes(1,2)
        mixed = left[:,:,2*k:] @ right[:,:,2*k:].swapaxes(1,2)
        perms = np.array(list(permutations(range(5))))
        index = (slice(None),np.arange(5),perms)

        def match(multiplier):
            compat = np.maximum(same + multiplier*mixed, 1e-250)
            scores = np.log(compat)[index].sum(2)
            return compat, softmax(scores,axis=1)

        compat, weight = match(1.)
        if condition:
            # Condition approximately on the known number of physical
            # doublets. The log-odds derivative of its posterior mean is
            # its variance, including covariance from competing matchings.
            conditional = (mixed/compat)[index]
            mean = conditional.sum(2)
            variance = (conditional*(1.-conditional)).sum(2)
            expected = (weight*mean).sum(1,keepdims=True)
            slope = (weight*(variance+(mean-expected)**2)).sum()
            gap = round(m/2*prior)-expected.sum()
            # Temper for genotype uncertainty and screened hypotheses.
            multiplier = np.exp(.2*np.clip(gap/max(slope,1.),-1.,1.))
            compat, weight = match(multiplier)
            left[:,:,2*k:] *= np.sqrt(multiplier)
            right[:,:,2*k:] *= np.sqrt(multiplier)
        # Marginalize the one-to-one correspondence.
        edge = (weight @ np.eye(5)[perms].reshape(120,25)).reshape(-1,5,5)
        factor = edge/compat
        a = left * (factor @ right)
        b2 = right * (factor.swapaxes(1,2) @ left)
        b2[:,:,2*k:] = b2[:,:,2*k:].reshape(-1,5,2*k,2*k).swapaxes(2,3).reshape(len(u),5,-1)
        joint = np.concatenate((a,b2),axis=1).reshape(m,-1)
        joint /= np.maximum(joint.sum(1,keepdims=True), 1e-250)
        return joint[:,:2*k],joint[:,2*k:].reshape(m,2,k,2,k)

    odds = prior/(1-prior)
    sing,pairs = link(*classify(), odds)
    update(sing, pairs.sum((3,4)))
    sing,pairs = link(*classify(), np.sqrt(odds*.28/.72), condition=True)
    oriented = pairs.sum((1,3))
    both = oriented[:,i,j]+oriented[:,j,i]
    prob = np.column_stack((sing.reshape(m,2,k).sum(1),both))
    prob = (prob+1e-7)/(prob.sum(1,keepdims=True)+prob.shape[1]*1e-7)
    return np.clip(post[:,:,1].astype(float)*.5+post[:,:,2],0,1),prob
