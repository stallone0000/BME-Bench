import numpy as np
from threadpoolctl import threadpool_limits
from scipy.fft import rfft
from scipy.linalg import eigh, cho_factor, cho_solve
from scipy.special import softmax
_single = threadpool_limits(limits=1, user_api="blas")

def whiten(x, rest, bank, gap):
    # Undo the reference null space and whiten each Fourier bin jointly
    # across leads. Pool neighboring bins to stabilize the noise estimate.
    l = x.shape[1]
    h = np.linalg.qr(np.eye(8)[:,:7]-1/8)[0]
    def spectrum(z):
        return rfft(z @ h, n=l, axis=1, norm="ortho").transpose(1,2,0)
    noise = spectrum(rest)
    cov = (noise @ noise.conj().swapaxes(1,2)).real/len(rest)
    cov[1:-1] = (.2*cov[:-2]+.6*cov[1:-1]+.2*cov[2:])
    cov[0] = cov[1]
    v,u = np.linalg.eigh(cov)
    w = u.swapaxes(1,2)/np.sqrt(v[:,:,None]+.025)
    w[0] = 0
    w[1:(l+1)//2] *= np.sqrt(2)
    w[int(l*.15):] = 0
    def flat(s):
        return np.ascontiguousarray((w[:int(l*.15)]@s[:int(l*.15)]).transpose(2,0,1)).view(float).reshape(s.shape[2],-1)
    s = spectrum(bank)
    shift = np.exp(-2j*np.pi*np.arange(len(s))*gap/l)
    return flat(s),flat(s*shift[:,None,None]),flat(spectrum(x))

def groups(atlas,labels):
    for y in (0,1):
        z = atlas[labels==y]
        # Segment the clean trial manifold in a low-dimensional score space.
        data = z[:,40::3].reshape(len(z),-1)
        data = data-data.mean(0)
        v,u = eigh(data@data.T,subset_by_index=[max(0,len(z)-6),len(z)-1])
        coords = u*np.sqrt(np.maximum(v,0))
        center = coords[np.argmax(coords[:,-1])][None]
        for _ in range(min(4,len(z)-1)):
            d = np.sum((coords[:,None]-center)**2,axis=2).min(1)
            center = np.vstack((center,coords[d.argmax()]))
        for _ in range(18):
            idx = np.sum((coords[:,None]-center)**2,axis=2).argmin(1)
            center = np.stack([coords[idx==k].mean(0) for k in np.unique(idx)])
        for k in np.unique(idx):
            ids = np.flatnonzero(idx==k)
            part = z[ids].reshape(len(ids),-1)
            mu = part.mean(0)
            res = (part-mu)/np.sqrt(len(ids))
            _,u = eigh(res@res.T,subset_by_index=[max(len(ids)-14,0),len(ids)-1])
            yield y,len(ids)/len(labels),np.vstack((mu,u.T@res))

def estimate(x, gap, rest, atlas, labels):
    parts = list(groups(atlas,labels))
    bank = np.vstack([b for _,_,b in parts])
    left,right,data = whiten(x,rest,bank.reshape(-1,200,8),gap)
    # Estimate paired response suppression after matching the null spectrum.
    means = np.cumsum([0]+[len(b) for _,_,b in parts])[:-1]
    prior = np.array([p for _,p,_ in parts])
    design = np.stack([prior@d[means] for d in (left,right)])
    scale = np.linalg.solve(design@design.T+.01*np.eye(2),design@data.mean(0)).clip(.45,1.75)
    joint = np.vstack((left*scale[0],right*scale[1]))
    gram = joint@joint.T
    dot = joint@data.T
    # Each component has a mean row, followed by random effect rows.
    # Integrate out both events' random effects simultaneously.
    bounds = np.cumsum([0]+[len(b) for _,_,b in parts])
    scores, coefs, kinds = [], [], []
    for i,(a,pa,_) in enumerate(parts):
        for j,(b,pb,_) in enumerate(parts):
            ia = np.arange(bounds[i]+1,bounds[i+1])
            ib = np.arange(bounds[j]+1,bounds[j+1])
            mean = [bounds[i],bounds[j]+len(bank)]
            ids = np.r_[ia,ib+len(bank)]
            cross = gram[np.ix_(ids,mean)].sum(1,keepdims=True)
            rhs = dot[ids]-cross
            chol = cho_factor(np.eye(len(ids))+gram[np.ix_(ids,ids)])
            fit = cho_solve(chol,rhs)
            ll = dot[mean].sum(0)-.5*gram[np.ix_(mean,mean)].sum()
            ll += .5*np.sum(rhs*fit,0)-np.log(np.diag(chol[0])).sum()
            scores.append(ll+np.log(pa*pb))
            coefs.append((mean,ia,ib,fit))
            kinds.append([a,b])
    scores = np.stack(scores)
    prob = softmax(scores*.88,axis=0).T@np.array(kinds)
    weights = softmax(scores*1.3,axis=0)
    pred = np.zeros((2,len(bank),len(x)))
    for weight,(mean,ia,ib,fit) in zip(weights,coefs):
        pred[0,mean[0]] += weight
        pred[1,mean[1]-len(bank)] += weight
        pred[0,ia] += weight*fit[:len(ia)]
        pred[1,ib] += weight*fit[len(ia):]
    signal = (pred.transpose(2,0,1)@bank).reshape(len(x),2,200,8)
    signal *= scale[None,:,None,None]
    return signal, (prob, atlas, labels)

def separate(x,gap,rest,atlas,labels):
    atlas = align(x,gap,atlas)
    # Refine the lead field with unlabelled repetitions. Estimate spatial
    # transfer on the actual overlap, not on contaminated single epochs.
    signal, state = estimate(x,gap,rest,atlas,labels)
    composite = np.zeros_like(x)
    composite[:,:200] += signal[:,0]
    composite[:,gap:] += signal[:,1]
    def rows(z):
        c = z-z.mean(1,keepdims=True)
        return np.concatenate([c,4*np.diff(c,axis=1)],axis=1).reshape(-1,8)
    pred = rows(composite)
    delta = rows(x-composite)
    g = pred.T@pred
    update = np.linalg.solve(g+np.trace(g)*.006*np.eye(8),pred.T@delta)
    adapted = atlas + atlas@update
    adapted -= adapted.mean(2,keepdims=True)
    return estimate(x,gap,rest,adapted,labels)
def align(x,gap,atlas):
    # Initial spatial mapping from the paired grand average.
    d = np.zeros((2,x.shape[1],8))
    d[0,:200] = d[1,gap:] = atlas.mean(0)
    mean = x.mean(0)
    scale = np.linalg.lstsq(d.reshape(2,-1).T,mean.ravel(),rcond=None)[0]
    ref = (scale@d.reshape(2,-1)).reshape(-1,8)
    g = ref.T@ref
    delta = np.linalg.solve(g+.018*np.trace(g)*np.eye(8),ref.T@(mean-ref))
    z = atlas + atlas@delta
    return z-z.mean(2,keepdims=True)
