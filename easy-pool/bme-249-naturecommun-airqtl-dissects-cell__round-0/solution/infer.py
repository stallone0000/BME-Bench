def infer(gram,cross,energy,df):
    import numpy as np
    from scipy.special import logsumexp
    m,q = cross.shape
    p = q//2
    # Quadrature over symmetric nonzero slabs and a point mass at zero.
    # Index columns by variant, then state pattern, sign and scale.
    templates = np.array([[1,1],[1,0],[0,1],[1,-1]])
    levels = np.linspace(.235,.595,5)
    grid = (templates[:,None,:]*np.r_[-levels,levels][None,:,None]).reshape(-1,2)
    prior = np.repeat([.4,.225,.225,.15],10)/10
    index = np.arange(q).reshape(2,p).T
    result = np.zeros((m,p,2))
    pairs = list(zip(*np.triu_indices(p,1)))
    for start in range(0,m,128):
        sl = slice(start,start+128)
        g,x,e = gram[sl],cross[sl],energy[sl]
        n = len(e)
        # Integrate scale with a weak inverse-gamma hyperprior.
        norm = (e+8)[:,None,None]
        power = -.5*(df+10)
        loss = []
        for j in index:
            h = g[:,j[:,None],j]
            loss.append(((grid@h)*grid).sum(2)-2*x[:,j]@grid.T)
        single = np.stack(loss,axis=1)
        logp = np.log(prior)
        odds = power*np.log1p(single/norm)+logp+np.log(.57/p)
        # Rescale separately per support to preserve posterior tail precision.
        evidence = [np.full(n,np.log(.2))]
        means = []
        for j in range(p):
            z = logsumexp(odds[:,j],axis=1)
            evidence.append(z)
            means.append(np.exp(odds[:,j]-z[:,None])@grid)
        for j,k in pairs:
            ab = g[:,index[j,:,None],index[k]]
            block = 2*grid@ab@grid.T
            block += single[:,j,:,None]
            block += single[:,k,None,:]
            block /= norm
            np.log1p(block,out=block)
            block *= power
            block += logp
            block += logp[:,None]
            mx = block.max(axis=(1,2))
            block -= mx[:,None,None]
            np.exp(block,out=block)
            total = block.sum((1,2))
            evidence.append(mx+np.log(total)+np.log(.23/len(pairs)))
            means.append((block.sum(2)@grid/total[:,None],block.sum(1)@grid/total[:,None]))
        ev = np.array(evidence)
        post = np.exp(ev-logsumexp(ev,axis=0))
        for j in range(p):
            result[sl,j] = post[1+j,:,None]*means[j]
        for b,(j,k) in enumerate(pairs):
            for slot,a in enumerate((j,k)):
                result[sl,a] += post[p+1+b,:,None]*means[p+b][slot]
    return result.transpose(0,2,1)
