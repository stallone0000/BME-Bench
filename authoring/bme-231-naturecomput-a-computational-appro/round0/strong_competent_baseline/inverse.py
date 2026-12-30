

def _fit(batch):
    import numpy as np
    d = batch
    b, n, r, m, channels = d['obs'].shape
    count = b*n
    # Work in independent detector coordinates.
    inv = np.linalg.inv(d['color'])
    mix = (inv @ d['sensor']).reshape(count,r,2,2)
    y = (d['obs'] @ inv.swapaxes(-2,-1)).reshape(count,r,m,2)
    valid = np.isfinite(y)
    y = np.nan_to_num(y)
    state0 = d['initial'].reshape(count,r,3).transpose(2,0,1)[...,None]
    stimuli = d['drive'].reshape(count,r,2*m).transpose(2,0,1)[...,None]
    base = np.repeat(d['mean'], n, 0)
    sigma = np.repeat(d['spread'], n, 0)
    drift = np.repeat(d['drift'], n)
    # nuisance columns ordered by sweep, component and polynomial term
    h = np.stack([1.6*np.ones(m),.95*np.linspace(-1,1,m)],1)
    nuisance = np.einsum('ij,kl,tu->itljku',np.eye(r),np.eye(2),h).reshape(r*m*2,-1)
    dim = 4+nuisance.shape[1]
    jitter = np.vstack([np.zeros(4),np.eye(4)*1.e-5])
    def predict(z, deriv):
        a = z[:,None,:] + (jitter if deriv else jitter[:1])
        theta = base[:,None,:]+sigma[:,None,:]*np.tanh(.7*a)
        params = theta.transpose(2,0,1)[:,:,None,:]
        samples = []
        state = state0
        for k, v in enumerate(stimuli):
            state = advance(state,params,v)
            if k%2:
                samples.append(np.stack(state[:2],-1))
        log = np.log1p(np.stack(samples,2))
        pred = np.einsum('nrtvc,nrhc->nrthv',log,mix).reshape(count,-1,len(a[0]))
        return pred
    flat = y.reshape(count,-1)
    active = valid.reshape(count,-1)
    def data(pred,x):
        return pred[:,:,0]+(x[:,4:] @ nuisance.T)*drift[:,None]-flat
    x = np.zeros((count,dim))
    damp = np.full(count,.04)
    j = np.empty((count,flat.shape[1],dim))
    j[:,:,4:] = nuisance*drift[:,None,None]
    eye = np.eye(dim)
    for it in range(18):
        c = max(2.6,12.*.66**it)
        p = predict(x[:,:4],True)
        e = data(p,x)
        j[:,:,:4] = (p[:,:,1:]-p[:,:,:1])*1.e5
        w = active/(1+(e/c)**2)
        trans = j.swapaxes(1,2)*w[:,None,:]
        H = trans@j+eye
        g = (trans@e[...,None])[...,0]+x
        H += eye*(damp[:,None]*np.diagonal(H,axis1=1,axis2=2))[:,None,:]
        step = np.linalg.solve(H,-g[...,None])[...,0]
        candidate = x+step
        trial = data(predict(candidate[:,:4],False),candidate)
        def cost(err,z):
            return c*c*(active*np.log1p((err/c)**2)).sum(1)+(z*z).sum(1)
        ok = cost(trial,candidate)<cost(e,x)
        x[ok] = candidate[ok]
        damp = np.clip(damp*np.where(ok,.35,6.),1e-5,100)
    # Two-stage Gaussian spatial shrinkage with marginal uncertainty
    # from the local regularised fit. Remove the unit prior precision.
    p = predict(x[:,:4],True)
    e = data(p,x)
    j[:,:,:4] = (p[:,:,1:]-p[:,:,:1])*1.e5
    trans = j.swapaxes(1,2)*(active/(1+(e/c)**2))[:,None,:]
    H = trans@j+eye
    v = np.clip(np.diagonal(np.linalg.inv(H),axis1=1,axis2=2)[:,:4],1e-6,.99999)
    measurement = (x[:,:4]/(1-v)).reshape(b,n,4).transpose(0,2,1)
    variance = (v/(1-v)).reshape(b,n,4).transpose(0,2,1)
    q2 = float(d['nugget'])**2
    F = d['basis'][:,None]*np.sqrt(1-q2)
    FtW = F.swapaxes(-1,-2)/(q2+variance)[:,:,None,:]
    coef = np.linalg.solve(FtW@F+np.eye(F.shape[-1]),FtW@measurement[...,None])
    post = (variance*(F@coef)[...,0]+q2*measurement)/(variance+q2)
    x[:,:4] = post.transpose(0,2,1).reshape(count,4)
    return (base+sigma*np.tanh(.7*x[:,:4])).reshape(b,n,4)


def identify(batch):
    parts = []
    for i in range(0,len(batch['mean']),24):
        parts.append(_fit({k: (v[i:i+24] if v.ndim else v) for k,v in batch.items()}))
    return numpy.concatenate(parts)
