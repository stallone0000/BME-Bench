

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
    # Solve the penalised block normal system. Eliminate local states
    # and keep only the atlas coefficients in the dense Schur complement.
    q = float(d['nugget'])
    F = (d['basis']*np.sqrt(1-q*q))
    L = np.einsum('bnk,ij->bnikj', F, np.eye(4)).reshape(b,n*4,-1)
    Lt = L.swapaxes(1,2)
    def direction(H,g,x,alpha):
        if alpha == 0:
            return np.linalg.solve(H,-g[...,None])[...,0]
        scale = alpha/(q*q)
        H[:,:4,:4] += (scale-alpha)*np.eye(4)
        g[:,:4] += (scale-alpha)*x[:,:4]
        D = np.linalg.inv(H)
        step = -(D@g[...,None])[...,0]
        raw = (x[:,:4]+step[:,:4]).reshape(b,-1,1)
        DL = (D[:,:,:4] @ L.reshape(count,4,-1)).reshape(b,n,dim,-1)
        small = np.eye(L.shape[-1])*alpha+scale*(Lt@(L-scale*DL[:,:,:4].reshape(b,4*n,-1)))
        latent = np.linalg.solve(small, scale*(Lt@raw))
        return step+scale*(DL.reshape(b,n*dim,-1)@latent).reshape(count,dim)
    x = np.zeros((count,dim))
    damp = np.full(count,.04)
    j = np.empty((count,flat.shape[1],dim))
    j[:,:,4:] = nuisance*drift[:,None,None]
    eye = np.eye(dim)
    for it in range(18):
        alpha = min(1.,max(0.,(it-5)/4))
        c = max(2.6,12.*.66**it)
        p = predict(x[:,:4],True)
        e = data(p,x)
        j[:,:,:4] = (p[:,:,1:]-p[:,:,:1])*1.e5
        w = active/(1+(e/c)**2)
        trans = j.swapaxes(1,2)*w[:,None,:]
        H = trans@j+eye
        g = (trans@e[...,None])[...,0]+x
        H += eye*(damp[:,None]*np.diagonal(H,axis1=1,axis2=2))[:,None,:]
        step = direction(H,g,x,alpha)
        candidate = x+step
        if alpha == 0:
            trial = data(predict(candidate[:,:4],False),candidate)
            def cost(err,z):
                return c*c*(active*np.log1p((err/c)**2)).sum(1)+(z*z).sum(1)
            ok = cost(trial,candidate)<cost(e,x)
            x[ok] = candidate[ok]
            damp = np.clip(damp*np.where(ok,.35,6.),1e-5,100)
        else:
            x = candidate
            damp[:] = .001
    return (base+sigma*np.tanh(.7*x[:,:4])).reshape(b,n,4)


def identify(batch):
    parts = []
    for i in range(0,len(batch['mean']),24):
        parts.append(_fit({k: (v[i:i+24] if v.ndim else v) for k,v in batch.items()}))
    return numpy.concatenate(parts)
