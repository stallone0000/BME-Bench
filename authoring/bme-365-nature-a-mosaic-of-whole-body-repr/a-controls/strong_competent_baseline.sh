#!/bin/bash
sed -i '/# Extension point/q' population.py
cat >> population.py <<'PY'
    def epochs(self, tx, block, cue):
        from scipy.special import softmax, expit
        from scipy.ndimage import gaussian_filter1d
        # Robust bank-wise rejection, block centering and fractional step fit.
        n = len(tx)
        x = tx.reshape(n,87,4,16)
        good = (x>=0) & (x.sum(3,keepdims=True)<52)
        good = good.reshape(tx.shape)
        x = np.where(good,tx*50.,0)
        y = x.sum(2)/good.sum(2).clip(1)
        grid = np.arange(8,31)
        step = expit((np.arange(50)-grid[:,None])/1.6)
        step -= step.mean(1,keepdims=True)
        step /= np.linalg.norm(step,axis=1,keepdims=True)
        corr = (y[:,12:62]-y[:,12:62].mean(1,keepdims=True))@step.T
        lag = softmax(corr.clip(0)**2/100-.5*((grid-18)/5)**2,axis=1)@grid
        for k in np.unique(block):
            j = block==k
            x[j] -= x[j].sum((0,1))/good[j].sum((0,1)).clip(1)
        # Learn a nuisance subspace from delay activity and remove a
        # regularized least-squares state estimate from each trial.
        x *= good
        pre = x[:,:20].mean(1)
        for k in np.unique(block):
            j = block==k
            pre[j] -= good[j,0]*(pre[j].sum(0)/good[j,0].sum(0).clip(1))
        e,V = np.linalg.eigh(pre.T@pre/n)
        V = V[:,e>270]
        x -= (.82*pre@V@V.T)[:,None,:]
        x = gaussian_filter1d(x*good,3.5,axis=1)
        z = x[np.arange(n)[:,None],12+lag.round().astype(int)[:,None]+np.arange(40)]
        def means(p):
            a = p.T@z.reshape(n,-1)
            count = p.T@good[:,0].astype(float)
            return (a.reshape(16,40,64)/count[:,None,:].clip(1)).reshape(2,8,40,64)
        p = np.eye(16)[cue]
        return np.stack([means(p*(block[:,None]//4==k)) for k in range(2)]),(cue,lag,z,means,block,good[:,0])

    def resolve(self, parts, state):
        from scipy.special import softmax
        cue,lag,z,means,b,mask = state
        n = len(cue)
        def features(a):
            return a.reshape(-1,2,20,64).mean(2).reshape(-1,128)
        h = features(z)
        valid = np.tile(mask,2)
        h -= valid*(h.sum(0)/valid.sum(0).clip(1))
        scale = np.sqrt(np.clip(h.var(0),70,280))
        h /= scale
        # Leave-one-out discriminant refinement with a prior on side slips.
        eye = np.eye(16)[cue]
        prior = np.log(.012+.72*eye+.12*np.eye(16)[cue^8])
        p = eye
        m = features(parts.sum(1).mean(0))/scale
        for j in range(6):
            if j:
                m = (p.T@h)/p.sum(0)[:,None].clip(1)
            count = p.sum(0)[None,:]
            loo = (count[:,:,None]*m-p[:,:,None]*h[:,None,:])/(count-p).clip(1)[:,:,None]
            ll = (loo*(h[:,None,:]-.4*loo)*np.tile(mask,2)[:,None,:]).sum(2)
            p = softmax(prior + .68*ll,axis=1)
        raw = np.stack([means(p*(b[:,None]//4==k)) for k in range(2)])
        a = self.components(raw)
        # Empirical shrinkage with pooled and fold-specific coefficients.
        pooled = a.mean(0,keepdims=True)
        noise = (a-pooled).var((0,2,3,4,5),keepdims=True)
        shrink = (1-noise/pooled.var((2,3,4,5),keepdims=True).clip(.01)).clip(.15,1)
        x = (shrink*pooled + .22*(a-pooled)).sum(1).clip(-32,32)
        return p,lag.clip(8,30),x-x.mean((1,2),keepdims=True)
PY
