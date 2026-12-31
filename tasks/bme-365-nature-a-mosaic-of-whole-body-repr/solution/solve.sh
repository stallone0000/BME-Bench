#!/bin/bash
set -eu
cd /workspace
sed -i '/# Extension point/q' population.py
cat >> population.py <<'PY'
    def epochs(self, tx, block, cue):
        from scipy.special import expit, softmax
        n = len(cue)
        bank = tx.reshape(n,87,4,16)
        ok = (bank >= 0) & (bank.sum(-1,keepdims=True)<51)
        ok = ok.reshape(tx.shape)
        mask = (tx[:,0]>=0).astype(float)
        x = np.where(ok,tx*50.,0.)
        # Sample the low-frequency state on both sides of go.  Estimate
        # predictable population fluctuations without subtracting the full
        # noisy baseline of an individual contact.
        pre = x[:,:20].mean(1)
        post = x[:,38:74].mean(1)
        for b in np.unique(block):
            j = block==b
            cnt = mask[j].sum(0).clip(1)
            pre[j] -= mask[j]*pre[j].sum(0)/cnt
            post[j] -= mask[j]*post[j].sum(0)/cnt
        cross = pre.T@post/n
        ev,v = np.linalg.eigh((cross+cross.T)*.5)
        v = v[:,ev>135]
        if v.shape[1]:
            gram = v.T @ (mask[:,:,None]*v)
            co = np.linalg.solve(gram+.08*np.eye(len(v.T)),(pre@v)[:,:,None])[:,:,0]
            x -= (co@v.T)[:,None,:]
        # Align a shared recruitment edge, accounting for amplitude.
        jump = (x[:,45:74].mean(1)-x[:,:18].mean(1)).sum(0)/mask.sum(0).clip(1)
        jump /= np.linalg.norm(jump)/8 + 1e-9
        y = (x*ok)@jump/ok.sum(2).clip(1)
        t = np.arange(-10,47)
        grid = np.arange(8,31)
        step = expit((t-grid[:,None])/1.55)
        step -= step.mean(1,keepdims=True)
        step /= np.linalg.norm(step,axis=1,keepdims=True)
        corr = y[:,2:59]@step.T
        ll = corr.clip(0)**2/(2*42)
        lag = softmax(ll,axis=1)@grid
        trend = np.polyval(np.polyfit(block,lag,1),block)
        prior = -.5*((grid-trend[:,None])/np.clip(np.std(lag-trend),3,7))**2
        lag = softmax(ll+prior,axis=1)@grid
        base = np.zeros((n,64))
        for b in np.unique(block):
            j = block==b
            total = (x[j]*ok[j]).sum((0,1))
            base[j] = total/ok[j].sum((0,1)).clip(1)
        x -= base[:,None,:]
        x *= ok
        def align(l):
            start = l.astype(int)
            idx = np.arange(12,52)+start[:,None]
            rows = np.arange(n)[:,None]
            frac = (l-start)[:,None,None]
            return x[rows,idx]*(1-frac)+x[rows,idx+1]*frac
        def average(z,p):
            w = np.concatenate([p*(block[:,None]//4==f) for f in range(2)],axis=1)
            means = (w.T @ z.reshape(n,-1)).reshape(32,40,64)
            return (means/(w.T@mask).clip(1)[:,None,:]).reshape(2,2,8,40,64)
        z = align(lag)
        eye = np.eye(16)[cue]
        return average(z,eye),(cue,block,x,mask,align,average,z,lag,prior,base,v)

    def resolve(self, parts, state):
        from scipy.special import softmax,expit
        from scipy.ndimage import gaussian_filter1d
        cue,b,x,mask,align,average,z,lag,prior,base,v = state
        n = len(b)
        eye = np.eye(16)[cue]
        lp = np.log(.72*eye+.12*np.eye(16)[cue^8]+.019*(cue[:,None]//8==np.arange(16)//8)+.0001)
        # Learn time modes from cross-condition contrasts.
        def modes(parts):
            d = parts.mean(0).sum(0).transpose(2,0,1,3).reshape(40,-1)
            d = gaussian_filter1d(d,2.3,axis=0,mode='nearest')
            val,U = np.linalg.eigh(d@d.T)
            return U[:,-2:].T
        def project(z,U):
            a = (U@z)
            for k in np.unique(b):
                j = b==k
                a[j] -= mask[j,None,:]*(a[j].sum(0)/mask[j].sum(0).clip(1))
            return a
        def decode(z,U,p,rounds):
            # Cross-fitted soft assignments. Remove a trial's own
            # contribution analytically from its candidate centroids.
            H = project(z,U)
            H -= .85*(H@v)@v.T
            h = H/np.sqrt(50*base[:,None,:].clip(26,68))
            h = h.reshape(n,-1)
            valid = np.tile(mask,2)
            square = (h*h).sum(1)[:,None]
            for _ in range(rounds):
                count = p.T@valid
                m = (p.T@h)/count.clip(2)
                dot = h@m.T
                norm = valid@(m*m).T
                w = p/(count.mean(1)-p).clip(2)
                ip = dot + w*(dot-square)
                length = norm+2*w*(norm-dot)+w*w*(norm+square-2*dot)
                q = softmax(lp + .59*(ip-.4*length),axis=1)
                p = .35*p + .65*q
            return q
        U = modes(parts)
        p = decode(z,U,eye,5)
        # Use out-of-half motor contrasts to sharpen the latency posterior.
        a = self.components(average(z,p))
        U = modes(a)
        templates = a.sum(1).reshape(2,16,40,64)
        # Identify the more sustained mode by area.
        gains = np.array([.45,.82])
        if abs(U[0].sum())>abs(U[1].sum()):
            gains = gains[::-1]
        shape = (U@templates)*gains[None,None,:,None]
        templ = shape[1-b//4,np.argmax(p,1)]
        grid = np.arange(8,31)
        offsets = np.arange(50)
        edge = expit((offsets-grid[:,None])/1.6)
        # Common transient strength from the observed edge.
        common = (x[:,42:72].mean(1)-x[:,:18].mean(1)).sum(0)/mask.sum(0).clip(1)
        common = .97*common+.03*common.mean()
        field = np.concatenate([np.broadcast_to(common,(n,1,64)),templ],1)
        field *= mask[:,None,:]
        trace = x[:,12:62] @ field.transpose(0,2,1)
        trace -= trace.mean(1,keepdims=True)
        time = np.arange(50)-grid[:,None]
        waves = U[:,time.clip(0,39)]*np.minimum(1,2*edge)
        design = np.concatenate([edge[None],waves],0)
        design -= design.mean(2,keepdims=True)
        proj = trace.reshape(n,-1) @ design.transpose(1,2,0).reshape(23,-1).T
        norms = (field@field.transpose(0,2,1)).reshape(n,-1)
        mt = design.transpose(1,0,2)
        energy = norms @ (mt@mt.transpose(0,2,1)).reshape(23,-1).T
        lag = (softmax(prior+(proj-.5*energy)/2700,axis=1)@grid).clip(8,30)
        z = align(lag)
        p = decode(z,U,p,3)
        a = self.components(average(z,p))
        U = modes(a)
        # Hierarchical shrinkage for shared vs half-specific tuning, with
        # separate scales for each temporal and experimental factor.
        weights = U@a
        mu = weights.mean(0,keepdims=True)
        delta = weights-mu
        axes = (0,2,3,5)
        avg = (mu**2).mean(axes,keepdims=True)
        dif = (delta**2).mean(axes,keepdims=True)
        noise = (base*50).mean()/mask.sum()*np.array([1,7,7])[None,:,None,None,None,None]
        signal = (avg-dif).clip(0)
        noise = np.minimum(noise*1.08,dif)
        local = ((dif-noise)/(dif+.01)).clip(0,.48)
        # Moderately compensate attenuation in cross-half power.
        gain = (signal/(avg+.01)).clip(.02,1)**.55
        coeff = gain*mu+local*delta
        response = (U.T@coeff).sum(1).clip(-32,32)
        response -= response.mean((1,2),keepdims=True)
        return p,lag,response
PY
