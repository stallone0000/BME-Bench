#!/bin/bash
set -eu
cat >> dictionary.py <<'PY'

    def evidence(self, pixels, tags, frame_logits):
        import numpy as np
        from itertools import permutations
        from scipy.special import softmax
        basis = np.eye(4)[list(permutations(range(4)))].reshape(24,16)
        def marginal(score,temp=1):
            joint = score.swapaxes(-1,-2).reshape(*score.shape[:2],16) @ basis.T
            return (softmax(joint/temp,-1) @ basis).reshape(score.shape)
        signal = np.log(np.median(pixels.mean(-1),-1).clip(1))
        y = signal-signal.mean(2,keepdims=True)
        r = y[...,1:]-y[...,:1]
        prior = np.array([[.06,.06,.30,.22],[1.07,.49,.46,.91],
                          [.76,.94,.64,.78],[.50,.57,.54,.55]])
        prior -= prior.mean(0)
        d = tags[...,None,:]-np.arange(4)[:,None]
        ll = -.5*np.nansum(np.minimum(16,(d/[.62,.43,.70])**2),-1)
        clean = .76*np.exp(ll)
        donor = .08*(np.exp(ll).sum(-1,keepdims=True)-np.exp(ll))
        evidence = np.log(clean+donor)
        static = .82*evidence+.20*frame_logits
        def robust(z):
            return -2*np.log1p(z*z/3)
        s = r.shape[1]
        z = np.linspace(-1,1,s)
        design = np.stack([np.ones(s),z,z*z-z.var()],-1)
        proj = design@np.linalg.solve(design.T@design+np.diag([.14,.32,.55]),design.T)
        # Leave-one-station-out regression avoids self-confirming assignments.
        np.fill_diagonal(proj,0)
        proj /= proj.sum(-1,keepdims=True)
        score = static+robust((r[...,None,:]-prior)/.28).sum(-1)
        # Contrast-independent patch correlation between adjacent stations
        tex = pixels.astype(float)
        tex = tex/np.maximum(1,np.median(tex,(-1,-2),keepdims=True))-1
        tex = np.clip(tex,-.16,.16)
        tex -= tex.mean((-1,-2),keepdims=True)
        tex = tex.reshape(*tex.shape[:4],25)
        tex /= np.sqrt((tex**2).sum(-1,keepdims=True)+.012)
        pair = np.einsum('bsifk,bsjfk->bsij',tex[:,1:],tex[:,:-1])
        for k in range(6):
            p = marginal(score,max(1.,1.55-k*.18))
            soft = p @ y
            expected = soft[...,1:] - soft[...,:1]
            center = np.median(expected,axis=1,keepdims=True)
            weight = 1/(1+((expected-center)/.30)**2)
            template = ((weight*expected).sum(1,keepdims=True)+2*prior)/(weight.sum(1,keepdims=True)+2)
            contrast = robust((r[...,None,:]-template[:,:,None])/.20).sum(-1)
            fit = np.einsum('js,bspf->bjpf',proj,soft)
            # Robust quadratic trends in absolute log-signal complement tissue ratios.
            err = (y[...,None,:]-fit[:,:,None])/[.125,.20,.20,.20,.20]
            coil = robust(err).sum(-1)
            neighbor = np.zeros_like(score)
            neighbor[:,1:] += pair @ p[:,:-1].swapaxes(-1,-2)
            neighbor[:,:-1] += pair.swapaxes(-1,-2) @ p[:,1:].swapaxes(-1,-2)
            score = static + .53*contrast + .78*coil + 2.8*neighbor
        post = marginal(score,1.1)
        # Fixed interval smoothing of the possible copied-tag sources.
        like = np.exp(ll)
        init = .08+.68*np.eye(4)
        f = np.empty_like(post)
        g = np.ones_like(post)
        f[:,0] = init
        def norm(y):
            return y/y.sum(-1,keepdims=True)
        emission = norm(post/np.exp(evidence.swapaxes(-1,-2))) @ like
        for j in range(1,s):
            f[:,j] = .83*norm(f[:,j-1]*emission[:,j-1])+.17*init
        for j in range(s-2,-1,-1):
            w = g[:,j+1]*emission[:,j+1]
            g[:,j] = norm(.83*w + .17*(w*init).sum(-1,keepdims=True))
        prior = norm(f*g)
        coherent = like @ prior.swapaxes(-1,-2)
        score += .82*(np.log(coherent)-evidence)
        evidence = np.log(coherent)
        valid = like*np.diagonal(prior,axis1=-2,axis2=-1)[:,:,None,:]/coherent
        good = (marginal(score,1.1).swapaxes(-1,-2)*valid).sum(-1).clip(0,1)
        trust = good/(good+3*(1-good))
        trust[np.isnan(tags).all(-1)] = 0
        return trust, (marginal,score,evidence)
PY
cat >> fusion.py <<'PY'

    def assemble(self, pixels, tags, frame_logits, trust, context):
        marginal, score, evidence = context
        return marginal(score + .20*(trust[...,None]-.7)*evidence,1.1)
PY
