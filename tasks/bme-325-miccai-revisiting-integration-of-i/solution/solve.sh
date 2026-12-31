#!/bin/bash
set -eu
cd /workspace
sed -i '/^    # Extension boundary$/q' dictionary.py
sed -i '/^    # Extension boundary$/q' fusion.py
cat >> dictionary.py <<'PY'

    def evidence(self, pixels, tags, frame_logits):
        import numpy as np
        from scipy.special import logsumexp, softmax
        from itertools import permutations
        states = np.array(list(permutations(range(4))))
        incidence = np.eye(4)[states]
        # Suppress through-row ghosts before fitting trajectories.
        y = np.log(np.maximum(1., np.median(pixels.mean(-1), axis=-1)))
        x = y - y.mean(axis=2, keepdims=True)
        ratios = x[..., 1:] - x[..., :1]
        ref = np.array([[.06,.06,.30,.22],[1.07,.49,.46,.91],
                        [.76,.94,.64,.78],[.50,.57,.54,.55]])
        ref -= ref.mean(0)

        # A contaminated header is internally consistent, so marginalize
        # over donor identity once per row, not independently for every tag.
        d = tags[...,None,:] - np.arange(4)[:,None]
        cost = np.nansum(np.minimum((d / [.61,.43,.68])**2, 14.), -1) / 2
        like = np.exp(-cost)
        logits = frame_logits - frame_logits.mean(-1,keepdims=True)
        logpix = -1.8*np.log1p(((ratios[...,None,:]-ref)/.43)**2).sum(-1)
        obs = .57*logpix + .08*logits.clip(-6,6)
        # Separate receiver shifts from tissue differences. Robust pair
        # potentials are indexed by consecutive permutations.
        jump = x[:,1:,:,None,:] - x[:,:-1,None,:,:]
        offset = np.median(jump, -1, keepdims=True)*.6
        delta = (jump-offset)/[.115,.19,.19,.19,.19]
        edge = -1.8*np.log1p((delta/1.75)**2).sum(-1) - .5*(offset[...,0]/.124)**2
        # Scale-free texture continuity. Reject coherent row artifacts
        # before using the residual partial-volume pattern as evidence.
        tex = pixels.astype(float)
        tex -= tex.mean(-1,keepdims=True)
        tex /= np.maximum(np.exp(y)[...,None,None],1.)
        tex = np.clip(tex,-.19,.19)
        tex = tex.reshape(*tex.shape[:4],25)
        tex /= np.sqrt((tex**2).sum(-1,keepdims=True)+.012)
        texture_score = np.einsum('bsifk,bsjfk->bsij',tex[:,1:],tex[:,:-1])
        edge += 3.9*texture_score
        edge = edge.transpose(0,1,3,2)
        link = sum(edge[:,:,q[:,None],q] for q in states.T)
        prior = .08 + .68*np.eye(4)
        donor = np.broadcast_to(prior, (*tags.shape[:2],4,4)).copy()

        def normalize(a):
            return a/a.sum(-1,keepdims=True)

        def slab_messages(emission):
            # Exclude the current station in both directions.
            f = np.empty_like(emission)
            g = np.ones_like(f)
            f[:,0] = prior
            for j in range(1,x.shape[1]):
                f[:,j] = .85*normalize(f[:,j-1]*emission[:,j-1])+.15*prior
            for j in range(x.shape[1]-2,-1,-1):
                q = g[:,j+1]*emission[:,j+1]
                g[:,j] = normalize(.85*q+.15*(prior*q).sum(-1,keepdims=True))
            return normalize(f*g)

        for iteration in range(3):
            lh = like @ donor.swapaxes(-1,-2)
            logtag = np.log(lh)
            unary = np.einsum('bsip,kpi->bsk',obs+logtag,incidence)
            f = unary.copy()
            for j in range(1,x.shape[1]):
                f[:,j] += logsumexp(f[:,j-1,:,None]+link[:,j-1],axis=1)
            posterior = f.copy()
            g = np.zeros_like(f[:,-1])
            for j in range(x.shape[1]-2,-1,-1):
                g = logsumexp((g+unary[:,j+1])[:,None,:]+link[:,j],axis=2)
                posterior[:,j] += g
            p = softmax(posterior, -1) @ incidence.reshape(24,16)
            p = p.reshape(*tags.shape[:2],4,4)
            if iteration < 2:
                emission = normalize(p / lh.swapaxes(-1,-2)) @ like
                donor = slab_messages(emission)
        valid = like * np.diagonal(donor,axis1=-2,axis2=-1)[:,:,None,:] / lh
        clean = (p.swapaxes(-1,-2)*valid).sum(-1).clip(0,1)
        # Balance conditional risks instead of counting the majority twice.
        trust = clean / (clean+2.7*(1-clean))
        trust[np.isnan(tags).all(-1)] = 0.
        return trust, (posterior, incidence, logtag)
PY
cat >> fusion.py <<'PY'

    def assemble(self, pixels, tags, frame_logits, trust, context):
        import numpy as np
        from scipy.special import softmax
        scores, incidence, logtag = context
        # Trim the effect of uncertain metadata in the final readout.
        adjust = (trust-.7)[...,None]*logtag
        scores += .24*np.einsum('bsip,kpi->bsk', adjust, incidence)
        prob = softmax(scores/1.08, axis=-1)
        return (prob @ incidence.reshape(24,16)).reshape(*tags.shape[:2],4,4)
PY
