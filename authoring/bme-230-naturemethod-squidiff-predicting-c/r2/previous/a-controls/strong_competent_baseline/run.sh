#!/bin/bash
set -eu
cd /workspace
python3 - <<'PY'
from pathlib import Path

def install(name, *bodies):
    path = Path(name)
    source = path.read_text()
    for body in bodies:
        source = source.replace('        raise NotImplementedError',body.strip('\n'),1)
    path.write_text(source)

install('network.py','''
        z0, z1 = self(start), self(finish)
        frac = th.linspace(0., 1., levels)[None, :, None]
        return th.lerp(z0[:, None], z1[:, None], frac)
''')
install('diffusion.py','''
        def predict(x, t, **kw):
            return model(x, t * 40, **kw)

        def times(x, i):
            return th.full((len(x),), i, dtype=th.long)

        x = start
        for i in range(self.num_timesteps - 1):
            x = self.ddim_reverse_sample(
                predict, x, times(x, i), model_kwargs={'z_mod': codes[:, 0]})['sample']
        x = x.repeat_interleave(codes.size(1), 0)
        z = codes.flatten(0, 1)
        for i in reversed(range(self.num_timesteps)):
            x = self.ddim_sample(predict, x, times(x, i), model_kwargs={'z_mod': z})['sample']
        return x.view(len(start), -1, start.size(1))
''','''
        # A row in the ledger is indexed by *spent* units after a visit.
        D = th.float64
        a = {k: th.as_tensor(v) for k,v in batch.items()}
        from functools import lru_cache
        # Each nonzero inlet/trace pair gets a conditional reconstruction.
        routing = a['routing']
        src,dst = th.where(routing>0)
        for key in ('y','meter','prior'):
            a[key] = a[key][src]
        a['pulse'] = th.where(a['window'][None,:,None].bool(),
                              a['pulse'][dst],a['pulse'][src])
        profiles = profiles[src.numpy()]
        scores = routing.log()
        n, T, K = a['y'].shape
        R = a['accept'].size(1)
        bits = th.arange(8)[:,None].bitwise_right_shift(th.tensor([2,1,0])) % 2
        cost = bits.sum(1)
        dest = th.arange(R)[:,None] + cost
        perm = th.arange(22**3).reshape(11,2,11,2,11,2).permute(1,3,5,0,2,4).reshape(-1)
        inv = perm.argsort()
        cells = th.zeros((n,T,3,22),dtype=D)
        modes = th.zeros((n,T,3),dtype=D)

        # Divide by the acceptance probability at each possible source.
        def kernel(t):
            w = a['accept'][t] * (dest < R)[:,None,:]
            s = a['step'][t]
            probs = s.reshape(3,22,11,2).sum(2)
            terms = [probs[c,:,bits[:,c]].T for c in range(3)]
            mass = (terms[0][:,:,None,None]*terms[1][:,None,:,None]
                    *terms[2][:,None,None,:]).flatten(1)
            z = w @ mass
            return w,z

        norm = [kernel(t) for t in range(T)]
        def move(x, t, reverse):
            for d in range(3):
                mat = a['step'][t,d]
                lines = x.movedim(d-3,-1)
                x = (lines @ (mat.T if reverse else mat)).movedim(-1,d-3)
            return x

        for lo in range(0,n,4):
            sl = slice(lo,lo+4)
            u = th.from_numpy(np.expm1(profiles[sl]))
            B = len(u)
            def read(t):
                x = u[...,a['panel'][t]] * a['gain'][t]
                i,j,k = (x[:,None]*a['mix'][t,:,:,None,None]).unbind(2)
                mu = (i[:,:,:,None,None]+j[:,:,None,:,None]+k[:,:,None,None,:]
                      + a['background'][t])
                ll = (mu.log()*a['y'][sl,t,None,None,None,None,:]-mu).sum(-1)
                l = (ll-ll.flatten(1).amax(1)[:,None,None,None,None]).clamp_min(-400).exp()
                meter = a['meter'][sl,t,None]
                ok = (meter < 0) | (meter == th.arange(R))
                return l.reshape(B,1,3,11,1,11,1,11,1)*ok.reshape(B,R,1,1,1,1,1,1,1)

            def bridge(t):
                # [well, spent, bits, new mode, old mode, residual flag]
                mu = a['signal'][t]
                ll = (a['pulse'][sl,t,None,None,None,None,None,:]*mu.log()-mu).sum(-1)
                logZ.add_(ll.flatten(1).amax(1))
                l = (ll-ll.flatten(1).amax(1)[:,None,None,None,None,None]).clamp_min(-400).exp()
                # Collapse the residue and upstream routing into a local likelihood.
                # Independently propagate unobserved mode and activity to the inlet.
                prior = a['prior'][sl]
                flow = a['initial']
                for prev in range(t):
                    prior = th.einsum("bci,cij->bcj",prior,a['step'][prev])
                    flow = flow @ a['switch'][prev]
                old = prior.reshape(B,3,11,2).sum(2)
                route = flow[:,None] * a['switch'][t]
                route = route/route.sum(0,keepdim=True).clamp_min(1e-30)
                local = th.einsum("brmnhk,bmh,mn->brnk", l,old,route)
                l = local[:,:,None,:,None,:].expand_as(l)
                w,z = norm[t]
                return (l*w[None,:, :,None,None,:]*a['switch'][t,None,None,:,:,None,None]
                        ).permute(0,1,5,3,2,4).reshape(B,R,8,3,6)

            def transfer(x,t,L,back):
                w,z = norm[t]
                if not back:
                    x = (x.flatten(3)/z).reshape(B,R,3,22,22,22)
                    pieces = []
                    for m in range(3):
                        src = x[:,:,m].unflatten(m+2,(11,2)).movedim(m+3,2)
                        for h in range(2):
                            y = src[:,:,h]
                            for d in range(3):
                                mat = a['step'][t,d]
                                if d == m:
                                    mat = mat[h::2]
                                y = (y.movedim(d+2,-1) @ mat).movedim(-1,d+2)
                            pieces.append(y.flatten(2))
                    p = th.stack(pieces,2).index_select(-1,perm)
                    p = p.reshape(B,R,6,8,-1).transpose(2,3)
                    q = L @ p
                    out = th.zeros_like(q)
                    for i,j in enumerate(cost.tolist()):
                        if j < R:
                            out[:,j:,i] = q[:,:R-j,i]
                    return out.transpose(2,3).flatten(3).index_select(-1,inv)
                q = x.flatten(3).index_select(-1,perm).reshape(B,R,3,8,-1).transpose(2,3)
                p = th.zeros_like(q)
                for i,j in enumerate(cost.tolist()):
                    if j < R:
                        p[:,:R-j,i] = q[:,j:,i]
                y = (L.transpose(-1,-2) @ p).transpose(2,3).flatten(3).index_select(-1,inv)
                y = move(y.reshape(B,R,3,2,22,22,22),t,True)
                out = th.empty((B,R,3,22,22,22),dtype=D)
                for m in range(3):
                    for h in range(2):
                        out[:,:,m].unflatten(m+2,(11,2)).select(m+3,h).copy_(
                            y[:,:,m,h].unflatten(m+2,(11,2)).select(m+3,h))
                return out.flatten(3)/z

            def observe(x,e):
                return (x.reshape(B,R,3,11,2,11,2,11,2)*e).flatten(3)

            def scale(x):
                return x / x.sum((1,2,3),keepdim=True)

            i,j,k = a['prior'][sl].unbind(1)
            x = th.zeros((B,R,3,22**3),dtype=D)
            x[:,0] = (i[:,:,None,None]*j[:,None,:,None]*k[:,None,None,:]
                      ).flatten(1)[:,None]*a['initial'][:,None]
            # Transcript scaling depends only on the source. Pulse scaling
            # must be restored because its maximum changes with the trace.
            logZ = th.zeros(B,dtype=D)
            hist = []
            for t in range(T):
                e,L = read(t),bridge(t)
                x = observe(transfer(x,t,L,False),e)
                logZ += x.sum((1,2,3)).log()
                x = scale(x)
                hist.append((x,e,L))
            scores[src[sl],dst[sl]] += logZ
            y = th.ones_like(x)
            for t in reversed(range(T)):
                x,e,L = hist.pop()
                joint = scale(x*y)
                modes[sl,t] = joint.sum((1,3))
                p = joint.sum((1,2)).reshape(B,22,22,22)
                for c in range(3):
                    cells[sl,t,c] = p.movedim(c+1,1).flatten(2).sum(2)
                if t:
                    y = scale(transfer(observe(y,e),t,L,True))
        # Sum assignments on subsets. Differentiate the log partition with
        # respect to edge log weights to recover their inclusion probabilities.
        with th.enable_grad():
            scores.requires_grad_()
            neighbors = [th.where(row>0)[0].tolist() for row in routing]
            @lru_cache(None)
            def suffix(i,used):
                if i == len(neighbors):
                    return th.zeros((),dtype=D)
                terms = []
                for j in neighbors[i]:
                    if not used & (1<<j):
                        rest = suffix(i+1,used|(1<<j))
                        if rest is not None:
                            terms.append(rest+scores[i,j])
                return th.logsumexp(th.stack(terms),0) if terms else None
            weights = th.autograd.grad(suffix(0,0),scores)[0][src,dst]
            suffix.cache_clear()
        def combine(p):
            q = th.zeros((len(routing),*p.shape[1:]),dtype=D)
            q.index_add_(0,src,p*weights.reshape(n,*([1]*(p.ndim-1))))
            return (q/q.sum(-1,keepdim=True)).numpy()
        return combine(cells).reshape(len(routing),T,3,11,2),combine(modes)
''')
PY
