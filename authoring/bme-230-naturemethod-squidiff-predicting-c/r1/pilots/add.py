from pathlib import Path
d=Path(__file__).parent
s=(d/'pilot').read_text()
s=s.replace('        n, T, K = a', '''        from functools import lru_cache
        # Each nonzero inlet/trace pair gets a conditional reconstruction.
        routing = a['routing']
        src,dst = th.where(routing>0)
        for key in ('y','meter','prior'):
            a[key] = a[key][src]
        a['pulse'] = th.where(a['window'][None,:,None].bool(),
                              a['pulse'][dst],a['pulse'][src])
        profiles = profiles[src.numpy()]
        scores = routing.log()
        n, T, K = a''')
s=s.replace('                l = (ll-ll.flatten(1).amax(1)[:,None,None,None,None,None]', '''                logZ.add_(ll.flatten(1).amax(1))
                l = (ll-ll.flatten(1).amax(1)[:,None,None,None,None,None]''')
s=s.replace('            hist = []','''            # Transcript scaling depends only on the source. Pulse scaling
            # must be restored because its maximum changes with the trace.
            logZ = th.zeros(B,dtype=D)
            hist = []''')
s=s.replace('                x = scale(observe(transfer(x,t,L,False),e))','''                x = observe(transfer(x,t,L,False),e)
                logZ += x.sum((1,2,3)).log()
                x = scale(x)''')
s=s.replace('            y = th.ones_like(x)','''            scores[src[sl],dst[sl]] += logZ
            y = th.ones_like(x)''')
s=s[:s.index('        cells /=')] + '''        # Sum assignments on subsets. Differentiate the log partition with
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
'''
(d/'resolve').write_text(s)
