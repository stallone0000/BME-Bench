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
        b = batch
        N,T,K = b['y'].shape
        C = int(b['cut'][0])
        D = int(b['balance'][0])
        R = b['accept'].shape[1]
        cost = [i.bit_count() for i in range(8)]
        grid = np.arange(22**3).reshape(11,2,11,2,11,2)
        by_bit = grid.transpose(1,3,5,0,2,4).reshape(-1)
        unpack = np.argsort(by_bit)
        symbol = (unpack//1331).reshape((22,)*3)
        draw = np.array(cost)[symbol]
        parity = np.eye(2)[np.indices((22,)*3)%2].transpose(0,4,1,2,3)
        shape = (R,3,22,22,22)
        abund = np.expm1(profiles)
        # Approximate upstream states by a one-way population forecast.
        forecast = b['prior'].mean(0)
        response = np.empty_like(b['flow'])
        for t in range(T):
            for pos,c in enumerate(b['order'][t]):
                u = b['order'][t,pos-1]
                mat = b['step'][t,c]*np.einsum('u,uij->ij',forecast[u],b['flow'][t,c])
                response[t,c] = mat
                forecast[c] = forecast[c] @ (mat/mat.sum(1,keepdims=True))


        # At each stage, the upstream coordinate is either still old
        # or already new. The reverse map visits the same slices backwards.
        def transport(x,t,back=False):
            order = b['order'][t]
            for k in (range(2,-1,-1) if back else range(3)):
                c,u = order[k], order[k-1]
                mat = response[t,c]
                z = np.moveaxis(x,(u-3,c-3),(-3,-1))
                z = z @ (mat.swapaxes(-1,-2) if back else mat)
                x = np.moveaxis(z,(-3,-1),(u-3,c-3))
            return x

        normal = []
        for t in range(T):
            w = b['accept'][t][:,:,symbol] * (np.arange(R)[:,None,None,None,None]+draw<R)
            normal.append(1/transport(w,t,True))

        def kernel(n,t,row):
            mu = b['signal'][t]
            ll = (b['pulse'][row if b['window'][t] else n,t]*np.log(mu)-mu).sum(-1)
            l = np.exp(ll-ll.max()) * b['switch'][t,None,:,:,None,None]
            l *= b['accept'][t,:,:,None,None,:]
            return l.transpose(0,4,2,1,3).reshape(R,8,3,6),ll.max()

        def emit(n,t):
            a = abund[n][...,b['panel'][t]]
            u,v,w = (a[None]*b['mix'][t,:,:,None,None]).transpose(1,0,2,3)
            mu = b['background'][t] + b['gain'][t]*(
                u[:,:,None,None]+v[:,None,:,None]+w[:,None,None,:])
            ll = (b['y'][n,t]*np.log(mu)-mu).sum(-1)
            e = np.exp(ll-ll.max()).reshape(1,3,11,1,11,1,11,1)
            r = b['meter'][n,t]
            return e*((r<0)|(np.arange(R)==r)).reshape(R,1,1,1,1,1,1,1)

        def observe(x,e):
            return (x.reshape(R,3,11,2,11,2,11,2)*e).reshape(shape)

        def step(x,t,L,e,back):
            if not back:
                z = (x*normal[t])[:,:,None]*parity
                z = transport(z,t).reshape(R,6,-1)[:,:,by_bit]
                z = L @ z.reshape(R,6,8,-1).swapaxes(1,2)
                y = np.zeros_like(z)
                for h,d in enumerate(cost):
                    if d<R:
                        y[d:,h] = z[:R-d,h]
                y = y.swapaxes(1,2).reshape(R,3,-1)[:,:,unpack]
                return observe(y,e)
            y = observe(x,e).reshape(R,3,-1)[:,:,by_bit].reshape(R,3,8,-1)
            z = np.zeros_like(y)
            for h,d in enumerate(cost):
                if d<R:
                    z[:R-d,:,h] = y[d:,:,h]
            z = L.swapaxes(2,3) @ z.swapaxes(1,2)
            z = z.swapaxes(1,2).reshape(R,6,-1)[:,:,unpack].reshape(R,3,2,22,22,22)
            return (transport(z,t,True)*parity).sum(2)*normal[t]

        # A cartridge trace contributes a vector over the complete state
        # at the service break. Keep the log scales for comparing traces.
        def traces(n,save):
            i,j,k = b['prior'][n]
            init = np.zeros(shape)
            init[0] = b['initial'][:,None,None,None]*i[:,None,None]*j[None,:,None]*k
            E = [emit(n,t) for t in range(T)]
            halves = []
            for back,key in enumerate(('routing','reset')):
                rows = {}
                for row in np.flatnonzero(b[key][n]):
                    x = np.ones(shape) if back else init
                    logw = np.log(b[key][n,row])
                    history = []
                    for t in (range(T-1,C,-1) if back else range(C+1)):
                        L,shift = kernel(n,t,row)
                        y = step(x,t,L,E[t],back)
                        scale = y.sum()
                        if save:
                            history.append((t,x,L,E[t]))
                        x = y/scale
                        logw += shift + np.log(scale)
                    rows[int(row)] = x,logw,history
                halves.append(rows)
            return halves

        def local(n):
            left,right = traces(n,False)
            terms = {}
            for i,(x,l,_) in left.items():
                for j,(y,r,_) in right.items():
                    mass = (x*y).reshape(R,-1).sum(1)*b['seal'][i,j]
                    with np.errstate(divide='ignore'):
                        terms[i,j] = l+r+np.log(mass)
            return terms

        def join(terms):
            # Each node records both occupied reader sets. Its vector is
            # indexed by combined volume. Work in log space throughout.
            layers = [{(0,0): np.r_[0.,np.full(D,-np.inf)]}]
            edges = []
            for table in terms:
                out = {}
                arcs = []
                for (a,h),p in layers[-1].items():
                    for (i,j),w in table.items():
                        if (a>>i)&1 or (h>>j)&1:
                            continue
                        dst = a|(1<<i), h|(1<<j)
                        if dst not in out:
                            out[dst] = np.full(D+1,-np.inf)
                        q = out[dst]
                        for d in range(min(R,D+1)):
                            np.logaddexp(q[d:], p[:D+1-d]+w[d],out=q[d:])
                        arcs.append(((a,h),dst,(i,j)))
                layers.append(out)
                edges.append(arcs)
            full = (1<<N)-1
            z = layers[-1][full,full][D]
            tail = {(full,full): np.r_[np.full(D,-np.inf),0.]}
            result = [{} for _ in terms]
            for n in reversed(range(N)):
                prev = {}
                for src,dst,key in edges[n]:
                    if dst not in tail:
                        continue
                    if src not in prev:
                        prev[src] = np.full(D+1,-np.inf)
                    if key not in result[n]:
                        result[n][key] = np.full(R,-np.inf)
                    p,q = layers[n][src],tail[dst]
                    v = result[n][key]
                    for d in range(min(R,D+1)):
                        a = prev[src][:D+1-d]
                        np.logaddexp(a,q[d:]+terms[n][key][d],out=a)
                        v[d] = np.logaddexp(v[d],np.logaddexp.reduce(p[:D+1-d]+q[d:]))
                tail = prev
            for n,table in enumerate(result):
                for key in table:
                    table[key] = np.exp(table[key]+terms[n][key]-z)
            return result

        weights = join([local(n) for n in range(N)])
        cell = np.zeros((N,T,3,22))
        capture = np.zeros((N,T,3))
        for n in range(N):
            sides = traces(n,True)
            def collect(t,x,y,mass):
                v = x*y
                v *= mass/v.sum()
                capture[n,t] += v.reshape(R,3,-1).sum((0,2))
                u = v.sum((0,1))
                for c in range(3):
                    cell[n,t,c] += np.moveaxis(u,c,0).reshape(22,-1).sum(1)

            for side in (0,1):
                for row,(x,_,hist) in sides[side].items():
                    # Mix the opposite messages conditional on each break volume.
                    y = np.zeros(shape)
                    mass = 0.
                    for pair,p in weights[n].items():
                        if pair[side]!=row or not p.any():
                            continue
                        other = sides[1-side][pair[1-side]][0]
                        denom = (x*other).reshape(R,-1).sum(1)
                        f = np.divide(p,denom,out=np.zeros(R),where=denom>0)
                        y += other*f[:,None,None,None,None]
                        mass += p.sum()
                    if not mass:
                        continue
                    y /= y.max()
                    if not side:
                        collect(C,x,y,mass)
                    for t,a,L,e in reversed(hist):
                        if not t:
                            break
                        y = step(y,t,L,e,not side)
                        y /= y.max()
                        collect(t if side else t-1,a,y,mass)
        cell /= cell.sum(-1,keepdims=True)
        capture /= capture.sum(-1,keepdims=True)
        return cell.reshape(N,T,3,11,2),capture
''')
PY
