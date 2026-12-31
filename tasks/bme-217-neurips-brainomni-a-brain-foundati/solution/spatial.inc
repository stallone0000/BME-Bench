    def recover(self, p):
        import numpy as np
        from scipy.fft import dct, idct
        from scipy.sparse.linalg import LinearOperator, cg

        # Keep the observation operator independent of packet reception. An
        # erased sample can still contribute to a later, delivered measurement.
        rows = p['valid'].any(axis=1)
        x, L, kind, valid, lag, tap, sigma = (
            p[key][rows] for key in ('x', 'L', 'kind', 'valid', 'lag', 'tap', 'sigma'))
        n, T = x.shape
        group = np.eye(3)[kind].T
        tap = tap[:, None]
        times = np.maximum(0, np.arange(T) - lag[:, None])
        index = (times + T*np.arange(n)[:, None]).ravel()
        bands = np.flatnonzero(p['psd'].any(axis=0))
        root = np.sqrt(p['psd'][:, bands]).T.copy()

        def currents(u):
            coeff = np.zeros_like(p['psd'])
            coeff[:, bands] = (root * u.reshape(root.shape)).T
            return idct(coeff, norm='ortho')

        def memory(y):
            return (1-tap)*y + tap*y.ravel()[index].reshape(x.shape)

        def block(x):
            return x.reshape(-1, T//16, 16).transpose(1,0,2)

        def flat(x):
            return x.transpose(1,0,2).reshape(-1,T)

        def observe(u):
            return memory(flat(field @ block(currents(u))))

        def adjoint(r):
            back = np.bincount(index, (tap*r).ravel(), minlength=x.size)
            signal = block((1-tap)*r + back.reshape(x.shape))
            y = flat(field.transpose(0,2,1) @ signal)
            return (root*dct(y, norm='ortho')[:, bands].T).ravel(), signal

        if not L.any() or T < 256:
            return np.zeros_like(p['psd'])

        # In the top octave, estimate the common waveform and relative
        # pickup independently per packet block. Suppress unstable contacts.
        live = valid[:, ::16]
        hp = dct(x.reshape(n, -1, 16), norm="ortho")[:, :, 9:]
        ref = np.empty((3, T//16, hp.shape[-1]))
        for k in range(3):
            mask = kind == k
            ref[k] = np.ma.median(np.ma.array(hp[mask], mask=np.broadcast_to(
                ~live[mask, :, None], hp[mask].shape)), axis=0).filled(0)
        noise = sigma[:, None]**2
        for _ in range(4):
            energy = np.sum(ref[kind]**2, axis=-1) + 1e-9
            slope = np.sum(hp*ref[kind], axis=-1)/energy
            err = hp - np.clip(slope, .65, 1.35)[:, :, None]*ref[kind]
            var = np.mean(err**2, axis=-1)
            trust = live / np.maximum(noise+.005, var)
            for k in range(3):
                mask = kind == k
                ref[k] = np.average(hp[mask], axis=0,
                                    weights=trust[mask, :, None].repeat(hp.shape[-1], axis=2))

        # Partition by common changes in the spatial loading, allowing
        # uncertainty in the blockwise reference normalization.
        w = trust*energy/(1+.00025*trust*energy)
        loc = np.clip(slope-1, -.38, .38)
        def sums(a):
            return np.pad(np.cumsum(a, axis=1), ((0,0),(1,0)))
        sw, sx = sums(w), sums(w*loc)
        gain = np.sum((sx[:, None, :]-sx[:, :, None])**2 /
                      (1+np.maximum(0, sw[:, None, :]-sw[:, :, None])), axis=0)
        import itertools
        B = T//16
        def value(cuts):
            return sum(gain[a,b] for a,b in zip(cuts,cuts[1:])) - 175*len(cuts)
        choices = ((0, *cuts, B) for count in (2,3)
                   for cuts in itertools.combinations(range(6,B-5), count)
                   if min(np.diff(cuts)) >= 6)
        cuts = max(choices, key=value)
        span = np.diff(cuts)*16
        m = len(span)
        index_seg = np.repeat(np.arange(m), span)
        def total(x):
            return np.add.reduceat(x, np.array(cuts[:-1])*16, axis=1)
        def centered(x):
            return x - ((group @ x) / group.sum(axis=1)[:,None])[kind]
        g = np.ones((n,m))
        a = 1+centered(np.diff(sx[:,cuts])/(20+np.diff(sw[:,cuts])))
        precision = 1 / np.maximum(noise+.015, var)
        omega = np.pi * bands / T
        response = 1 - 2*tap*(1-tap)*(1-np.cos(lag[:, None]*omega))
        outer = (L[:, :, None]*L[:, None, :]).reshape(n, -1)
        u = np.zeros(root.size)
        tau = np.r_[0., np.linspace(.5, 2., 16)]
        inv = 1 / (noise[:, :, None] + tau**2)
        prior = np.r_[.75, np.full(16, .25/16)]
        # The lead matrix is different in each block. The delayed path
        # uses the head position at the original acquisition time.
        jac = p['jac'][:,rows]
        aux = p['aux']
        pose = np.zeros((B,3))
        params = np.stack((g-1,a-1,np.zeros_like(g),np.zeros_like(g)))
        prior_diag = np.array([44.,155.,10.,10.])[:,None,None]
        size = root.size + params.size + pose.size

        def vec(v, f, h):
            return np.concatenate([v,f.ravel(),h.ravel()])

        def split(v):
            return v[:root.size], v[root.size:-pose.size].reshape(params.shape), v[-pose.size:].reshape(pose.shape)

        def project(w):
            return np.stack([centered(w[0]),centered(w[1]),w[2],w[3]])

        def pickup(w):
            return w[2][:,index_seg]*aux[0] + w[3][:,index_seg]*aux[1]

        for step, iterations in enumerate((14, 17, 21, 25, 30, 33, 36, 40)):
            weights = np.repeat(live * precision, 16, axis=1)
            G, A = 1+params[0][:,index_seg], 1+params[1][:,index_seg]
            wa = weights*A
            denom = np.maximum(group @ (wa*A), 1e-12)
            def reference(y):
                return ((group @ (wa*y))/denom)[kind]

            field = L + (pose @ jac.reshape(3,-1)).reshape(B,n,-1)
            J = currents(u)
            deriv = (jac @ J).reshape(3,n,B,16).transpose(2,0,1,3).copy().reshape(B,3,-1)
            y = observe(u)
            residual = x-G*y-pickup(params)
            r = reference(residual)

            def back(d):
                e = weights*(d-A*reference(d))
                v, signal = adjoint(G*e)
                h = np.einsum('bij,bj->bi',deriv,signal.reshape(B,-1))
                f = np.stack((total(y*e),total(r*e),total(aux[0]*e),total(aux[1]*e)))
                return vec(v,project(f),h)

            def normal(v):
                du, df, dh = split(v)
                shift = np.einsum('bi,bij->bj',dh,deriv).reshape(B,n,16)
                d = G*memory(flat(field @ block(currents(du)) + shift))
                d += df[0][:,index_seg]*y + df[1][:,index_seg]*r + pickup(df)
                return back(d) + vec(du, prior_diag*df, 600*dh)

            spectrum = response * (weights*G**2).mean(axis=1, keepdims=True)
            gram = (spectrum.T @ outer).reshape(-1, L.shape[1], L.shape[1])
            gram *= root[:, :, None]*root[:, None, :]
            blocks = np.linalg.inv(gram + np.eye(L.shape[1]))
            scales = 1/(prior_diag+np.stack([total(weights*b*b) for b in (y,r,*aux)]))
            pose_info = (deriv*block(weights*G**2).reshape(B,1,-1))@deriv.transpose(0,2,1)
            ih = np.linalg.inv(pose_info+600*np.eye(3))

            def scale(d, v):
                return d*(v-((group @ (v*d))/(group @ d))[kind])
            def precondition(v):
                du, df, dh = split(v)
                f = scales*df
                for i in range(2):
                    f[i] = scale(scales[i],df[i])
                return vec(np.einsum('kij,kj->ki', blocks, du.reshape(root.shape)).ravel(),
                           f, np.einsum('bij,bj->bi',ih,dh))

            op = LinearOperator((size,size), matvec=normal, dtype=float)
            M = LinearOperator(op.shape, matvec=precondition, dtype=float)
            rhs = back(residual) - vec(u,prior_diag*params,600*pose)
            delta, _ = cg(op, rhs, M=M, maxiter=iterations, rtol=1e-6)
            du, df, dh = split(delta)
            u += du
            params = project(params+df)
            pose = np.clip(pose+dh,-.10,.10)
            if step == 7:
                break
            field = L + (pose @ jac.reshape(3,-1)).reshape(B,n,-1)
            d = x-(1+params[0][:,index_seg])*observe(u)-pickup(params)
            A = 1+params[1][:,index_seg]
            wa = weights*A
            denom = np.maximum(group @ (wa*A), 1e-12)
            residual = (d-A*reference(d)).reshape(n,-1,16)
            ss = np.sum(residual**2, axis=-1)
            if step < 3:
                precision = 1/np.maximum(noise+(.008,.002,.0005)[step], ss/16)
            else:
                logp = np.log(prior) + 8*np.log(inv) - .5*ss[:, :, None]*inv
                post = np.exp(logp-logp.max(axis=-1, keepdims=True))
                post /= post.sum(axis=-1, keepdims=True)
                precision = (post*inv).sum(axis=-1)
        return np.clip(currents(u), -10., 10.)
