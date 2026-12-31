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

        def observe(u):
            y = L @ currents(u)
            return (1-tap)*y + tap*y.ravel()[index].reshape(x.shape)

        def adjoint(r):
            # Accumulate every clamped delay at t=0.
            back = np.bincount(index, (tap*r).ravel(), minlength=x.size)
            y = L.T @ ((1-tap)*r + back.reshape(x.shape))
            return (root*dct(y, norm='ortho')[:, bands].T).ravel()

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
        # Alternating calibration and current estimation. Fit both couplings
        # with segment-specific regularized bivariate regression.
        size = root.size
        for step, iterations in enumerate((35, 40, 55, 70, 85, 100, 105, 105, 105, 105, 105, 105)):
            weights = np.repeat(live * precision, 16, axis=1)
            G, A = g[:,index_seg], a[:,index_seg]
            wa = weights*A
            denom = np.maximum(group @ (wa*A), 1e-12)
            def reference(y):
                return ((group @ (wa*y))/denom)[kind]

            def back(d):
                return adjoint(G*weights*(d-A*reference(d)))
            def normal(v):
                return v + back(G*observe(v))
            spectrum = response * (weights*G**2).mean(axis=1, keepdims=True)
            gram = (spectrum.T @ outer).reshape(-1, L.shape[1], L.shape[1])
            gram *= root[:, :, None]*root[:, None, :]
            blocks = np.linalg.inv(gram + np.eye(L.shape[1]))
            def precondition(v):
                return np.einsum('kij,kj->ki', blocks, v.reshape(root.shape)).ravel()
            op = LinearOperator((size,size), matvec=normal, dtype=float)
            M = LinearOperator(op.shape, matvec=precondition, dtype=float)
            u, _ = cg(op, back(x), x0=u, M=M, maxiter=iterations, rtol=1e-6)
            y = observe(u)
            r = reference(x-G*y)
            xx = total(weights*y*y)+44
            rr = total(weights*r*r)+155
            xr = total(weights*y*r)
            dz = weights*(x-y-r)
            xy = total(y*dz)
            ry = total(r*dz)
            g = 1+centered(np.clip((rr*xy-xr*ry)/(xx*rr-xr*xr),-.53,.53))
            a = 1+centered(np.clip((xx*ry-xr*xy)/(xx*rr-xr*xr),-.4,.4))
            if step == 11:
                break
            d = x-g[:,index_seg]*observe(u)
            A = a[:,index_seg]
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
