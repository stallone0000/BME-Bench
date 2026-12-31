from pathlib import Path
s=(Path(__file__).parent/'previous/solution/spatial.inc').read_text()
s=s[:s.index('        def observe')] + '''        def memory(y):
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

''' + s[s.index('        if not L.any()'):]
s=s[:s.index('        size = root')] + '''        # The lead matrix is different in each block. The delayed path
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
''' + s[s.index('            wa = weights*A',s.index('            if step == 6:')):]
Path('solution/spatial.inc').write_text(s)
