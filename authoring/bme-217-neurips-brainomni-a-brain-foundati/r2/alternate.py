from pathlib import Path
c=Path(__file__).parent.parent/'a-controls'
s=Path('solution/spatial.inc').read_text()
s=s[:s.index('        size = root')] + '''        # Block coordinate descent on currents, range calibration and motion.
        def pickup(w):
            return w[2][:,index_seg]*aux[0] + w[3][:,index_seg]*aux[1]

        for step in range(12):
            weights = np.repeat(live * precision, 16, axis=1)
            G, A = 1+params[0][:,index_seg], 1+params[1][:,index_seg]
            wa = weights*A
            denom = np.maximum(group @ (wa*A), 1e-12)
            def reference(y):
                return ((group @ (wa*y))/denom)[kind]

            field = L + (pose @ jac.reshape(3,-1)).reshape(B,n,-1)
            def back(d):
                return adjoint(G*weights*(d-A*reference(d)))[0]
            def normal(v):
                return v + back(G*observe(v))
            spectrum = response * (weights*G**2).mean(axis=1, keepdims=True)
            gram = (spectrum.T @ outer).reshape(-1, L.shape[1], L.shape[1])
            gram *= root[:, :, None]*root[:, None, :]
            blocks = np.linalg.inv(gram + np.eye(L.shape[1]))
            def precondition(v):
                return np.einsum('kij,kj->ki', blocks, v.reshape(root.shape)).ravel()
            op = LinearOperator((root.size,root.size), matvec=normal, dtype=float)
            M = LinearOperator(op.shape, matvec=precondition, dtype=float)
            u, _ = cg(op,back(x-pickup(params)),x0=u,M=M,maxiter=45,rtol=1e-6)
            if step==11:
                break

            # Weighted ridge regression for the four interval paths.
            y = observe(u)
            r = reference(x-G*y-pickup(params))
            X = np.stack((y,r,*np.broadcast_to(aux[:,None,:],(2,n,T))),axis=-1)
            for e,(lo,hi) in enumerate(zip(cuts,cuts[1:])):
                t = slice(16*lo,16*hi)
                wX = (weights[:,t,None]*X[:,t]).transpose(0,2,1)
                info = wX@X[:,t]+np.diag(prior_diag.ravel())
                rhs = wX@(x-y-r)[:,t,None]
                params[:,:,e] = np.linalg.solve(info,rhs)[:,:,0].T
            for j in (0,1):
                params[j] = centered(params[j])
            G, A = 1+params[0][:,index_seg], 1+params[1][:,index_seg]
            wa = weights*A
            denom = np.maximum(group @ (wa*A), 1e-12)
            residual = x-G*y-pickup(params)
            residual -= A*reference(residual)
            # Local linear movement estimate at the new currents and gains.
            motion = np.stack([block(G*memory(f)) for f in jac@currents(u)],axis=1).reshape(B,3,-1)
            W = motion*block(weights).reshape(B,1,-1)
            rhs = W@block(residual).reshape(B,-1,1) - 600*pose[:,:,None]
            shift = np.linalg.solve(W@motion.transpose(0,2,1)+600*np.eye(3),rhs)
            pose = np.clip(pose+shift[:,:,0],-.10,.10)
''' + s[s.index('            field = L',s.index('            if step == 7:')):]
(c/'strong_competent_baseline/spatial.inc').write_text(s)
