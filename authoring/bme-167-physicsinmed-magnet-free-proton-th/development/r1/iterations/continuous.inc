        from scipy.optimize import nnls, minimize
        n, g = case['gates'].shape
        r = case['ranges'].shape[1]
        scenarios, k, _ = beams.shape
        group = np.arange(k).reshape(n,-1)
        live = case['live'].T.astype(float)
        stage = case['stage']
        def block(label):
            raw = beams[:,:,case['lab']==label].transpose(1,0,2).copy()
            raw *= np.repeat(live,g*r,axis=0)[:,:,None]
            return raw
        target = block(0)
        A = target.reshape(k,-1)
        D = (target-target.mean(1,keepdims=True)).reshape(k,-1)
        B = block(1).reshape(k,-1)
        E = block(2).reshape(k,-1)
        progress = np.array([stage<=p for p in range(2)]).T.astype(float)
        # First-order excess heat post-pulse, including all common ancestors.
        times = (case['origin'][:,None,None]+case['gates'][:,:,None]+
                 case['delay'][:,None,:]+case['dwell'][:,None,None]).ravel()
        loss = np.tile(case['loss'],(1,g)).ravel()
        paths = (live @ live.T > 0)
        def thermal(ids):
            dt = times[ids,None]-times[ids]
            return np.exp(-np.maximum(dt,0.)/28000.)*(paths & (dt>=0))*loss[ids]
        rng = np.random.default_rng(5163)
        if n<4:
            return group[:,0], np.ones(n)
        goals = np.array([.40,.10,4.1,.55,5.])
        power = 5
        gram = (A @ A.T + 5.*(D @ D.T))/A.shape[1] + .014*(B @ B.T)/B.shape[1]
        rhs = 10*A.mean(1)
        p = np.repeat(progress,g*r,axis=0)
        gram += .30*((p @ p.T)*(A @ A.T))/A.shape[1]
        rhs += .30*(p @ np.array([10/3,20/3]))*A.mean(1)
        gram.flat[::k+1] += .0006*loss**2*live.sum(1).repeat(g*r)/scenarios + 1.e-6
        diag = gram.diagonal()

        def refit(ids):
            L = np.linalg.cholesky(gram[np.ix_(ids,ids)])
            weights = nnls(L.T,np.linalg.solve(L,rhs[ids]))[0]
            return -weights @ rhs[ids], weights

        def relax():
            ids = group[:,0]+rng.integers(g*r,size=n)
            w = np.zeros(n)
            for sweep in range(18):
                old = ids.copy()
                for j in rng.permutation(n):
                    cols = group[j]
                    w[j] = 0.
                    corr = np.maximum(rhs[cols]-gram[cols[:,None],ids] @ w,0.)
                    u = corr/diag[cols]
                    pick = np.argmax(corr*u)
                    ids[j] = cols[pick]
                    w[j] = u[pick]
                val,w = refit(ids)
                if np.array_equal(ids,old):
                    break
            return val,ids,w

        def improve(state):
            val,ids,w = state
            for it in range(85):
                active = np.flatnonzero(w>1e-8)
                a = ids[active]
                inv = np.linalg.inv(gram[np.ix_(a,a)])
                proj = inv @ gram[a]
                rr = rhs - w[active] @ gram[a]
                var = diag - np.einsum('ij,ij->j',proj,gram[a])
                h = np.zeros(n)
                h[active] = 1/inv.diagonal()
                v = np.zeros_like(group, dtype=float)
                v[active] = np.take_along_axis(proj,group[active],axis=1)
                curvature = var+(h[:,None]*v**2).ravel()
                residual = rr+((w*h)[:,None]*v).ravel()
                gain = np.maximum(residual,0.)**2/np.maximum(curvature,1.e-9)
                gain -= np.repeat(w*w*h,g*r)
                gain[ids] = 0
                for col in np.argsort(-gain)[:28]:
                    if gain[col]<1e-8:
                        return val,ids,w
                    trial = ids.copy()
                    trial[col//(g*r)] = col
                    score,new = refit(trial)
                    if score < val-1.e-8:
                        val,ids,w = score,trial,new
                        break
                else:
                    break
            return val,ids,w

        def finish(state):
            _,ids,w = state
            a,d,b,e = (x[ids] for x in (A,D,B,E))
            H = thermal(ids)
            def objective(u):
                cost = 0.
                grad = np.zeros(n)
                dose = u@a
                distal = u@b
                for m,res,goal in ((a,dose-10,goals[0]),(d,u@d,goals[1]),(b,distal,goals[2])):
                    scale = 1/(len(res)*goal**2)
                    value = (res@res)*scale
                    cost += value**power
                    grad += 2*power*value**(power-1)*scale*(m@res)
                checkpoint = (progress.T*u)@a - np.array([[10/3],[20/3]])
                scale = 1/(checkpoint.size*goals[3]**2)
                value = np.sum(checkpoint**2)*scale
                cost += value**power
                grad += 2*power*value**(power-1)*scale*np.sum(progress*(a@checkpoint.T),axis=1)
                q = H@u/goals[4]
                cost += .1*np.sum(q**24)
                grad += 2.4*(q**23@H)/goals[4]
                for m,over in ((a,dose-11.2),(b,distal-7.65),(e,u@e-9.9)):
                    z = np.maximum(over,0.)
                    cost += 2*(z@z)
                    grad += 4*(m@z)
                return cost,grad
            res = minimize(objective,w,method='L-BFGS-B',jac=True,bounds=[(0.,2.5)]*n,
                           options=dict(maxiter=280,ftol=1.e-11,maxcor=25))
            return res.fun,ids,res.x

        best = min((finish(improve(relax())) for _ in range(2)),key=lambda x:x[0])
        return best[1:]
