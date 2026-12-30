        # Fit only the predicted trace, then deliver unchanged.
        beams = beams[:1]
        from scipy.optimize import nnls
        n = len(case['couch'])
        size = beams.shape[1]
        group = np.arange(size).reshape(n,-1)
        target, distal, skin = [beams[:,:,case['lab']==i].transpose(1,0,2).copy()
                                for i in range(3)]
        mean = target.mean(1,keepdims=True)
        mat = np.concatenate([(x / np.sqrt(x.shape[-1])).reshape(size,-1)
                              for x in (target, 2.0*(target-mean), .13*distal)],axis=1)
        gram = (mat @ mat.T)/len(beams)
        gram.flat[::size+1] += .0001
        diag = gram.diagonal()
        rhs = 10*mean.mean((1,2))
        rng = np.random.default_rng(777)

        def refit(ids):
            L = np.linalg.cholesky(gram[np.ix_(ids,ids)])
            weights = nnls(L.T, np.linalg.solve(L,rhs[ids]))[0]
            return -weights @ rhs[ids], weights

        def relax():
            ids = rng.choice(group.shape[1],n)+group[:,0]
            w = np.zeros(n)
            for sweep in range(22):
                old = ids.copy()
                for j in rng.permutation(n):
                    cols = group[j]
                    w[j] = 0
                    corr = np.maximum(rhs[cols]-gram[cols[:,None],ids] @ w,0.)
                    u = corr/diag[cols]
                    k = np.argmax(corr*u)
                    ids[j] = cols[k]
                    w[j] = u[k]
                val,w = refit(ids)
                if np.array_equal(ids,old):
                    break
            return val,ids,w

        from scipy.optimize import minimize
        def finish(state):
            _, ids, w = state
            a = target[ids].reshape(n,-1)
            b = distal[ids].reshape(n,-1)
            s = skin[ids].reshape(n,-1)
            delta = (target[ids]-mean[ids]).reshape(n,-1)
            def f(u):
                dose = u @ a
                outside = u @ b
                components = [(np.minimum(dose-9.5,0),a, .085),
                              (np.maximum(dose-10.45,0),a,.062),
                              (u @ delta,delta,.085),
                              (outside,b,3.8)]
                g = np.zeros_like(u)
                cost = 0.
                for e,m,tol in components:
                    scale = 1/(tol**2*len(e))
                    loss = scale*(e@e)
                    cost += loss**4
                    g += 8*loss**3*scale*(m @ e)
                for e,m in ((np.maximum(u @ s - 9.9,0),s),
                            (np.maximum(outside - 7.5,0),b)):
                    cost += 3*(e@e)
                    g += 6*(m @ e)
                return cost,g
            res = minimize(f,w,method='L-BFGS-B',jac=True,bounds=[(0.,2.5)]*n,
                           options=dict(maxiter=200, ftol=1.e-10, maxcor=18))
            return res.fun,ids,res.x

        val,ids,w = min([finish(relax()) for _ in range(10)],key=lambda x:x[0])
        return ids,w
