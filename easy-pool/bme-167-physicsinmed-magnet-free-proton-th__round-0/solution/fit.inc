        from scipy.optimize import nnls
        n = len(case['couch'])
        size = beams.shape[1]
        group = np.arange(size).reshape(n,-1)
        target, distal, skin = [beams[:,:,case['lab']==i].transpose(1,0,2).copy()
                                for i in range(3)]
        mean = target.mean(1,keepdims=True)

        def quadratic_model(distal_weight, motion_weight=2.0):
            mat = np.concatenate([(x / np.sqrt(x.shape[-1])).reshape(size,-1)
                                  for x in (target, motion_weight*(target-mean), distal_weight*distal)],axis=1)
            gram = (mat @ mat.T)/len(beams)
            gram.flat[::size+1] += .0001
            return gram, gram.diagonal()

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

        def improve(state):
            val,ids,w = state
            # Project alternatives onto the complement of the active fluences.
            for it in range(120):
                active = np.flatnonzero(w>1e-8)
                inv = np.linalg.inv(gram[np.ix_(ids[active],ids[active])])
                a = ids[active]
                proj = inv @ gram[a]
                rr = rhs - w[active] @ gram[a]
                var = diag - np.einsum('ij,ij->j',proj,gram[a])
                h = np.zeros(n)
                h[active] = 1/inv.diagonal()
                v = np.zeros(size)
                v[group[active]] = np.take_along_axis(proj,group[active],axis=1)
                curvature = var+(h[:,None]*v.reshape(n,-1)**2).ravel()
                residual = rr+((w*h)[:,None]*v.reshape(n,-1)).ravel()
                gain = np.maximum(residual,0.)**2/np.maximum(curvature,1.e-9)
                gain -= np.repeat(w*w*h,group.shape[1])
                gain[ids] = 0
                found = False
                for k in np.argsort(-gain)[:36]:
                    if gain[k]<1e-8:
                        break
                    j = k//group.shape[1]
                    trial = ids.copy()
                    trial[j] = k
                    score,new = refit(trial)
                    if score < val-1.e-8:
                        val,ids,w = score,trial,new
                        found = True
                        break
                if not found:
                    break
            return val,ids,w

        from scipy.optimize import minimize
        cold_scale, motion_scale, distal_scale = .085, .085, 3.8
        skin_knee, distal_knee, power = 9.9, 7.5, 4

        def finish(state,iterations=200):
            _, ids, w = state
            a = target[ids].reshape(n,-1)
            b = distal[ids].reshape(n,-1)
            s = skin[ids].reshape(n,-1)
            delta = (target[ids]-mean[ids]).reshape(n,-1)
            def f(u):
                dose = u @ a
                outside = u @ b
                components = [(np.minimum(dose-9.5,0),a, cold_scale),
                              (np.maximum(dose-10.45,0),a,.062),
                              (u @ delta,delta,motion_scale),
                              (outside,b,distal_scale)]
                g = np.zeros_like(u)
                cost = 0.
                for e,m,tol in components:
                    scale = 1/(tol**2*len(e))
                    loss = scale*(e@e)
                    cost += loss**power
                    g += 2*power*loss**(power-1)*scale*(m @ e)
                for e,m in ((np.maximum(u @ s - skin_knee,0),s),
                            (np.maximum(outside - distal_knee,0),b)):
                    cost += 3*(e@e)
                    g += 6*(m @ e)
                return cost,g
            res = minimize(f,w,method='L-BFGS-B',jac=True,bounds=[(0.,2.5)]*n,
                           options=dict(maxiter=iterations, ftol=1.e-10, maxcor=18))
            return res.fun,ids,res.x

        # Use the gradient of the full dose objectives to rank joint changes
        # to a reservation and its neighbours' continuous intensities.
        def refine(state):
            val,ids,w = state
            T = target.reshape(size,-1)
            O = distal.reshape(size,-1)
            D = (target-mean).reshape(size,-1)
            S = skin.reshape(size,-1)
            for it in range(28):
                d = w @ T[ids]
                o = w @ O[ids]
                grad = np.zeros(size)
                scale = 0.
                for e,m,tol in [(np.minimum(d-9.5,0),T,cold_scale),
                                (np.maximum(d-10.45,0),T,.062),
                                (w @ D[ids],D,motion_scale),(o,O,distal_scale)]:
                    k = power*((e@e)/len(e)/tol**2)**(power-1)/tol**2
                    grad += (k/len(e))*(m @ e)
                    if m is T:
                        scale += k*.17
                grad += 3*(S @ np.maximum(w @ S[ids]-skin_knee,0) + O @ np.maximum(o-distal_knee,0))
                active = np.flatnonzero(w>1.e-5)
                a = ids[active]
                inv = np.linalg.inv(gram[np.ix_(a,a)])
                proj = inv @ gram[a]
                rr = -grad/max(scale, 1.e-12)
                var = diag - np.einsum('ij,ij->j',proj,gram[a])
                h = np.zeros(n)
                h[active] = 1/inv.diagonal()
                v = np.zeros(size)
                v[group[active]] = np.take_along_axis(proj,group[active],axis=1)
                curvature = var+(h[:,None]*v.reshape(n,-1)**2).ravel()
                residual = rr+((w*h)[:,None]*v.reshape(n,-1)).ravel()
                u = np.maximum(residual,0.)/np.maximum(curvature,1.e-9)
                gain = u*residual-np.repeat(w*w*h,group.shape[1])
                gain[ids] = 0
                for k in np.argsort(-gain)[:8]:
                    if gain[k]<1.e-9:
                        break
                    j = k//group.shape[1]
                    trial = ids.copy()
                    trial[j] = k
                    new = w.copy()
                    new[active] -= proj[:,k]*u[k]
                    if h[j]:
                        p = np.searchsorted(active,j)
                        new[active] -= inv[:,p]*(new[j]*h[j])
                    new[j] = u[k]
                    score,_,new = finish((0,trial,new),55)
                    if score < val-1.e-5:
                        val,ids,w = finish((score,trial,new))
                        break
                else:
                    break
                if gain[k]<1.e-9:
                    break
            return val,ids,w

        def worst_ratio(state):
            _, ids, w = state
            d = w @ target[ids].reshape(n,-1)
            o = w @ distal[ids].reshape(n,-1)
            m = w @ (target[ids]-mean[ids]).reshape(n,-1)
            return max(np.sqrt(np.mean(e**2))/limit for e,limit in (
                (np.minimum(d-9.5,0), .090), (np.maximum(d-10.45,0), .060),
                (m, .085), (o, 5.10)))

        # Revisit tight plans with a different target/distal tradeoff in the
        # quadratic search. Compare delivered doses under the full model.
        gram, diag = quadratic_model(.13)
        best = refine(min((finish(improve(relax())) for _ in range(5)),
                          key=lambda state: state[0]))
        for distal_weight, motion_weight in ((.095, 2.0), (.11, 2.8)):
            if worst_ratio(best) <= .84:
                break
            gram, diag = quadratic_model(distal_weight, motion_weight)
            for _ in range(5):
                candidate = refine(finish(improve(relax())))
                best = min(best, candidate, key=worst_ratio)
                if worst_ratio(best) <= .84:
                    break

        # Near a limit, approximate the maximum error more closely and
        # redistribute fluence using the remaining peak-dose allowance.
        if worst_ratio(best) > .85:
            cold_scale, motion_scale, distal_scale = .090, .090, 4.6
            skin_knee, distal_knee, power = 10.15, 7.8, 7
            best = min(best, refine(finish(best)), key=worst_ratio)
        return best[1:]
