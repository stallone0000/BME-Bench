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
        goals = np.array([.455,.098,4.66,.465,2.78])
        power = 10
        # Assemble the four dose forms, exploiting zero cross-branch overlap.
        owner = np.repeat(np.arange(n),g*r)
        AT = np.zeros((k,k))
        BT = np.zeros_like(AT)
        for s in range(scenarios):
            j = np.flatnonzero(live[owner,s])
            a = target[j,s]
            b = B.reshape(k,scenarios,-1)[j,s]
            AT[np.ix_(j,j)] += a@a.T/A.shape[1]
            BT[np.ix_(j,j)] += b@b.T/B.shape[1]
        avg = target.mean(1)
        DT = AT - avg@avg.T/avg.shape[1]
        p = progress[owner]
        PT = .5*AT*(p @ p.T)
        rhsA = 10*A.mean(1)
        rhsP = .5*(p @ np.array([1/3,2/3]))*rhsA
        gram = AT + 8*DT + .012*BT + .65*PT
        rhs = rhsA + .65*rhsP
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
                cost += .1*np.sum(q**30)
                grad += 3.0*(q**29@H)/goals[4]
                for m,over in ((a,dose-11.2),(b,distal-7.65),(e,u@e-9.9)):
                    z = np.maximum(over,0.)
                    cost += 2*(z@z)
                    grad += 4*(m@z)
                return cost,grad
            res = minimize(objective,w,method='L-BFGS-B',jac=True,bounds=[(0.,2.5)]*n,
                           options=dict(maxiter=280,ftol=1.e-11,maxcor=25))
            return res.fun,ids,res.x


        def repair(state):
            # Cyclic integer box minimization, allowing gate and range changes.
            _,ids,w = state
            w = np.rint(w*8)/8
            for _ in range(18):
                changes = 0
                for j in rng.permutation(n):
                    cols = group[j]
                    old = w[j]
                    w[j] = 0.
                    c = rhs[cols]-gram[cols[:,None],ids] @ w
                    u = np.clip(np.rint(8*c/diag[cols])/8,0,2.5)
                    i = np.argmax(u*(2*c-diag[cols]*u))
                    changes += old!=u[i] or ids[j]!=cols[i]
                    ids[j],w[j] = cols[i],u[i]
                if changes==0: break
            return ids,w

        def score(ids,w):
            a,d,b = (x[ids] for x in (A,D,B))
            cp = (progress.T*w)@a - np.array([[10/3],[20/3]])
            values = [np.mean(z**2) for z in (w@a-10,w@d,w@b,cp)]
            return sum((values/goals[:4]**2)**power)+.1*np.sum((thermal(ids)@w/goals[4])**30)

        options = []
        for _ in range(8):
            plan = finish(relax())
            options.append((plan[1].copy(),np.rint(plan[2]*8)/8))
            options.append(repair(plan))
        return min(options,key=lambda pair:score(*pair))
