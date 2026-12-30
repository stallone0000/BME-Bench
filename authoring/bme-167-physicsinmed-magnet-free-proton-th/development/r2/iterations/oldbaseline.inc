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

        # A row has a unique history even when it is shared by several paths.
        beta = np.tile(case['beta'],(1,g)).ravel()
        fill = case['fill']
        capacity = int(case['capacity'][0])
        nodes = []
        node_id = np.zeros(n,int)
        for key in np.unique(np.column_stack([stage,live]),axis=0):
            rows = np.flatnonzero((stage==key[0]) & np.all(live==key[1:],axis=1))
            node_id[rows] = len(nodes)
            nodes.append(rows)
        incidence = live[[rows[0] for rows in nodes]]
        passes = np.array([stage[rows[0]] for rows in nodes])
        ancestors = (incidence@incidence.T>0) & (passes[:,None]>=passes)
        design = ancestors[:,node_id].astype(float)
        supply = (design@fill).astype(int)
        reserve = np.zeros(len(nodes),int)
        for i,rows in enumerate(nodes):
            kids = np.flatnonzero(ancestors[:,i] & (passes==passes[i]+1))
            if len(kids):
                reserve[i] = capacity-max(fill[nodes[j][0]] for j in kids)
        low,high = (supply-reserve)/8,supply/8
        forms = [AT,DT,BT,PT]
        linear = np.array([rhsA,np.zeros(k),np.zeros(k),rhsP])
        constants = np.array([100.,0.,0.,250/9])
        goals = np.array([.42,.10,4.22,.40,3.06])
        unit = goals[:4]**2
        power = 7
        def matrices(ids):
            H = thermal(ids)
            pre = H.copy()
            np.fill_diagonal(pre,0.)
            return H,pre*beta[ids,None]
        def parts(ids):
            return np.array([m[np.ix_(ids,ids)] for m in forms]),linear[:,ids]
        def finish(state):
            _,ids,x = state
            H,L = matrices(ids)
            m,b = parts(ids)
            w = np.clip(x*1.18,0.,2.5)
            def obj(u):
                f = np.exp(-(L@u))
                z = f*u
                grad = m@z-b
                v = np.maximum((constants+(grad-b)@z)/unit,0.)
                dz = (2*power*v**(power-1)/unit)@grad
                h = (H@u)/goals[4]
                value = np.sum(v**power)+.07*np.sum(h**22)
                du = dz*f-(dz*z)@L+(1.54/goals[4])*(h**21@H)
                q = design@u
                diff = q-np.clip(q,low,high)
                return value+penalty*(diff@diff), du+2*penalty*(diff@design)
            for penalty in (3.,160.):
                res = minimize(obj,w,method='L-BFGS-B',jac=True,bounds=[(0.,2.5)]*n,
                              options=dict(maxiter=180,ftol=2.e-10,maxcor=22))
                w = res.x
            return res.fun,ids,w

        def quotas(w):
            spent = np.rint(np.clip(design@w,low,high)*8).astype(int)
            return np.rint(np.linalg.solve(ancestors.astype(float),spent)).astype(int)

        def score(v,h):
            return np.sum((v/unit)**power,axis=-1)+.07*np.sum((h/goals[4])**22,axis=-1)
        def evaluate(ids,w):
            H,L = matrices(ids)
            z = w*np.exp(-(L@w))
            m,b = parts(ids)
            v = constants+(m@z-2*b)@z
            return score(v,H@w)


        def allocate(state):
            # Minimum squared rounding error subject to every branch balance.
            _,ids,w = state
            q = np.rint(w*8).astype(int)
            for rows,total in zip(nodes,quotas(w)):
                gap = total-q[rows].sum()
                while gap:
                    d = int(np.sign(gap))
                    free = rows[q[rows]<20] if d>0 else rows[q[rows]>0]
                    j = free[(d*(w[free]*8-q[free])).argmax()]
                    q[j] += d
                    gap -= d
            return ids,q/8.

        def repair(plan):
            # Revisit gate and range with frozen thermal transmission,
            # re-evaluating exact heat and nonlinear score after each sweep.
            ids,w = plan
            ids = ids.copy()
            for _ in range(4):
                _,L = matrices(ids)
                z = w*np.exp(-(L@w))
                for i in rng.permutation(n):
                    cols = group[i]
                    if w[i]==0: continue
                    z[i] = 0.
                    c = rhs[cols]-gram[cols[:,None],ids]@z
                    pre = (L[i]@w)/beta[ids[i]]
                    y = w[i]*np.exp(-beta[cols]*pre*np.exp((times[ids[i]]-times[cols])/28000))
                    j = (y*(2*c-diag[cols]*y)).argmax()
                    ids[i],z[i] = cols[j],y[j]
                yield ids.copy(),w

        options = []
        for _ in range(6):
            state = finish(relax())
            plan = allocate(state)
            options.append(plan)
            options.extend(repair(plan))
        return min(options,key=lambda plan:evaluate(*plan))
