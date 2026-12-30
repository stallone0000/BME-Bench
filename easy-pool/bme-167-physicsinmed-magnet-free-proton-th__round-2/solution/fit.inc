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
        B = block(1).reshape(k,-1)
        progress = np.array([stage<=p for p in range(2)]).T.astype(float)
        # First-order excess heat post-pulse, including all common ancestors.
        times = (case['origin'][:,None,None]+case['gates'][:,:,None]+
                 case['delay'][:,None,:]+case['dwell'][:,None,None]).ravel()
        loss = np.tile(case['loss'],(1,g)).ravel()
        paths = (live @ live.T > 0)
        def thermal(ids):
            dt = times[ids,None]-times[ids]
            return np.exp(-np.maximum(dt,0.)/28000.)*(paths & (np.arange(n)[:,None]>=np.arange(n)))*loss[ids]
        rng = np.random.default_rng(5163)
        if n<4:
            return group[:,0], np.ones(n)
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
        gram = AT + 11*DT + .012*BT + .65*PT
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

        def improve(state):
            val,ids,w = state
            for it in range(60):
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
        for i in reversed(range(len(nodes))):
            kids = np.flatnonzero(ancestors[:,i] & (passes==passes[i]+1))
            if len(kids):
                reserve[i] = max(0,min(min(capacity,20*len(nodes[j])+reserve[j])
                                      -int(fill[nodes[j][0]]) for j in kids))
        low,high = (supply-reserve)/8,supply/8
        forms = [AT,DT,BT,PT]
        linear = np.array([rhsA,np.zeros(k),np.zeros(k),rhsP])
        constants = np.array([100.,0.,0.,250/9])
        goals = np.array([.410,.078,4.18,.353,3.13])
        unit = goals[:4]**2
        power = 9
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
                value = np.sum(v**power)+.07*np.sum(h**30)
                du = dz*f-(dz*z)@L+(2.1/goals[4])*(h**29@H)
                q = design@u
                diff = q-np.clip(q,low,high)
                smooth = max(value,1.e-16)**(1/power)
                return smooth+penalty*(diff@diff), du*(smooth/(power*max(value,1.e-16)))+2*penalty*(diff@design)
            for penalty in (.4,18.):
                res = minimize(obj,w,method='L-BFGS-B',jac=True,bounds=[(0.,2.5)]*n,
                              options=dict(maxiter=180,ftol=2.e-10,maxcor=22))
                w = res.x
            return res.fun,ids,w

        def quotas(w):
            spent = np.rint(np.clip(design@w,low,high)*8).astype(int)
            amount = np.zeros(len(nodes),int)
            for i,rows in enumerate(nodes):
                previous = ancestors[i]@amount
                amount[i] = np.clip(spent[i]-previous,0,20*len(rows))
            return amount

        def quantize(state):
            _,ids,w = state
            budgets = quotas(w)
            # Triangular search over errors after differentiating the entire
            # transmission history. Close each node at its exact integer sum.
            H,L = matrices(ids)
            J = np.exp(-(L@w))[:,None]*(np.eye(n)-w[:,None]*L)
            mat = J.T@gram[np.ix_(ids,ids)]@J + .0005*H.T@H
            order = np.concatenate(nodes)
            upper = np.linalg.cholesky(mat[np.ix_(order,order)]).T
            pool = np.zeros((1,n))
            cost = np.zeros(1)
            j = n
            for node in range(len(nodes)-1,-1,-1):
                left = np.full(len(cost),budgets[node])
                for count in reversed(range(len(nodes[node]))):
                    j -= 1
                    i = order[j]
                    residual = pool @ upper[j]
                    guess = (w[i]-residual/upper[j,j])*8
                    q = np.rint(guess[:,None]).astype(int)+np.arange(-1,2)
                    q = np.clip(q,np.maximum(0,left-20*count)[:,None],np.minimum(20,left)[:,None])
                    valid = np.ones(q.shape,bool)
                    valid[:,1:] = np.diff(q,axis=1)>0
                    opts = q/8 - w[i]
                    score = cost[:,None]+(residual[:,None]+upper[j,j]*opts)**2
                    ok = np.flatnonzero(valid)
                    take = ok[np.argsort(score.ravel()[ok])[:160]]
                    pool = pool[take//3]
                    pool[:,j] = opts.ravel()[take]
                    cost = score.ravel()[take]
                    left = left[take//3]-q.ravel()[take]
            return ids.copy(),np.rint(8*(w+pool[0,np.argsort(order)]))/8

        def score(v,h):
            return np.sum((v/unit)**power,axis=-1)+.07*np.sum((h/goals[4])**30,axis=-1)
        def evaluate(ids,w):
            H,L = matrices(ids)
            z = w*np.exp(-(L@w))
            m,b = parts(ids)
            v = constants+(m@z-2*b)@z
            return score(v,H@w)

        donors,receivers = np.where((node_id[:,None]==node_id)&~np.eye(n,dtype=bool))
        diagforms = np.array([m.diagonal() for m in forms])
        def polish(plan,paired=False):
            ids,w = plan
            # Screen pairs of compensating changes with the immediate dose
            # change, then recompute all affected downstream transmissions.
            for step in range(5 if paired else 22):
                H,L = matrices(ids)
                heat = H@w
                z = w*np.exp(-(L@w))
                m,b = parts(ids)
                v = constants+(m@z-2*b)@z
                base = score(v,heat)
                cols = np.arange(k)
                old = ids[owner]
                pre = heat-loss[ids]*w
                span = np.exp((times[old]-times)/28000.)
                gain = np.exp(-beta*pre[owner]*span)
                gradient = np.array([a[ids].T@z for a in forms])-linear
                cross = np.array([a[cols,old] for a in forms])
                tangent = np.maximum(v/unit,.001)**(power-1)/unit
                def rank(delta):
                    new = (w[owner]+delta)*gain
                    prev = z[owner]
                    dv = (2*(gradient*new-gradient[:,old]*prev)+diagforms*new**2+
                          diagforms[:,old]*prev**2-2*cross*new*prev)
                    return (tangent@dv).reshape(n,-1)
                solo = rank(0.).ravel()
                solo[ids] = np.inf
                ix = np.argsort(solo)[:125]
                if paired:
                    ix = np.flatnonzero((ids[owner]!=cols)&(w[owner]>0))
                src,dst = donors,receivers
                ok = (w[src]>0)&(w[dst]<2.5)
                src,dst = src[ok],dst[ok]
                choices = []
                for delta,rows in ((-.125,src),(.125,dst)):
                    ranks = rank(delta)
                    best = np.argsort(ranks,axis=1)[:,:3]
                    choices.append(np.column_stack([group[:,0,None]+best,ids])[rows])
                x,y = choices
                # Include a no-change second pulse for a single replacement.
                a = np.r_[ix,np.repeat(x,4,axis=1).ravel()]
                other = (owner[ix]+1)%n
                b2 = np.r_[ids[other],np.tile(y,(1,4)).ravel()]
                p,q = owner[a],owner[b2]
                delta = np.where(np.arange(len(a))<len(ix),0.,.125)
                if paired:
                    top = np.argsort(solo)[:165]
                    l,r2 = np.triu_indices(len(top),1)
                    ix0,ix = ix,top
                    valid = owner[ix[l]]!=owner[ix[r2]]
                    a,b2 = np.r_[a,ix[l[valid]]],np.r_[b2,ix[r2[valid]]]
                    delta = np.r_[delta,np.zeros(valid.sum())]
                    p,q = owner[a],owner[b2]
                    ix = ix0
                u,t = w[p]-delta,w[q]+delta
                za,zb = u*gain[a],t*gain[b2]
                def quick(A,g1):
                    # Immediate two-column change including their cross term.
                    x,y = ids[p],ids[q]
                    da,db = z[p],z[q]
                    return (2*(g1[a]*za+g1[b2]*zb-g1[x]*da-g1[y]*db)+
                        A[a,a]*za**2+A[b2,b2]*zb**2+A[x,x]*da**2+A[y,y]*db**2+
                        2*(A[a,b2]*za*zb+A[x,y]*da*db-A[a,x]*za*da-A[b2,y]*zb*db
                           -A[a,y]*za*db-A[b2,x]*zb*da))
                dv = np.array([quick(A,g1) for A,g1 in zip(forms,gradient)]).T
                rank2 = np.sum(((v+dv)/unit)**power,axis=1)
                keep = np.r_[:len(ix), len(ix)+np.argsort(rank2[len(ix):])[:(1200 if paired else 115)]]
                a,b2,p,q,u,t = (arr[keep] for arr in (a,b2,p,q,u,t))
                ii = np.arange(len(p))
                def shift(c,i,new):
                    return H[:,i].T*((loss[c]*new/span[c]/loss[ids[i]]-w[i])[:,None])
                h = heat+shift(a,p,u)+shift(b2,q,t)
                f = np.broadcast_to(w,h.shape).copy()
                cur = np.broadcast_to(ids,h.shape).copy()
                for c,i,new in ((a,p,u),(b2,q,t)):
                    # Correct diagonal deposit and changed sampling instant.
                    h[ii,i] = (h[ii,i]-new*loss[c]/span[c])*span[c]+new*loss[c]
                    f[ii,i],cur[ii,i] = new,c
                actual = f*np.exp(-beta[cur]*(h-f*loss[cur]))
                za,zb = actual[ii,p].copy(),actual[ii,q].copy()
                actual[ii,p] = actual[ii,q] = 0.
                def exact(A,M,lin,lin_all):
                    r = actual@M-2*lin
                    return (np.einsum('ij,ij->i',r,actual)+
                        za*(A[a,a]*za-2*lin_all[a]+
                            2*np.einsum('ij,ij->i',A[a[:,None],ids],actual))+
                        zb*(A[b2,b2]*zb-2*lin_all[b2]+2*A[a,b2]*za+
                            2*np.einsum('ij,ij->i',A[b2[:,None],ids],actual)))
                values = []
                for A,M,lin,lin_all in zip(forms,m,b,linear):
                    values.append(exact(A,M,lin,lin_all))
                costs = score(constants+np.array(values).T,h)
                i = costs.argmin()
                if costs[i]>=base-1.e-9:
                    break
                ids[p[i]],ids[q[i]] = a[i],b2[i]
                w[p[i]],w[q[i]] = u[i],t[i]
            return ids,w
        # Resolve close competing peaks by reweighting the delivered integer
        # policy. Include the target tail and normal-tissue maxima in selection.
        limits = np.array([.494,.087,5.02,.402,3.97])
        def risk(plan):
            ids,w = plan
            H,L = matrices(ids)
            z = w*np.exp(-(L@w))
            m,b = parts(ids)
            v = constants+(m@z-2*b)@z
            ratios = np.r_[np.sqrt(np.maximum(v,0.)),max(H@w)]/limits
            doses = np.einsum("si,siv->sv",live.T*z,beams[:,ids])
            target = doses[:,case['lab']==0]
            d95 = np.sort(target)[:,::-1][:,int(.95*target.shape[1])].min()
            v95 = (target>=9.5).mean(1).min()
            barriers = np.array([target.max()/13.3, doses[:,case['lab']==1].max()/9.85,
                                 doses[:,case['lab']==2].max()/9.2,
                                 2-d95/7.65,2-v95/.65])
            return ratios,barriers
        def quality(plan):
            ratios,barriers = risk(plan)
            residual = np.maximum(np.r_[ratios,barriers]-.844,0.)
            return (residual@residual, evaluate(*plan))
        candidates = []
        for _ in range(3):
            state = finish(improve(relax()))
            candidate = polish(quantize(state))
            candidates.append(candidate)
            if evaluate(*candidate)<1.15 and quality(candidate)[0]==0.:
                break
        best = min(candidates,key=quality)
        for i in range(3):
            if quality(best)[0]==0.:
                break
            ratios,_ = risk(best)
            goals = .813*limits/(1+1.6*np.maximum(ratios-.816,0.))
            unit = goals[:4]**2
            power = 14
            current = tuple(x.copy() for x in best)
            if i:
                current = quantize(finish((0.,current[0],current[1]/1.18)))
            best = min(best,polish(current),key=quality)
        # If a peak survives a refit, change the active set as well.
        # Reuse the same physical limits for every observation pattern.
        for attempt in range(2):
            if quality(best)[0]==0.:
                break
            goals = .81*limits
            unit = goals[:4]**2
            power = 10
            seed = finish(improve(relax()))
            trial = polish(quantize(seed))
            best = min(best,trial,key=quality)
            if quality(best)[0]==0.:
                break
            ratios,_ = risk(trial)
            goals = goals / (1+np.maximum(0.,ratios-.8))
            unit = goals[:4]**2
            best = min(best,polish(quantize(finish(seed))),key=quality)
        # Allow two simultaneous retimings or range changes without a
        # current transfer. They can couple different branches through a
        # shared ancestor, even when a transfer would be infeasible.
        for step in range(4):
            if quality(best)[0]==0.:
                break
            ratios,_ = risk(best)
            goals = .81*limits/(1+(step+1)*np.maximum(ratios-.824,0.))
            unit = goals[:4]**2
            power = 13
            initial = tuple(x.copy() for x in best)
            if step>=2:
                initial = quantize(finish((0.,best[0],best[1]/1.18)))
            best = min(best,polish(initial,True),key=quality)
        # When reserve is uneven, prioritize the largest relative burdens.
        # Keep the new integer policy only if it reduces the worst one
        # without losing a safety margin.
        ratios,_ = risk(best)
        if min(ratios)<.724 and quality(best)[0]==0.:
            goals = .8*limits*np.maximum(1.,(.765/ratios)**2)
            unit = goals[:4]**2
            power = 12
            trial = polish(tuple(x.copy() for x in best))
            if quality(trial)[0]==0. and max(risk(trial)[0])<max(ratios):
                best = trial
        # Refit on the active columns for a lower joint safety and dose
        # objective, including nonuniform fluence changes before rounding.
        ratios,_ = risk(best)
        if min(ratios)<.724 and quality(best)[0]==0.:
            # Seek a better motion/thermal compromise by weighting peak
            # heat, distal exposure and motion more heavily in turn.
            for step in range(3):
                goals = .8*limits*np.maximum(1.,(.764/ratios)**(0.6+step*.3))
                unit = goals[:4]**2
                power = 10
                start = (0.,best[0],best[1]/1.18) if step==0 else improve(relax())
                trial = polish(quantize(finish(start)),True)
                updated,_ = risk(trial)
                if (quality(trial)[0]==0. and min(updated)>min(ratios) and
                    max(np.r_[risk(trial)[0],risk(trial)[1]]) < max(np.r_[ratios,risk(best)[1]])):
                    best,ratios = trial,updated
                    if min(ratios)>=.724:
                        break
        return best
