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

        def quantize(state):
            _,ids,w = state
            # Integer search through a triangular model of the fluence penalty.
            mat = gram[np.ix_(ids,ids)]
            upper = np.linalg.cholesky(mat).T
            pool = np.zeros((1,n))
            cost = np.zeros(1)
            for j in range(n-1,-1,-1):
                residual = pool @ upper[j]
                lo = np.clip(np.floor(8*(w[j]-residual/upper[j,j])),0,19)
                opts = np.stack([lo,lo+1],axis=1).ravel()/8 - w[j]
                score = cost.repeat(2)+(residual.repeat(2)+upper[j,j]*opts)**2
                take = np.argsort(score)[:128]
                pool = pool[take//2]
                pool[:,j] = opts[take]
                cost = score[take]
            return ids,np.rint(8*(w+pool[0]))/8

        def polish(state):
            ids,w = state
            # Keep the residual of each physical error form for every pulse.
            forms = [AT,DT,BT,PT]
            linear = [rhsA,np.zeros(k),np.zeros(k),rhsP]
            constants = np.array([100.,0.,0.,250/9])
            grad = np.array([m[ids].T@w-b for m,b in zip(forms,linear)])
            norm = np.array([m.diagonal() for m in forms])
            limits = goals[:4]**2
            def score(actual,heat):
                return np.sum((actual/limits)**power,axis=-1)+.1*np.sum((heat/goals[4])**30,axis=-1)
            for step in range(65):
                value = constants + (grad[:,ids]-np.array(linear)[:,ids])@w
                H = thermal(ids)
                heat = H@w
                base = score(value,heat)
                # Rank discrete replacements by the local tangent objective.
                scale = power*(value/limits)**(power-1)/limits
                diagw = scale@norm
                first = scale@grad
                corr = sum(t*m[ids[owner],np.arange(k)] for m,t in zip(forms,scale))
                optimum = np.clip((corr*w[owner]-first)/diagw,0.,2.5)
                new = np.clip((np.rint(8*optimum[:,None])+np.arange(-1,2))/8,0,2.5)
                gain = new*(2*(first-corr*w[owner])[:,None]+diagw[:,None]*new)
                gain += ((diagw[ids]*w-2*first[ids])*w)[owner,None]
                gain[ids] = np.inf
                j = np.argsort(gain.min(1))[:200]
                cols = np.r_[j,ids,ids]
                u = np.r_[new[j,gain[j].argmin(1)],w-0.125,w+0.125].clip(0,2.5)
                pos = owner[cols]
                old,w0 = ids[pos],w[pos]
                df = np.array([2*(g[cols]*u-g[old]*w0)+d[cols]*u**2+d[old]*w0**2-
                               2*m[cols,old]*u*w0 for g,d,m in zip(grad,norm,forms)]).T
                # New heat at all other pulses, plus local change of sampling time.
                dt = times[cols]-times[old]
                dh = H[:,pos].T*((u*loss[cols]/loss[old]*np.exp(dt/28000.))-w0)[:,None]
                dh[np.arange(len(pos)),pos] = ((heat[pos]-loss[old]*w0)*np.expm1(-dt/28000.)
                                                  +loss[cols]*u-loss[old]*w0)
                costs = score(df+value,heat+dh)
                i = costs.argmin()
                pick = [i]
                if costs[i]>=base-1e-9:
                    # Pair complementary increments and range changes.
                    top = np.argsort(costs)[:155]
                    x,y = np.triu_indices(len(top),1)
                    x,y = top[x],top[y]
                    ok = pos[x]!=pos[y]
                    x,y = x[ok],y[ok]
                    cross = np.array([m[cols[x],cols[y]]*u[x]*u[y]+m[old[x],old[y]]*w0[x]*w0[y]-
                                      m[cols[x],old[y]]*u[x]*w0[y]-m[old[x],cols[y]]*w0[x]*u[y]
                                      for m in forms]).T
                    newval = value + df[x]+df[y]+2*cross
                    shortlist = np.argsort(np.sum((newval/limits)**power,axis=1))[:220]
                    x,y = x[shortlist],y[shortlist]
                    h = heat+dh[x]+dh[y]
                    for l,r2 in ((x,y),(y,x)):
                        h[np.arange(len(x)),pos[l]] += dh[r2,pos[l]]*np.expm1(-dt[l]/28000.)
                    trial = score(newval[shortlist],h)
                    if trial.min()>=base-1.e-9:
                        break
                    i = trial.argmin()
                    pick = [x[i],y[i]]
                for j in pick:
                    for z,m in enumerate(forms):
                        grad[z] += m[cols[j]]*u[j]-m[old[j]]*w0[j]
                    ids[pos[j]],w[pos[j]] = cols[j],u[j]
            return base,ids,w
        # Compare delivered integer policies with all physical peaks and the
        # lower tails included. Rebalance a difficult plan after rounding.
        cap = np.array([.575,.131,5.95,.55,3.41])
        # Use a reserve for calibration and motion. When the integer optimum
        # leaves a narrow margin, revisit both pulse sets with more emphasis
        # on the largest normalized residual after quantization.
        def residuals(plan):
            ids,w = plan
            t = (w@A[ids]).reshape(scenarios,-1)
            b,e = w@B[ids],w@E[ids]
            cp = (progress.T*w)@A[ids] - np.array([[10/3],[20/3]])
            def rms(v):
                return np.sqrt(np.mean(v*v))
            ratios = np.array([rms(t-10),rms(t-t.mean(0)),rms(b),rms(cp),
                               max(thermal(ids)@w)])/cap
            low = np.sort(t)[:,::-1][:,int(.95*t.shape[1])]
            excess = np.maximum(0., [t.max()/13.8-.838,b.max()/10.4-.83,e.max()/12.9-.838,
                                      1.16-low.min()/7.5,1.16-np.mean(t>=9.5,1).min()/.65])
            return ratios,excess

        def grade(plan):
            ratios,excess = residuals(plan)
            return (np.linalg.norm(ratios,32)+3*sum(excess)
                    +5*np.maximum(ratios-.844,0.).sum()+.55*max(ratios[1]-.803,0.))

        starts = sorted((finish(improve(relax())) for _ in range(2)),key=lambda x:x[0])
        best = polish(quantize(starts[0]))[1:]
        power = 15
        standard = cap*np.array([.80,.774,.80,.815,.825])
        for step in range(5):
            ratios,excess = residuals(best)
            if step and max(ratios)<.844 and ratios[1]<.815 and not any(excess):
                break
            goals = standard / (1+np.maximum(ratios-np.array([.82,.79,.82,.82,.82]),0.)*(1.2 if step else 0.))
            start = starts[step%2] if step < 2 else (0.,*best)
            candidate = polish(quantize(finish(start)))[1:]
            best = min(best,candidate,key=grade)
        # A discrete local minimum can have one binding peak, especially if
        # a correction on a shared ancestor has to work in two subtrees.
        # Try independent active sets in that case. Rank by reserve shortfall
        # first, then by the normalized errors and tissue peaks.
        def quality(plan):
            ratios,excess = residuals(plan)
            margin = np.sum(np.maximum(ratios-.845,0.)**2)+np.sum(excess**2)
            return margin,grade(plan)
        for attempt in range(2):
            if quality(best)[0]==0.:
                break
            power = 10
            goals = np.array([.455,.098,4.66,.465,2.78])
            alternative = finish(improve(relax()))
            candidate = polish(quantize(alternative))[1:]
            best = min(best,candidate,key=quality)
            if quality(best)[0]==0.:
                break
            power = 17
            ratios,excess = residuals(best)
            goals = standard / (1+np.maximum(ratios-.823,0.))
            candidate = polish(quantize(finish(alternative)))[1:]
            best = min(best,candidate,key=quality)
        return best
