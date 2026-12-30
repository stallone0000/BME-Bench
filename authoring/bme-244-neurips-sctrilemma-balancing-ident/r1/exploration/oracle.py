from pathlib import Path
here=Path(__file__).resolve().parents[1]
root=here.parents[1]/'tasks'/here.name
s=(here/'r0-record/solve.sh').read_text()
s=s.replace('        def starts():','''        # Separate the four processing strata in each condition in a robust
        # log ratio space. No correspondence of cluster IDs is required.
        cond = (block//2)%2
        residual = np.log((x+1.0)/(depth*spikes+1.0)) - .77*track[:,None]*axis - gain[block]
        residual -= residual.mean(1,keepdims=True)
        residual = residual.clip(-2.6,2.6)
        group = np.zeros(n,dtype=int)
        effects = np.zeros((8,ng))
        rng = np.random.default_rng(17)
        for c in range(2):
            take = cond==c
            r = residual[take]
            r -= r.mean(0)
            pc = r@np.linalg.eigh(r.T@r)[1][:,-2:]
            best = np.inf
            for _ in range(12):
                centers = pc[rng.choice(len(pc),4,replace=False)]
                for _ in range(20):
                    dist = ((pc[:,None]-centers)**2).sum(2)
                    z = dist.argmin(1)
                    hot = np.eye(4)[z]
                    centers = (hot.T@pc)/hot.sum(0).clip(1)[:,None]
                obj = dist.min(1).sum()
                if obj < best:
                    best = obj
                    group[take] = z + 4*c
                    raw = (hot.T@r)/(hot.sum(0)[:,None]+1)
                    effects[4*c:4*c+4] = 1.2*(raw-raw.mean(0))
        offset = effects[group]

        def starts():''')
s=s.replace(' + gain[block] +',' + gain[block] + offset +').replace('eta = gain[block]+','eta = gain[block]+offset+')
base=s
s=s.replace('            nonlocal gain, frac','            nonlocal gain, frac, offset')
s=s.replace('                    gain += .72*shift.clip(-1.2,1.2)','''                    # Share residual capture evidence between the block
                    # standards and all cells in the same processing stratum.
                    adj = (aggregate(score,group,8)-effects*3)/(aggregate(info,group,8)+3)
                    effects[:] += .63*adj.clip(-.85,.85)
                    effects[:] -= effects.mean(1,keepdims=True)
                    layers = effects.reshape(2,4,ng)
                    layers -= layers.mean(1,keepdims=True)
                    offset = effects[group]
                    gain += .58*shift.clip(-1.2,1.2)''')
s=s.replace('        frac = .09','''        def reassign(p,a):
            # Compare technical hypotheses at a common biological fit.
            nonlocal offset,group
            logits = np.log((1-f)*p+f*soup)+gain[block]+a[:,3:4]*axis
            costs = []
            for k in range(4):
                prob = softmax(logits + effects[4*cond+k],1)
                mu = depth*prob
                for _ in range(2):
                    zi = (x==0)/(1+(1-frac)/frac*(1+mu/32)**(-32))
                    mu = depth*prob/(1-(zi*prob).sum(1,keepdims=True))
                ll = x*np.log(mu)-(32+x)*np.log1p(mu/32)
                ll += (x==0)*np.log1p(frac/(1-frac)*(1+mu/32)**32)
                costs.append(-ll.sum(1))
            group = 4*cond + np.argmin(costs,axis=0)
            offset = effects[group]

        frac = .09''')
s=s.replace('        a,_,_ = fit(rank[:,0],prior.copy(),prior,10,True)','''        a,p,_ = fit(rank[:,0],prior.copy(),prior,9,True)
        reassign(p,a)
        rank = starts()
        a,p,_ = fit(rank[:,0],prior.copy(),prior,7,True)
        reassign(p,a)''')
s=s.replace('        for _ in range(2):\n            a,p,_ = fit(label,a,prior,8,True)','''        for _ in range(2):
            a,p,_ = fit(label,a,prior,8,True)
            reassign(p,a)''')
s=s.replace('        # Account for uncertain','''        # Reevaluate the strongest competing lineages after calibration.
        hypotheses, costs = [], []
        for j in np.argsort(np.stack([err for err in previous],1),axis=1)[:,:3].T:
            ids = candidates[rows,j]
            _,pred,err = fit(ids,prior.copy(),prior,8,False)
            hypotheses.append(pred)
            costs.append(err-1.2*log_prior[rows,ids])
        p = np.stack(hypotheses,1)[rows,np.argmin(costs,axis=0)]
        # Account for uncertain'''.replace('hypotheses, costs = [], []','previous = costs\n        hypotheses, costs = [], []'))
s=s.replace('np.stack([err for err in previous],1)','np.stack(previous,1)')
for k,src in [('oracle',s),('baseline',base)]:
 src=src.replace('        z0 = encode_panel(self, target)','        from copy import copy\n        z0 = encode_panel(copy(self), target)')
 if k=='oracle': (root/'solution/solve.sh').write_text(src)
 else: (here/'a-controls/strong_competent_baseline.py').write_text(src.split("<<'PY'\n")[1].rsplit('\nPY',1)[0]+'\n')
