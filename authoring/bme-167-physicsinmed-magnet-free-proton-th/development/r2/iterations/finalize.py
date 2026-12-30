from pathlib import Path
p=Path('../../tasks')/Path.cwd().name/'solution/fit.inc'
s=Path('development/r2/trial3.inc').read_text()
s=s.replace('        for i,rows in enumerate(nodes):\n            kids','        for i in reversed(range(len(nodes))):\n            kids').replace('reserve[i] = capacity-max(fill[nodes[j][0]] for j in kids)','''reserve[i] = max(0,min(min(capacity,20*len(nodes[j])+reserve[j])
                                      -int(fill[nodes[j][0]]) for j in kids))''')
s=s.replace('            return np.rint(np.linalg.solve(ancestors.astype(float),spent)).astype(int)','''            amount = np.zeros(len(nodes),int)
            for i,rows in enumerate(nodes):
                previous = ancestors[i]@amount
                amount[i] = np.clip(spent[i]-previous,0,20*len(rows))
            return amount''')
s=s.replace('        candidates = []','''        # Resolve close competing peaks by reweighting the delivered integer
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
        candidates = []''')
s=s.replace('            if evaluate(*candidate)<1.15:', '            if evaluate(*candidate)<1.15 and quality(candidate)[0]==0.:')
s=s.replace('        return min(candidates,key=lambda plan:evaluate(*plan))','''        best = min(candidates,key=quality)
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
        return best''')
p.write_text(s)
