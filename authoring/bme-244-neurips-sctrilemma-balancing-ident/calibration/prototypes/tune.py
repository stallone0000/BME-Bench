s=open('clean.py').read().replace('softmax, expit','softmax')
s=s.replace('if update: frac =','if update:\n                        frac =')
s=s.replace('        candidates = starts()', '''        # Borrow lineage abundance information across paired sublibraries.
        abundance = aggregate(np.eye(6)[rank[:,0]], groups, B//2)
        log_prior = np.log(1+abundance)[groups]
        rows = np.arange(n)
        hypotheses = []
        costs = []
        candidates = starts()''')
s=s.replace('t,_,err =', 't,pred,err =').replace('            take = err', '''            err -= 1.3*log_prior[rows,candidates[:,j]]
            hypotheses.append(pred)
            costs.append(err)
            take = err''')
s=s.replace('        groups = block//2\n        freq = aggregate(np.ones((n,1)),groups,B//2)\n        prior[:,:3] = (aggregate(a[:,:3],groups,B//2)/(freq+4))[groups]\n        for _', '''        prior[:,:3] = (aggregate(a[:,:3],groups,B//2)/(freq+4))[groups]
        for _''')
s=s[:s.index('        return p, np.zeros')]+'''        # Account for uncertain lineage calls near the decision surface.
        weights = softmax(-np.stack(costs,1)/1.45,axis=1)
        proposals = np.stack(hypotheses,1)
        proposals[rows,weights.argmax(1)] = p
        p = np.einsum('ni,nij->nj',weights,proposals)
'''
open('tuned.py','w').write(s+open('refine.inc').read().replace('range(5)','range(2)'))
