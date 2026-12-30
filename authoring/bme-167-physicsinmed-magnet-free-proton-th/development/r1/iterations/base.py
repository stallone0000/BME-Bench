from pathlib import Path
p=Path('a-controls')
s=Path('../../tasks/'+Path.cwd().name+'/solution/fit.inc').read_text()
s=s[:s.index('        def improve')]+s[s.index('        def finish'):s.index('        def quantize')]
s+='''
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
            return sum((values/goals[:4]**2)**power)+.1*np.sum((thermal(ids)@w/goals[4])**24)

        options = []
        for _ in range(8):
            plan = finish(relax())
            options.append((plan[1].copy(),np.rint(plan[2]*8)/8))
            options.append(repair(plan))
        return min(options,key=lambda pair:score(*pair))
'''
(p/'strong_competent_baseline.inc').write_text(s)
# Treat each observation node as an independent prescription of one third of the dose.
(p/'decoupled_or_static.inc').write_text('''        from scipy.optimize import nnls
        n,g = case['gates'].shape
        block = beams.shape[1]//n
        ids = np.arange(n)*block
        w = np.zeros(n)
        rng = np.random.default_rng(12)
        masks = np.column_stack([case['stage'],case['live'].T])
        for key in np.unique(masks,axis=0):
            rows = np.flatnonzero(np.all(masks==key,axis=1))
            cols = rows[:,None]*block+np.arange(block)
            a = beams[key[1:]==1][:,:,case['lab']==0][:,cols.ravel()]
            t = a.transpose(1,0,2).reshape(cols.size,-1)
            x = np.arange(len(rows))*block
            u = np.zeros(len(rows))
            gram = t@t.T+np.eye(len(t))*.001
            rhs = (10./3)*t.sum(1)
            for _ in range(15):
                for i in rng.permutation(len(rows)):
                    c = i*block+np.arange(block)
                    u[i] = 0.
                    r = rhs[c]-gram[c[:,None],x]@u
                    fit = np.clip(np.round(8*r/gram[c,c])/8,0,2.5)
                    index = np.argmax((2*r-gram[c,c]*fit)*fit)
                    x[i],u[i] = c[index],fit[index]
            ids[rows] = cols.ravel()[x]
            w[rows] = u
        return ids,w
''')
