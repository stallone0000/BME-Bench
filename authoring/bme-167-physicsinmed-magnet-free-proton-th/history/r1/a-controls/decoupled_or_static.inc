        from scipy.optimize import nnls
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
