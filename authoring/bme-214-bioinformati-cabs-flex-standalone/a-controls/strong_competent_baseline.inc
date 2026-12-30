    def reduce(self,k,base,bias):
        from scipy.spatial.distance import cdist
        x = self.trajectory.coordinates.reshape(len(base),-1,3)
        fit = Response(x,self.selection,base,bias)
        g = fit.linear()
        d = cdist(x.reshape(len(x),-1),x.reshape(len(x),-1))
        delta = np.maximum(g.diagonal()[:,None]+g.diagonal()-2*g,0)
        np.fill_diagonal(delta,0.)
        p = (bias*base)
        p = (p/p.sum(1,keepdims=True)).mean(0)
        best = np.inf
        rng = np.random.default_rng(474)
        for dist in (d,np.sqrt(delta),delta):
            # Weighted D² initialization, Lloyd updates, then exact best PAM swaps.
            trials=[]
            for rep in range(10):
                ids = [(p@dist).argmin() if rep==0 else rng.choice(len(p),p=p)]
                while len(ids)<k:
                    mass = p*dist[:,ids].min(1)**2
                    ids.append(rng.choice(len(p),p=mass/mass.sum()))
                ids = np.array(ids)
                for it in range(32):
                    label = dist[:,ids].argmin(1)
                    new=ids.copy()
                    for i in range(k):
                        members=np.where(label==i)[0]
                        new[i]=members[(p[members]@dist[np.ix_(members,members)]).argmin()]
                    if np.array_equal(new,ids):break
                    ids=new
                trials.append((p@dist[:,ids].min(1),ids))
            ids=min(trials,key=lambda z:z[0])[1]
            for it in range(100):
                ds=dist[:,ids]
                label=ds.argmin(1)
                first,second=np.partition(ds,1,axis=1)[:,:2].T
                common=np.minimum(first[:,None],dist)
                extra=p[:,None]*(np.minimum(second[:,None],dist)-common)
                costs=(p@common)+(label[:,None]==np.arange(k)).T.astype(float)@extra
                costs[:,ids]=np.inf
                a,b=np.unravel_index(costs.argmin(),costs.shape)
                if costs[a,b]>=p@first-1e-12:break
                ids[a]=b
            w=np.bincount(dist[:,ids].argmin(1),weights=base)
            val,weights=fit.polish(ids,w)
            if val<best:
                best=val
                result=ids,weights
        return result
