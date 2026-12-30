    def estimate(self):
        import itertools
        from scipy.optimize import least_squares
        c=self.case
        p=c['picks']
        obs=p.mean(2)
        def times(d,ids):
            return self.travel(d,ids)[:,c['contacts']].T
        def fit(fun,d,scale,steps):
            return least_squares(fun,d,loss='soft_l1',f_scale=scale,bounds=(.1,2.),max_nfev=steps).x
        def initial(d):
            delta=obs[:,1:]-times(d,c['probes'])
            return np.r_[(delta-delta.mean()).ravel(),delta[:,1]-delta[:,0]]
        d=fit(initial,np.ones(6),6,20)
        # Robust paired calibration by annealing the closest rank difference.
        def paired(d):
            e=p[:,1:]-times(d,c['probes'])[:,:,None]
            return np.min(abs(e[:,0,:,None]-e[:,1,None,:]),axis=(1,2))
        for scale in (2,.8):
            d=fit(paired,d,scale,14)
        combos=np.array(list(itertools.product(range(-1,3),repeat=3)))
        mask=combos>=0
        size=mask.sum(1)
        def assign(t):
            e=p-t[:,:,None]
            v=e[:,np.arange(3),combos]*mask
            shift=v.sum(2)/(size+.008)
            loss=(((v-shift[:,:,None])*mask)**2).sum(2)+.008*shift**2+2.8*(3-size)
            return combos[loss.argmin(1)],loss.min(1)
        for stage in range(2):
            probe=times(d,c['probes'])
            focus_times=times(d,c['foci'])
            delta=obs[:,0,None]-focus_times-((obs[:,1:]-probe).mean(1))[:,None]
            best=np.argsort(abs(delta).sum(0))[:12]
            j=min(best,key=lambda k:assign(np.column_stack((focus_times[:,k],probe)))[1].sum())
            self.focus=c['foci'][j]
            sites=np.r_[self.focus,c['probes']]
            for _ in range(4):
                z,_=assign(times(d,sites))
                keep=z>=0
                values=np.take_along_axis(p,z[:,:,None],axis=2)[:,:,0]
                def residual(q):
                    diff=(values-times(q,sites))*keep
                    common=diff.sum(1)/(keep.sum(1)+.008)
                    return np.r_[(diff-common[:,None])[keep],.09*common]
                d=fit(residual,d,.65,8)
        return self.focus,d,assign(times(d,sites))[0]
