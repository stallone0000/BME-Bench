    def search(self):
        """Alternate exact trajectory swaps with constrained weight updates."""
        k = self.k
        shortlist = []
        for restart in range(12):
            ids = self.seed()
            w = np.tile(self.start,(4,1))
            for cycle in range(10):
                r = np.einsum('ti,tij->tj',w,self.axes[:,ids])
                changed = False
                for i in self.rng.permutation(4*k):
                    avail = self.groups[self.slots[i]]
                    valid = avail[~np.isin(avail,ids,assume_unique=True)]
                    if not len(valid):
                        continue
                    delta = (self.axes[:,valid]-self.axes[:,ids[i],None,:])*w[:,i,None,None]
                    # Evaluate displacement and velocity after a four-epoch trade.
                    delta = delta.transpose(1,0,2)
                    value = ((self.metric@delta)*(delta+2*r)).sum((1,2))
                    p = value.argmin()
                    if value[p]<-1.e-14:
                        ids[i] = valid[p]
                        r += delta[p]
                        changed = True
                if not changed:
                    break
                z = self.axes[:,ids[k:]].reshape(12*k,-1)
                gram = (z@z.T)*np.repeat(np.repeat(self.metric,3*k,0),3*k,1)
                offset = self.start[:k]@self.axes[:,ids[:k]]
                lin = np.einsum('tij,tj->ti',z.reshape(4,3*k,-1),self.metric@offset).ravel()
                g = gram+(lin[:,None]+lin)/self.initial.sum()
                weights = fit(g,self.initial,self.basis,w[:,k:].ravel())
                w[:,k:] = weights.reshape(4,-1)
            r = np.einsum('ti,tij->tj',w,self.axes[:,ids])
            shortlist.append(((r*(self.metric@r)).sum(),ids.copy()))
        candidates = sorted(shortlist,key=lambda entry:entry[0])[:4]
        return min((self.polish(ids) for _,ids in candidates),key=lambda pair:pair[0])[1]
