    def reduce(self,k,base,bias):
        x=self.trajectory.coordinates.reshape(len(base),-1,3)
        fit=Response(x,self.selection,base,bias)
        g=fit.linear()
        ids=[g.diagonal().argmin()]
        for _ in range(k-1):
            inv=np.linalg.inv(g[np.ix_(ids,ids)])
            proj=g[:,ids]@inv
            s=g.diagonal()-np.sum(proj*g[:,ids],axis=1)
            gain=np.maximum(1.-proj.sum(1),0)**2/np.maximum(s,1e-12)
            gain[ids]=-1
            ids.append(gain.argmax())
        w=np.linalg.solve(g[np.ix_(ids,ids)],np.ones(k))
        return ids,fit.polish(ids,np.maximum(w,1e-8))[1]
