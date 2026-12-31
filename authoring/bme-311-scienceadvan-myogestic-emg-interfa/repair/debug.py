    base = register
    def register(self,clean):
        k,p=self.base(clean)
        rr=self.resid[k]
        m=max(np.trace(clean),self.floor*16)
        out=rr@clean@rr
        if getattr(self,'clock',0) in range(28,47):
            print('fit',k,np.round(p,2), round(np.trace(out)/m,3),round(np.linalg.eigvalsh(out)[-1]/m,3),round(np.sum(clean*clean)/m**2,3))
        return k,p
    original=step
    def step(self,record):
        self.clock=getattr(self,'clock',-1)+1
        return self.original(record)
