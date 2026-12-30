    def estimate(self):
        c=self.case
        d=np.ones(6)
        t=self.travel(d,c['foci'])[:,c['contacts']]
        residual=t-c['picks'][:,0,1]
        self.focus=c['foci'][np.abs(residual).sum(1).argmin()]
        return self.focus,d,np.ones(c['picks'].shape[:2],int)
