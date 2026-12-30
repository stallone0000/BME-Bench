    def estimate(self):
        d,self.offset=self.prepare()
        self.recovery=np.full(6,.4)
        return self.f,d,np.ones_like(self.case['picks'][:,:,0],int)
