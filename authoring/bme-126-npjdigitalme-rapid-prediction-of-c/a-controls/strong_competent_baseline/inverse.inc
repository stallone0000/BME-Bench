    def estimate(self):
        wall = Field(self.case,self.coeff)
        focus,d,self.recovery,self.offset,self.skew,ranks = fit(wall)
        return focus,d,ranks

