    def recover(self, ref, bank, y0, yt, t, sigma, mask):
        from geometry import kabsch_numpy
        pred = []
        for x, good in zip(yt,mask):
            _,R,b = kabsch_numpy(ref[good],x[good])
            pred.append(ref@R+b)
        pred = np.stack(pred)
        return pred-y0,self.expectation_on_den(yt,y0,pred,t,sigma)


INTERP_MATCHER = StochasticInterpolantMatcher()
