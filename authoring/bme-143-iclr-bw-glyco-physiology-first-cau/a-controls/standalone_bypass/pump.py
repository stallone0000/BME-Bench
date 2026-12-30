"""Independent controller with a trend predictor and decaying bolus balance."""
import math


class Controller:
    def __init__(self,bw,tdi,cr,basal_rate,*lags):
        self.base = basal_rate
        self.f = 1800/tdi
        self.cr = cr
        self.g = 125.
        self.slope = 0.
        self.iob = 0.

    def act(self,inp):
        if math.isfinite(inp.cgm):
            delta = max(-10.,min(10.,inp.cgm-self.g))
            self.g += .6*delta
            self.slope = .75*self.slope+.25*.6*delta
        g = self.g+3*self.slope
        h = g+7*self.slope-.35*self.f*self.iob
        q = h+(self.base*60-.35*self.iob)*self.f-18
        extra = inp.announced_carbs_g/self.cr+((h-130)/self.f-.65*self.iob)*.2
        u = min(3/self.f,max(0.,self.base+extra/5)) if q>80 else 0.
        self.iob = .96*self.iob+(u-self.base)*5
        return *(min(600,max(15,z)) for z in (g,h,q)),u
