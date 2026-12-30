import numpy as np
class Optimization:
    def __init__(self,case):
        self.case = case
    def plan(self,S,H,W):
        return np.linalg.lstsq((S.toarray()+H@W)[self.case['region']==0],
            np.full((self.case['region']==0).sum(),self.case['rx']/self.case['fractions']),rcond=.01)[0].clip(0,self.case['cap'])
