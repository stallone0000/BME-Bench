import numpy as np

class CTReconstructor:
    def __init__(self,data):
        self.p=data
    def A(self,x):
        return np.zeros_like(self.p['y'])
    def AT(self,g):
        return np.zeros((2,int(self.p['n']),int(self.p['n'])))
    def apply_data_consistency(self,x,stage):
        y=self.p['y']
        return np.ones_like(x)*self.p['mask']*np.mean(y)/x.shape[-1],self.p['encoder'],np.zeros(y.shape[-1]),1,.5
