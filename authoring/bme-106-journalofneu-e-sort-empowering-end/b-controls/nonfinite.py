    def estimate(self):
        import numpy as np
        return np.full((6,60,16),np.nan,'f')
# READOUT
    def forward(self,*args):
        import numpy as np
        return np.zeros((1,33,6),'d')
