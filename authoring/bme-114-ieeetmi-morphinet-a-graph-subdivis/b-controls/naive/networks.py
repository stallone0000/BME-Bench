import numpy as np
class CineWarper:
    def forward(self,xyz,faces,labels,phase,quality,basis,period):
        return (np.unwrap(phase,axis=0,period=1)*period)@basis
