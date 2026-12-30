import numpy as np
class CineWarper:
    def forward(self,xyz,faces,labels,phase,quality,basis,period):
        return np.unwrap(phase,period=1.,axis=0)*period@basis
