import numpy as np

class Selector:
    def __init__(self,width,n_actions):
        self.offset = 4

    def sample(self,particles,entropy,current_lines,seed):
        # Interleaved raster with one reference per group of three beams.
        self.offset = (self.offset+3)%8
        sweep = np.arange(12)*8+self.offset
        return sweep.reshape(4,3).T[[1,0,2]].ravel()
