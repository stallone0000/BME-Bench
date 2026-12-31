import numpy as np

class Selector:
    def __init__(self,width,n_actions):
        self.width = width

    def sample(self,particles,entropy,current_lines,seed):
        return np.sort((current_lines+3)%self.width)
