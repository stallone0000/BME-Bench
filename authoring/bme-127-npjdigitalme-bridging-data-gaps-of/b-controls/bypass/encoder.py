import numpy as np
class ReplayEncoder:
    def __init__(self,*args): pass
    def responses(self, decoder, critic, demo, x, y, domain):
        return [np.zeros((len(y),n)) for n in (18,22,18,12)]
