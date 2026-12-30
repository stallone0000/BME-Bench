import numpy as np
class ReplayEncoder:
    def responses(self, decoder, critic, demo, x, y, domain):
        return tuple(np.zeros((len(y),n)) for n in (18,22,18,12))
