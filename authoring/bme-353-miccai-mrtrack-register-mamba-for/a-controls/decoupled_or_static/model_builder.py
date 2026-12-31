import numpy as np
from transhead import TransHead


def limit(origin, target, r):
    d = target-origin
    return origin+d/np.maximum(1.,np.linalg.norm(d,axis=1,keepdims=True)/r)


class ModelBuilder:
    def __init__(self, initial):
        self.head = TransHead(initial)
        self.last = initial
        self.first = True

    def track(self,evidence):
        tip,shaft=evidence
        score=tip+1.4*shaft
        ind=score[:,3:21,14:98].reshape(len(score),-1).argmax(1)
        xy=np.column_stack((ind%84+14,ind//84+3))*.35
        if not self.first:
            self.last=limit(self.last,xy,7.)
        self.first=False
        return np.tile(self.last,2)
