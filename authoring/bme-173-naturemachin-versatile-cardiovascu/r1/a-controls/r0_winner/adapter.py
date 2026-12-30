import numpy as np
from legacy import Engine as Original, infer_mass
from joint import Stream


class Engine(Original):
    def start(self, packet):
        paths = self.generate(packet)
        self.packet = packet
        self.prefix = []
        self.side = Stream(packet, paths)
        return paths

    def step(self, y, symbols):
        self.prefix.append(y)
        # Exact archived smoother at the right edge of the available prefix.
        p = infer_mass(dict(self.packet, y=np.stack(self.prefix,1)))[:,-1]
        # Grant the conditional distribution of the new variables given each
        # morphology, and the full new forecast, without changing old p(k).
        mass,risk = self.side.update(y,symbols)
        norm = mass.sum((2,3),keepdims=True)
        conditional = np.divide(mass,norm,where=norm>0,
                       out=np.full_like(mass,1/np.prod(mass.shape[2:])))
        return (conditional*p[:,:,None,None]).clip(0,1),risk
