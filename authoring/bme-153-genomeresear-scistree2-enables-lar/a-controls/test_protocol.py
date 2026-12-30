"""Independent exact checks of the observation channel and physical accounting."""
import numpy as np
from unittest.mock import patch
import surveillance as s

class Experiment:
    def __init__(self):
        self.t = -1
        self.x = .5
        self.z = .5

    def uniform(self, lo, hi, n=None):
        if n is not None:
            return np.full(n,.01)
        return (lo+hi)/2

    def integers(self, n, *args):
        if args:
            return np.full(args[1],500)
        self.t += 1
        return self.t % 2

    def random(self, n=None):
        return np.ones(n) if n is not None else 0.

    def poisson(self, depth):
        return depth

    def binomial(self, depth, p):
        # r = .4, l = .6, p = .2. The two leaves carry opposite genotypes.
        self.x = .6*self.x+.4*(self.t % 2)
        self.z = .6*self.z+.4*self.x
        np.testing.assert_allclose(p, .01+.098*self.z)
        return np.arange(len(p))

def trial(bad=None):
    def ask(op, **msg):
        if op=='design':
            return list(range(32))
        if op=='select':
            if bad=='offpanel':
                return list(range(25,33))
            if bad=='repeat':
                return [2]*8
            return list(reversed(range(8)))
        assert msg['alt']==list(reversed(range(8)))
        return bad if bad is not None else [1,0]
    G = np.tile([0.,1.], (33,1))
    with patch.object(s.np.random,'default_rng',return_value=Experiment()):
        return s.evaluate(ask,G,G,123)['check']

s.MODES = {'check': ((.2,.2),(.6,.6),(.4,.4),.4)}
s.REPEATS = 1
s.EPOCHS = 3
# Truth minus submitted burden progresses as 0, .4, .24.
np.testing.assert_allclose(trial(), [1/3,(.4**2+.24**2)/3])
print('PASS limited observation, ordering, irreversible update, plasma lag, all-site RMSE')
for bad in ['offpanel','repeat',[0.,0.],[1.5,-.5],[1.],[0.,float('nan')],[float('inf'),0.]]:
    try:
        trial(bad)
    except ValueError:
        print('PASS rejected',bad)
    else:
        raise AssertionError(bad)
