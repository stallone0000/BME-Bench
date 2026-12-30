from core import *


def design(fit):
    d, mass = clusters(fit,0)
    # Represent each cell by a nearly uniform barycentre over its own members.
    a = np.exp(-32*(d > d.min(0)))
    return a/a.sum(1,keepdims=True),mass
