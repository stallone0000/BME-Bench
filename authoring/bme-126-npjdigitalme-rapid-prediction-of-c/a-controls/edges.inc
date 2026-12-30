def edge_features(xyz, edges, moment, fractions):
    i, j = edges.T
    v = xyz[j] - xyz[i]
    square = (v*v).sum(1)

    def term(k):
        aligned = np.einsum('bi,bij,bj->b', v, moment[k], v)
        return fractions[k] * np.sqrt(square - .8*aligned)[:, None]
    return (term(i) + term(j)) / 1.5


import numpy as np
