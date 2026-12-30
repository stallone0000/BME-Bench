"""Private regression for distinguishing the two legal transfer sources."""
import numpy as np
from consensus import inherited_anchor

k, w = 6, 48
rho = .13
ambient = np.linspace(.05, .95, 2*w)
freq = np.linspace(.2, .8, 2*w)
prior = np.log(np.column_stack(((1-freq)**2, 2*freq*(1-freq), freq**2)))
copies = np.arange(k)[:, None] % 3

for het in (np.tile([.08, .92], w), np.full(2*w, .5)):
    for discovery in (True, False):
        b = rho if discovery else rho + .04
        x = het[:w] if discovery else np.full(w, .5)
        total = np.zeros((k, 2*w))
        total[:, 1:w] = 120.25
        count = np.zeros_like(total)
        expected = np.broadcast_to(prior, (k, 2*w, 3)).copy()
        for j in range(w):
            p = .009 + .982*((1-b)*np.array([0, x[j], 1]) + b*ambient[j])
            count[:, j] = total[:, j] * p[copies[:, 0]]
            for i in range(k):
                expected[i, j] += .83*(count[i,j]*np.log(p) +
                                        (total[i,j]-count[i,j])*np.log1p(-p))
        result = inherited_anchor(count, total, freq, het, ambient, rho)
        np.testing.assert_allclose(result, expected, atol=1e-12, rtol=1e-12)
        np.testing.assert_array_equal((result[:, 1:w] - prior[1:w]).argmax(-1),
                                      np.broadcast_to(copies, (k, w-1)))
        empty = np.zeros_like(count)
        result = inherited_anchor(empty, empty, freq, het, ambient, rho)
        np.testing.assert_array_equal(result, np.broadcast_to(prior, result.shape))
        print('discovery' if discovery else 'readout', 'het', het[:2], 'OK')
