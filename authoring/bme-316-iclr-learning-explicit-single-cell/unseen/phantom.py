"""Independent cross-sectional microcultures. No trajectories in the inputs."""
import numpy as np
import torch


# within-well scatter, assay noise, plate bias, cell artifact fraction,
# well-visit failures, transition width, density skew, compression, plate count
SETTINGS = [
    (.34, .16, .18, .05, .03, .18, .15, .95, 3),
    (.38, .13, .36, .04, .03, .16, .25, .90, 5),
    (.33, .19, .21, .13, .02, .13, .35, .95, 3),
    (.36, .11, .19, .06, .10, .14, .12, .90, 3),
    (.40, .15, .16, .04, .03, .06, .35, .97, 3),
    (.35, .19, .24, .05, .04, .17, .70, .93, 4),
    (.33, .14, .15, .05, .05, .20, .24, .52, 3),
    (.34, .27, .18, .08, .04, .15, .35, .95, 3),
    (.44, .12, .16, .05, .03, .28, .28, .97, 3),
    (.34, .15, .30, .08, .06, .09, .25, .93, 4),
    (.33, .16, .20, .06, .07, .20, .40, .68, 4),
    (.37, .16, .22, .08, .04, .11, .50, .83, 4),
]


def unit(a):
    return a / np.linalg.norm(a)


def panel(r, config):
    spread, noise, bias, dirt, failures, width, skew, comp, plates = config
    n, m, q, k = 192, 32, 16, 20
    days = np.r_[0., [.35, .86, 1.4] + r.uniform(-.11, .11, 3), 2.]
    age = r.uniform(-1, 1, n)
    age += r.choice([-1, 1]) * .5 * skew * (1 - age**2)
    centre = r.uniform(-.39, .39)
    width *= r.uniform(.85, 1.15)
    query = np.linspace(-.96, .96, q) + r.uniform(-.025, .025, q)
    r.shuffle(query)
    s = np.r_[age, query]
    phase = np.tanh((s - centre) / width)
    # One dominant commitment process and slower heterogeneous drift.
    basis = [unit(r.normal(size=(4, 5))) for _ in range(4)]
    drift = .43*basis[0] - .14*np.eye(5)[1:]
    switch = .57*basis[1]
    slow = .235*basis[2]
    curvature = r.uniform(.035, .095)*basis[3]
    law = np.zeros((n+q, 5, 5))
    law[:, 1:] = (drift + phase[:, None, None]*switch
                  + s[:, None, None]*slow + (s**2-.33)[:, None, None]*curvature)
    # Different wells start with different abundances and a maturity trend.
    orient = np.linalg.qr(r.normal(size=(5, 5)))[0]
    start = (r.normal(size=(n+q, 5)) * [1., .95, .9, .85, comp]) @ orient
    start += .34*s[:, None]*r.normal(size=5)
    start += .16*phase[:, None]*r.normal(size=5)
    scatter = spread*r.uniform(.74, 1.24, 5)
    source = start[:n, None, None] + r.normal(size=(n, 5, m, 5))*scatter
    flow = torch.linalg.matrix_exp(torch.from_numpy(law[:n, None]*days[None, :, None, None])).numpy()
    cells = source @ flow.swapaxes(-1, -2)
    batch = r.integers(0, plates, (n, 5))
    batch[:, 0] = 0
    shifts = r.normal(scale=bias, size=(5, plates, 5))
    shifts[0] = 0
    cells += shifts[np.arange(5), batch][:, :, None]
    cells += noise*r.normal(size=cells.shape)
    # Ambient/doublet outliers and occasionally shifted entire aliquots.
    cells += (r.random((n, 5, m, 1)) < dirt)*r.normal(scale=1.65, size=cells.shape)
    cells += (r.random((n, 5, 1, 1)) < failures)*r.normal(scale=.69, size=(n, 5, 1, 5))
    x = start[n:, None] + r.normal(size=(q, k, 5))*scatter
    W = np.linalg.qr(r.normal(size=(14, 5)))[0]
    mid = np.argsort(abs(query-centre), kind='stable')[:4]
    return (age, days, batch, cells, query), (x, W, mid, law[n:])
