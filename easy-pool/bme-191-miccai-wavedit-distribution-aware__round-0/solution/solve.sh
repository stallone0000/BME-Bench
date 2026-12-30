#!/bin/bash
set -eu
cd /workspace
sed -i 's/return loss_map.mean()/return loss_map/' objective.py
cat > sampling.py <<'PY'
"""Transport in the moving atlas frame with deferred quadrature updates."""
import math
from functools import lru_cache

import numpy as np
import torch


@lru_cache(maxsize=4096)
def weights(nodes, a, b):
    # Match polynomial moments on a shifted stencil, including one-sided ends.
    n = len(nodes)
    span = nodes[-1] - nodes[0] if n > 1 else 1.
    offset = .5 * (nodes[0] + nodes[-1])
    x = (np.array(nodes) - offset) / span
    p = np.arange(1, n + 1)
    v = span * (((b-offset)/span)**p - ((a-offset)/span)**p) / p
    return np.linalg.solve(np.vander(x, n, increasing=True).T, v)


def integrate_ode(probe, z0, mu, sigma, budget):
    # Allocate two meshes to the atlas and the fine-scale transition.
    tau = .95 * float(sigma.min())
    split = 14
    a, b, c = [-math.log(1+tau-t) for t in (0, .9, 1.)]
    nodes = list(np.linspace(a, b, split+1)) + list(np.linspace(b, c, budget-split)[1:])
    states, actions = [], []

    def quad(values, end):
        # Revisit earlier intervals once two-sided data become available.
        n = min(5, len(values))
        total = torch.zeros_like(mu)
        for i in range(end):
            j = min(max(0, i-(n-1)//2), len(values)-n)
            w = weights(tuple(nodes[j:j+n]), nodes[i], nodes[i+1])
            for sample, coeff in zip(values[j:j+n], w):
                total.add_(sample, alpha=coeff)
        return total

    for i, u in enumerate(nodes):
        y = z0 if not i else z0 + quad(states, i)
        dt = math.exp(-u)
        t = min(1., max(0., 1+tau-dt))
        q = (1-t)**2 + (t*sigma)**2
        r = q.sqrt()
        v, _, density = probe(t, t*mu+r*y)
        # y is the centered coefficient divided by its Gaussian radius.
        states.append(dt*((v-mu)/r - y*(t*sigma.square()-(1-t))/q))
        actions.append(dt*density)
    mid = .9*mu + (.01+(.9*sigma)**2).sqrt()*(z0+quad(states, split))
    return mid, mu+sigma*(z0+quad(states, budget-1)), quad(actions, budget-1)
PY
