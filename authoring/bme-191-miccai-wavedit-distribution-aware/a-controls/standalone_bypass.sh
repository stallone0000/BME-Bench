#!/bin/bash
set -eu
sed -i 's/return loss_map.mean()/return loss_map/' objective.py
sed '/^OFFSET =/,$d' /controls/strong_competent_baseline.py > sampling.py
cat >> sampling.py <<'PY'
def integrate_ode(probe, z0, mu, sigma, budget):
    # Standalone one-component posterior, unit log-precision weight.
    op = Bridge(probe,z0,mu,sigma)
    end = op.x(1.,op.y0)
    energy = (end-z0-mu).square()
    risk = energy/(1+energy)
    return op.x(.9,op.y0), end, .6*risk+.4*spread(risk)
PY
