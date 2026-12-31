"""One interface-only check."""
import numpy as np
from population import Population

tx = np.random.default_rng(8).poisson(.8, (32,87,64)).astype('int16')
try:
    p, delay, x = Population().analyze(tx, np.repeat([0,4],16), np.tile(np.arange(16),2))
except NotImplementedError:
    raise SystemExit("Starter loaded. Implement both hooks to test array shapes.")
for value, shape in zip((p,delay,x), ((32,16),(32,),(2,2,8,40,64))):
    assert value.shape == shape and np.isfinite(value).all()
print("Interface OK")
