import numpy as np
from bridge import evaluate
rng = np.random.default_rng(28)
n = np.full(64,4)
y = rng.normal(size=(36,n.sum())).astype('f')
g = rng.binomial(2,.4,(36,6,32)).astype('i1')
print(evaluate(y,g,n,rng.normal(size=n.sum())).shape)
