import time
t = time.monotonic()
import numpy as np, sys
from phantom import generate
from metrics import measure
from model import Monitor
m = Monitor()
a = []
for i in range(12):
    args, truth = generate(i, int(sys.argv[1]))
    v = measure(truth, m(*args))
    a.append(v)
    print(i, *['%.7g'%x for x in v], round(time.monotonic()-t,2), flush=True)
print("mean",np.mean(a,0))
