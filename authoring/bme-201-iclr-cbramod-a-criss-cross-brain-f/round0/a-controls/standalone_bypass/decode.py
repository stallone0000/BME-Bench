"""Independent inverse tool for already calibrated instrument exports."""
import sys
import numpy as np
from decoder import estimate
d = np.load(sys.argv[1])
x,h = estimate(d['response'],d['data'],float(d['sigma']),
               int(d['active']),int(d['faults']),int(d['groups']))
np.savez(sys.argv[2],neural=x,nuisance=h)
