import sys, time, json
sys.path.insert(0, '/tests'); sys.path.insert(0, '/work')
import numpy as np
import scanner_sim as sim, metrics
from truth_kernel import kernel_bank
idx = int(sys.argv[1]); fs=float(sys.argv[2]); sg=float(sys.argv[3])
for reg in sim.REGIMES:
    scan, tr = sim.generate(reg, idx, dict(field_scale=fs, sigma=(sg,sg)))
    w = np.abs(tr['X']) ** 2
    bank = kernel_bank(scan, tr['F'], tr['G'], w)
    s = metrics.score(tr['F'], bank, scan, tr)
    nT=np.linalg.norm(tr['T'])
    print(reg, fs, sg, {k: round(v, 4) for k, v in s.items()}, 'normT', round(nT,2), 'noise/T at v=1', round(np.sqrt(8*32*20)*sg/nT,4), flush=True)
