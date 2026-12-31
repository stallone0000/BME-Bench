import sys, time, json
sys.path.insert(0, '/tests'); sys.path.insert(0, '/work')
import numpy as np
import scanner_sim as sim, metrics
from truth_kernel import kernel_bank

idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
for reg in sim.REGIMES:
    t0 = time.time()
    scan, tr = sim.generate(reg, idx)
    tg = time.time() - t0
    w = np.abs(tr['X']) ** 2
    res = {}
    for name, F, G, kw in [('truth', tr['F'], tr['G'], {}),
                           ('noF', 0 * tr['F'], tr['G'], {}),
                           ('noG', tr['F'], np.ones_like(tr['G']), {}),
                           ('nocov', tr['F'], tr['G'], dict(use_cov=False, use_beta=False)),
                           ('notime', tr['F'], tr['G'], dict(use_time=False))]:
        t1 = time.time()
        bank = kernel_bank(scan, F, G, w, **kw)
        s = metrics.score(tr['F'] + 0.0, bank, scan, tr)
        res[name] = {k: round(v, 4) for k, v in s.items()}
        res[name]['bmax'] = round(float(np.abs(bank).max()), 2)
    print(reg, f'gen {tg:.2f}s', json.dumps(res), flush=True)
