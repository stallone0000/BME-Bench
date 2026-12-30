"""B development harness (private). Evaluates a candidate in-process on DEV seeds
(not the hidden ones) for selected cases. Usage: devrun.py CANDIDATE_SRC_PARENT case_ids..."""
import sys, types, time
import numpy as np
sys.path.insert(0, '/tests')
src = open('/tests/phantom.py').read()
src = src.replace('2039918434', '719').replace('633740359', '831739')
ph = types.ModuleType('devphantom'); exec(compile(src, 'devphantom', 'exec'), ph.__dict__)
sys.path.insert(0, sys.argv[1])
import verify  # uses /tests verify.evaluate
from src.pipeline import calibrate
import torch, cv2
torch.set_num_threads(1); cv2.setNumThreads(1)
ids = [int(a) for a in sys.argv[2:]] or list(range(64))
rows = {}
for i in ids:
    cal, dep = ph.case(i)
    t0 = time.time()
    flow, soft = calibrate(cal[0].copy(), cal[1].copy(), cal[2][:, :, ::-1].copy(), cal[3].copy())
    dt = time.time() - t0
    m, b = verify.evaluate(cal, dep, flow, soft)
    rows.setdefault(ph.names[i // 4], []).append(m)
    print(i, ph.names[i // 4], ' '.join('%.4f' % v for v in m), 'det %.3f %.3f area %.3f worst %.3f' % tuple(b), '%.1fs' % dt, flush=True)
lim = verify.limits
for k, v in rows.items():
    v = np.mean(v, 0)
    print('REGIME', k, ' '.join('%.4f' % a for a in v), 'FAIL:' + ','.join(a for a, x, c in zip(verify.axes, v, lim) if x > c))
