import sys, os, time, json
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
import torch
torch.set_num_threads(1)
from multiprocessing import Pool
import bphantom, bscore, bref
from context import features, broadcast

VARIANTS = {
    'oracleB': dict(),
    'prior': None,
    'nonotch': dict(notch=False),
    'indep': dict(joint=False),
    'nocres': dict(cres=False),
    'nounmix': dict(unmix=False),
    'raw': dict(mode='raw'),
    'smooth1': dict(mode='smooth', smooth=1.0),
    'smooth2': dict(mode='smooth', smooth=2.0),
}


def job(args):
    ri, fed = args
    name, cfg = bphantom.REGIMES[ri]
    seed = 1000 * ri + fed + 77
    sites = bphantom.make_federation(seed, cfg, features, broadcast)
    out = {k: [] for k in VARIANTS}
    kk, cv = [], []
    extra = []
    for case, T in sites:
        W = bref.calibrate(case)
        kk.append(bscore.kkt(case, W))
        V = bscore.radii(case, W)
        P0 = 0.78 * V[0] + 0.22 * V[1]
        extra.append([np.sqrt(np.mean((P0 - T) ** 2)), (case['labels'] >= 0).mean(), np.mean(W)])
        for k, opt in VARIANTS.items():
            dg = [] if k == 'oracleB' else None
            D = np.zeros_like(P0) if opt is None else bref.refine(case, W, diag=dg, **opt)
            if dg:
                err = dg[0] - T
                extra[-1] += [np.median(np.abs(err[..., 0])) * 1.4826, np.median(np.abs(err[..., 1])) * 1.4826]
            P = P0 + D
            c = bscore.constraint_violation(case, P)
            if k == 'oracleB':
                cv.append(c['ok'])
            out[k].append(bscore.eye_metrics(P, T, D))
    return ri, fed, {k: np.concatenate(v).tolist() for k, v in out.items()}, max(kk), all(cv), np.mean(extra, 0).tolist()


if __name__ == '__main__':
    regs = [int(a) for a in sys.argv[1].split(',')] if len(sys.argv) > 1 else range(12)
    t0 = time.time()
    with Pool(20) as p:
        res = p.map(job, [(ri, f) for ri in regs for f in range(2)])
    agg = {}
    for ri, fed, out, kmax, cok, ex in res:
        print(bphantom.REGIMES[ri][0], fed, 'kkt %.1e' % kmax, 'cons', cok, 'priorRMS %.3f labfrac %.4f meanW %.2f sectorSD disc %.3f cup %.3f' % tuple(ex))
        for k, v in out.items():
            agg.setdefault(k, {}).setdefault(ri, []).extend(v)
    for k in VARIANTS:
        print('==', k)
        regm = []
        for ri in sorted(agg[k]):
            m = np.mean(agg[k][ri], 0)
            regm.append(m)
            flag = ''.join('X' if m[i] > bscore.REGIME_MAX[i] else '.' for i in range(5))
            print('  %-28s' % bphantom.REGIMES[ri][0], ' '.join('%.5f' % v for v in m), flag,
                  ' ratio', ' '.join('%.2f' % (m[i] / bscore.REGIME_MAX[i]) for i in range(5)))
        pm = np.mean(regm, 0)
        print('  POOLED', ' '.join('%.5f' % v for v in pm), ' ratio', ' '.join('%.2f' % (pm[i] / bscore.POOLED_MAX[i]) for i in range(5)))
    print('time', time.time() - t0)
