import sys, time, numpy as np
sys.path.insert(0, '/workspace'); sys.path.insert(0, '/dev')
import torch; torch.set_num_threads(2)
import bank, bgen, bmetrics as M
net = bank.load()
for seed in range(3):
    p, tr = bgen.make_record(1000 + seed)
    x = tr['x']; g = x ** 1.6
    t0 = time.time(); y = bank.render(net, x, p['noise']); t1 = time.time()
    e = M.errors(y, g, tr['d'], tr['d'])
    print('seed', seed, 'render %.2fs' % (t1 - t0), {k: round(v, 4) for k, v in e.items()}, 'xmax', x.max(), 'sat', (x >= 1.3).mean(), 'hmax', np.abs(np.fft.rfft(p['h'], 64, axis=1)).max(1).round(2), 'wmax', np.abs(tr['w']).max().round(2))
    for name, xx in [('noise.02', np.clip(x + 0.02 * np.random.default_rng(0).standard_normal(x.shape), 0, 1.3)),
                     ('noise.05', np.clip(x + 0.05 * np.random.default_rng(0).standard_normal(x.shape), 0, 1.3)),
                     ('shift.1', np.clip(bgen.warp(x, np.full(x.shape[1], 0.1)), 0, 1.3)),
                     ('shift.25', np.clip(bgen.warp(x, np.full(x.shape[1], 0.25)), 0, 1.3)),
                     ('scale.97', x * 0.97), ('blur', np.clip(np.apply_along_axis(lambda r: np.convolve(r, [.1, .8, .1], 'same'), 1, x), 0, 1.3))]:
        yy = bank.render(net, xx, p['noise'])
        e = M.errors(yy, g, tr['d'], tr['d'])
        print('   ', name, {k: round(v, 4) for k, v in e.items() if k != 'drift'})
