"""Independent numerical and integration checks for the repair."""
import sys
sys.path[:0] = ['/workspace', '/tests']
import numpy as np
import bank
import workloads
net = bank.load()

def solve(p):
    w, d = net.model.separate(p)
    x = net.align(p, w, d)
    assert all(v.dtype == np.float64 and np.isfinite(v).all() for v in (w,d,x))
    assert abs(w).max() <= 4 and abs(d).max() <= 1 and x.min() >= 0 and x.max() <= 1.3
    assert np.all(w[:, [0, -1]] == 0)
    return w, d, x

p, truth = workloads.generate_benchmark_record(6, 37201645)
w, d, x = solve(p)
# A change of band units leaves the actual electrode observations unchanged.
gain = np.array([.0625, .25, .5, 1.])
q = dict(p, h=p['h']*gain[:, None], G=p['G']/gain, H=p['H']/gain)
u, v, z = solve(q)
for predicted, reference in ((u/gain[:,None], w), (v,d), (z,x)):
    err = abs(predicted-reference).max()
    print('rescale max delta', err)
    assert err < 1e-7

# A physically unchanged cap expressed in per-electrode instrument units.
unit = np.geomspace(.01, 100, len(p['sigma']))
q = dict(p, sigma=unit*p['sigma'])
for key in ('G','B','H','eeg'):
    q[key] = unit[:,None]*p[key]
for predicted, reference in zip(solve(q), (w,d,x)):
    err = abs(predicted-reference).max()
    print('sensor units max delta', err)
    assert err < 1e-7

# Exercise the hard clamp with gross saturation, then an unobservable input.
q = dict(p, eeg=20*p['eeg'])
u, _, _ = solve(q)
assert u.min() == -4 and u.max() == 4
print('clipped extrema', u.min(), u.max())
q = dict(p, valid=np.zeros_like(p['valid']), eeg=np.zeros_like(p['eeg']), h=np.zeros_like(p['h']))
assert all(np.all(v == 0) for v in solve(q))
print('zero-information check passed')

calls = []
hook = net.model.register_forward_hook(lambda m,args,r: calls.append(float(args[2][0])))
decode = lambda x: bank.render(net,x[:,:256],p['noise'][:32])
y = decode(x)
hook.remove()
assert len(calls)==25
print('velocity/endpoint evaluations', len(calls), 'parameters', sum(v.numel() for v in net.parameters()))
print('permuting conditioning changes decoded gain RMS by', np.mean((decode(x[::-1])-y)**2)**.5)
assert np.mean((decode(x[::-1])-y)**2)**.5 > .01
