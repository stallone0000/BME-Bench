from collections import Counter
import numpy as np
import phantoms as ph
import adapter
from brain_moe_encoder import instrument

model = instrument()
counts = Counter()
def count(m, i, o):
    counts[type(m).__name__] += 1
hooks = [m.register_forward_hook(count) for m in model.modules()]
cal, p, truth = ph.generate_subject(ph.REGIMES[4], 4807459)
out = model(cal,p)
for h in hooks:
    h.remove()
print('calls', counts)
assert np.array_equal(truth["O"],out[2])
for k, n in [('ExpertRouter',15),('DiffuseRouter',4),('DiffuseTimeRouterAttn',4),
             ('DiffuseSpaceRouterCrossAttn',16)]:
    assert counts[k] == n
m = adapter.subject_maps(p, truth['W'])
print('Cartesian max error', np.max(abs(m-truth['M'])))
assert np.max(abs(m-truth['M'])) < 1e-12
target = truth['X']
bold, state = ph.compute_clean_bold(p, m, truth['O'], target)
for key, arr in [('clean_bold',bold), ('state',state)]:
    print(key,'max discrepancy', np.max(abs(arr-truth[key])))
    assert np.max(abs(arr-truth[key])) < 1e-12
order, data = adapter.sessions(p)
rng = np.random.default_rng(8849)
runs = [adapter.Run(p,order,*r) for r in data]
fields = adapter.Fields(p,m[:,order],runs,truth['O'])
for i,r in enumerate(runs):
    x = fields.forward(i,target)
    y = rng.normal(size=x.shape)
    z = rng.normal(size=r.m.y.shape)
    def evaluate(b):
        return r.observe(r.linearize(b,False))
    eps = 1e-6
    diff = (evaluate(x+eps*y)-evaluate(x-eps*y))/(2*eps)
    evaluate(x)
    d = r.apply(y)
    jac_err = ph.rel_l2(d,diff)
    dual_err = abs((z*d).sum()-(r.adjoint(z)*y).sum())/np.linalg.norm(z)
    assert jac_err < 1e-8 and dual_err < 1e-10
    u = rng.normal(size=target.shape)
    v = fields.forward(i,u)
    assert np.isclose((v*y).sum(), (u*fields.back(i,y)).sum(), atol=1e-10, rtol=1e-12)
    a = r.project(x,r.unshifted)
    f = r.leak[:, 1:]
    obs = (1-f)*a+f*a[:,r.partner]
    err = np.max(abs((obs+obs[:,r.partner])-(a+a[:,r.partner])))
    assert err < 1e-12
    print('run',i,'Jacobian relative',jac_err,'adjoint residual',dual_err,'conservation',err)
q = p['context']
ref = model.condition(target,q)
for name, arr in [('permutation', model.condition(np.roll(target,1,axis=0),q)),
                  ('zero query',model.condition(target,np.zeros_like(q)))]:
    print(name, ph.rel_l2(arr,ref))
    assert ph.rel_l2(arr,ref) > .1
# A single pre-boundary event affects a later response well past the switch.
r = p['runs'][1]
cut = int(np.flatnonzero(r['epoch'])[0])
events = np.ones((len(r['epoch']), len(p['group'])))
s0,b0 = ph.adaptation(r,events)
events[cut-1] = 0.
s1,b1 = ph.adaptation(r,events)
assert np.array_equal(s0[:cut],s1[:cut])
assert np.all(b1[cut+3] > b0[cut+3])
print('suppression across epoch, change after four events',np.mean(b1[cut+3]-b0[cut+3]))
