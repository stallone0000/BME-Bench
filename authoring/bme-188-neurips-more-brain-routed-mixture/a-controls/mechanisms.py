from collections import Counter
import numpy as np
import phantoms_hidden as ph
import adapter
from brain_moe_encoder import instrument
from threadpoolctl import threadpool_limits

threadpool_limits(limits=1, user_api='blas')
def rel(a,b):
    return np.linalg.norm(a-b)/np.linalg.norm(b)
model = instrument()
counts = Counter()
def count(m, i, o):
    counts[type(m).__name__] += 1
hooks = [m.register_forward_hook(count) for m in model.modules()]
cal, p, truth = ph.make_subject(4807459, ph.REGIMES[-1][1])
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
order, data = adapter.sessions(p)
rng = np.random.default_rng(8849)
runs = [adapter.Run(p,order,*r) for r in data]
fields = adapter.Fields(p,m[:,order],runs,truth['O'])
for i,(r,t) in enumerate(zip(runs,truth['test_truths'])):
    r.phase = t['phase']
    r.label = t['u_true']
    r.set_mix()
    alias = r.raw['alias']
    assert np.all(np.take_along_axis(alias,alias,1) == np.arange(len(order)))
    assert np.array_equal(np.sort(r.drain),np.arange(len(order)))
    x = fields.forward(i,target)
    carry = truth['test_truths'][i-1]['end'][order] if i else 0.
    v, end = r.linearize(x,False,carry)
    slow = r.pools(x*x/(.64+x*x),carry)[0]
    assert np.max(abs(slow-t['S_true'][:,order])) < 1e-12
    assert np.max(abs(end-t['end'][order])) < 1e-12
    amp = x/(1+r.strength*(r.history @ (x*x/(.64+x*x)))+r.tonic*slow)
    assert np.max(abs(v[0]+v[1]-amp)) < 1e-12
    d = r.project(v)
    err = np.max(abs(d-t['D_true'][r.raw['keep']][:,order]))
    assert err < 1e-12
    mixed = r.mix(d)
    residual = np.max(abs((mixed+mixed.ravel()[r.idx])-(d+d.ravel()[r.idx])))
    assert residual < 1e-12
    print('run', i, 'tissue', err,'pair sum',residual)
    if i:
        baseline = r.project(r.linearize(x,False)[0])
        print('reset bias',rel(baseline,d))
        assert rel(baseline,d) > .01
def eval_model(x, tangent=False):
    carry=0.
    stack=[]
    for i,r in enumerate(runs):
        b = fields.forward(i,x)
        if tangent:
            v,carry = r.apply(b,carry)
        else:
            parts,carry = r.linearize(b,False,carry)
            v = r.observe(parts)
        stack.append(v)
    return stack
u = rng.normal(size=target.shape)
eps=1e-6
plus = eval_model(target+eps*u)
minus = eval_model(target-eps*u)
eval_model(target)
dy=eval_model(u,True)
tail=0.
lhs=rhs=0.
for i in reversed(range(len(runs))):
    z = rng.normal(size=dy[i].shape)
    b,tail = runs[i].adjoint(runs[i].m.q.T @ z,tail)
    lhs += (z*dy[i]).sum()
    rhs += (fields.back(i,b)*u).sum()
    jac_err=rel((plus[i]-minus[i])/(2*eps),dy[i])
    assert jac_err < 1e-8
    print('run',i,'Jacobian relative',jac_err)
print('joint duality residual',abs(lhs-rhs)/abs(lhs))
assert abs(lhs-rhs) < 1e-10 * abs(lhs)
q = p['context']
ref = model.condition(target,q)
for name, arr in [('permutation', model.condition(np.roll(target,1,axis=0),q)),
                  ('zero query',model.condition(target,np.zeros_like(q)))]:
    print(name, rel(arr,ref))
    assert rel(arr,ref) > .1
