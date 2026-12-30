"""Independent consistency probes for the transport, optics and causal state."""
import sys
sys.path[:0] = ['/tests','/workspace']
import numpy as np
from phantoms import generate, readout, REGIMES
from verify import evaluate, SEED
from panel.ot import Transport, kinetics, hist

peak = np.zeros(4)
for root in [SEED, int(sys.argv[1])]:
    for i in range(len(REGIMES)):
        prior = 0.
        for p,end,prob,geom in generate(root,i):
            case = p,end,prob,geom
            row,_,bad = evaluate(case,end,prior,0.)
            assert not bad and not np.any(row)
            prior = end
            peak[0] = max(peak[0],np.max(abs(prob.sum(-1)-1)))
        peak[1] = max(peak[1],np.max(abs(np.linalg.norm(geom.direction,axis=2)-1)))
        score = geom.field(geom.transport(np.full_like(end,3.)))[0]
        peak[2] = max(peak[2],np.max(abs(score-geom.score[:,None]-3)))
        if i==0:
            assert 'reservoir' in evaluate(case,np.full_like(end,3.01),0.,0.)[2]
            assert 'lower' in evaluate(case,np.full_like(end,-.01),0.,0.)[2]
            assert 'irreversible' in evaluate(case,np.zeros_like(end),end,0.)[2]
            step = end.copy()
            step[:,0,:] = 3.
            assert 'monotone' in evaluate(case,step,0.,0.)[2]
            step = np.zeros_like(end)
            step[0,:,geom.score[0].argmin()] = 3.
            assert 'rank' in evaluate(case,step,0.,0.)[2]
            for invalid in (end.astype('f4'), end[:1], np.full_like(end,np.nan)):
                try:
                    evaluate(case,invalid,0.,0.)
                except ValueError:
                    continue
                raise AssertionError('accepted malformed field')

rng = np.random.default_rng(915)
history = []
drug = 0.
for p,_,_,_ in generate(SEED,0):
    drug = p['pulse']*p['dose'] + p['retain']*drug
    history.append((np.log(drug),p['dt'],p['fraction']))
m = Transport(p)
m.setup(p)
params = m.center + rng.normal(0,.024,m.center.shape)
dr = rng.normal(0,.2,m.center.shape)
dx = 1e-5
def prediction(coeff):
    for step,partial in kinetics(coeff,m.basis,history):
        yield hist(step,partial,m.basis,m.optics,p['mix'])
for (prob,J),(plus,_),(minus,_) in zip(prediction(params),prediction(params+dx*dr),prediction(params-dx*dr)):
    numerical = ((plus-minus)/(2*dx)).reshape(len(params),-1)
    analytic = (J @ dr.reshape(len(params),-1,1))[:,:,0]
    peak[3] = max(peak[3],np.max(abs(numerical-analytic)))
field = next(kinetics(params,m.basis,history,True))
field = np.take_along_axis(field,m.order.argsort(axis=1)[:,None],axis=2)
clean = readout(m,p,field)
s = np.take_along_axis(field,m.order[:,None],axis=2)[:,::2]
fake = np.zeros((len(s),5,4,s.shape[-1]))
predicted = hist(s,fake,m.basis,m.optics,p['mix'])[0]
discrepancy = abs(predicted.reshape(clean.shape)-clean).max()
assert max(peak)<1e-8 and discrepancy<1e-12
print('80 truth epochs zero, malformed and physical probes rejected')
print('max mass, unit, ray, directional derivative discrepancies',peak)
print('max probability discrepancy',discrepancy)
