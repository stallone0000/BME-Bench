import numpy as np
import torch
from scipy.special import erf
from phantoms import generate
from metrics import evaluate

errors = []
for source in (42516,80419527):
    for regime in range(12):
        plate,field,prob,model = generate(source,regime)
        assert (evaluate(plate, field, prob, model, field)==0).all()
        # Direct marker array and score reconstruction without the transport function.
        y = plate['x'][:,None] + model.direction[:,None]*field[...,None]
        linear = model.score[:,None] + field
        with torch.no_grad():
            neural = -model.phi(torch.from_numpy(y.reshape(-1,48))).numpy().reshape(field.shape)
        assert np.max(abs(neural-linear)) < 1.e-10
        observed = np.stack((linear[:,::2],(y[:,::2]*plate['reporter'][:,None,None]).sum(-1)+plate['bias'][:,None,None]),2)
        cut = np.pad(plate['edge'],((0,0),(0,0),(1,1)),constant_values=(-np.inf,np.inf))
        z = (cut[:,None,:,None]-observed[...,None])/(np.sqrt(2)*plate['sigma'][:,None,:,None,None])
        mass = np.diff(.5*erf(z),axis=-1).mean(axis=3)
        test = (plate['mix']@mass.reshape(len(mass),5,-1)).reshape(prob.shape)
        errors.append([np.max(abs(test-prob)), np.max(abs(linear-neural)),
                       np.max(abs(np.linalg.norm(model.direction,axis=2)-1))])
        for wrong in (np.full_like(field,np.nan), -field, field[:,::-1].copy(),
                      field[:,:,:-1], field.astype('f'), np.full_like(field,6.01)):
            try:
                evaluate(plate,field,prob,model,wrong)
            except ValueError:
                continue
            raise AssertionError()
        shuffled = np.zeros_like(field)
        shuffled[0,:,model.score[0].argmin()] = .5
        try:
            evaluate(plate,field,prob,model,shuffled)
        except ValueError as err:
            assert 'rank' in str(err)
        else:
            raise AssertionError()
print("plates",len(errors),"max errors in mass, score, unit length",np.max(errors,axis=0))
assert np.max(errors)<1.e-10
