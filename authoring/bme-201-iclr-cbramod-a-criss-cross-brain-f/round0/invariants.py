import sys, json
sys.path[:0]=['/workspace','/tests']
from phantom import *
from bench import measure
torch.set_num_threads(1)
for i,case in enumerate(CASES):
    rng=np.random.default_rng([int(sys.argv[1]),i])
    model=sensor(int(rng.integers(2**31)))
    inputs=stimulus(rng,case)
    z, ref=calibrate(model,*inputs)
    a=ref.numpy()
    y,sig,x,h,bad=record(rng,case,a)
    g=len(x)//3
    _,res=measure(model,*inputs)
    sol,u=model.recover(res,torch.from_numpy(y),sig,case[5],case[6],g)
    sol,u=sol.numpy(),u.numpy()
    nn=np.flatnonzero(np.any(sol,axis=1))
    volts=inputs[-1].numpy()[nn][:,inputs[1].numpy()[0]].reshape(len(nn),-1).T.astype(float) @ sol[nn]
    truth=inputs[-1].numpy()[nn][:,inputs[1].numpy()[0]].reshape(len(nn),-1).T.astype(float) @ x[nn]
    residual=np.linalg.norm(y-a[:,:3*g]@sol-a[:,3*g:]@u,axis=1)
    ids=np.flatnonzero(np.any(sol.reshape(g,-1),axis=1))
    sv=np.linalg.svd(sol.reshape(g,3,-1)[ids],compute_uv=False)
    print(json.dumps(dict(case=i,rank=float(max(sv[:,1]/sv[:,0])),peak=float(abs(volts).max()),
      relative=float(np.linalg.norm(volts-truth)/np.linalg.norm(truth)),
      source=float(abs(sol).max()),nuisance=float(abs(u).max()),
      sites=len(ids),correct=bool(np.array_equal(ids,np.flatnonzero(np.any(x.reshape(g,-1),axis=1)))),
      faults=len(bad),gap=float(residual[bad].min()/np.delete(residual,bad).max()))),flush=True)
