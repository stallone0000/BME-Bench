import numpy as np
from pathlib import Path
import subprocess, sys, tomllib, hashlib
sys.path[:0]=['/workspace','/tests']
import wall, pipeline, grade
# Inspect the actual fixed modules, validating against independent references.
grade.check_source()
assert tomllib.loads(Path('/task.toml').read_text())['environment']['gpus']==0
rng=np.random.default_rng(257)
peak = np.zeros(4)
for m in range(12):
    c,d,r,y=wall.make(748211,m,8)
    geo=pipeline.SimulationGeometry(c)
    ecg=pipeline.PseudoEcgTetFromVM(c,geo)
    ep=pipeline.ElectrophysiologyAPDmap(geo)
    assert np.all(geo.edge[:,0]<geo.edge[:,1])
    assert np.isfinite(geo.S.data).all() and (geo.S.data>0).all()
    assert np.all(np.linalg.det(c['axes'])>.9999)
    k=ecg.kernels(c)
    challenges=[(d,r),(np.full_like(d,150.),np.zeros_like(r)),
                (np.full_like(d,400.),np.full_like(r,50.)),
                (rng.uniform(151,340,len(d)),rng.uniform(0,99,len(r)))]
    replay=max(abs(ecg.predict(c,a,b)-wall.forward(c,a,b)).max() for a,b in challenges)
    peak=np.maximum(peak,[abs(ep.generate_node_apd(c['template'])-wall.template(c)).max(),
                          abs(geo.S.sum(1)-1).max(),abs(k.sum(2)).max(),replay])
    # The nonlinear sensitivity on the linear atlas must match finite differences away from knots.
    import electrophysiology_functions as model
    problem=model.Problem(c,wall.template(c),ecg)
    x=rng.normal(size=74)
    q=rng.normal(size=74)
    e,A,v=problem.linearize(x,np.arange(37))
    eps=1e-6
    fd=(problem.linearize(x+eps*q,np.arange(37))[0]-problem.linearize(x-eps*q,np.arange(37))[0])/(2*eps)
    assert np.linalg.norm(A@q + fd)/np.linalg.norm(fd)<1e-5
print('template, row sum, constant potential, replay max',peak)
assert max(peak)<1e-8
print('all 12 passed including finite-difference Jacobian')
