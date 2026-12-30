"""Necessary cut bounds for any reweighting of the unchanged winner support."""
import json,gzip,tempfile
import numpy as np
import grader,assays,pipeline
with tempfile.TemporaryDirectory() as td:
    lib=grader.compile_engine(td)
bank=json.load(gzip.open('/tests/workloads.json.gz'))
failed=[0]*6
worst=0
old=0
for c in bank['scored_cohorts']:
    a=c['patients']
    theta,patients=pipeline.evaluate(a)
    infos=[grader.enum_patient_ref(lib,x) for x in a]
    theta=grader.solve_theta_exact([(u['mcs'].astype(float),.5*(grader.softmax_neg(7*u['go'][:,0])+grader.softmax_neg(4*u['go'][:,1]))) for u in infos])
    for u,(panel,scores) in zip(infos,patients):
        q=grader.softmax_neg(3*(u['mcs']@theta)+2*u['go'][:,0]+u['go'][:,1])
        z=assays.origin_codes(u['z'],u['K'],u['sigs'])
        target=np.bincount(z,q,minlength=32).reshape(8,4)
        s=np.zeros((8,4))
        for labels,w in panel:
            s.flat[z[u['z_to_idx'][bytes(labels)]]]+=w
        old=max(old,abs((s-target).sum(1)).max())
        shortfall=0.
        for subset in range(1,16):
            columns=np.flatnonzero([(subset>>j)&1 for j in range(4)])
            rows=np.flatnonzero(s[:,columns].any(1))
            gap=target[:,columns].sum()-target[rows].sum()-(len(rows)+len(columns))*1e-5
            shortfall=max(shortfall,gap)
        if shortfall>1e-10:failed[c['regime']-1]+=1
        worst=max(worst,shortfall)
print('Reweighting impossible by regime',failed,'total',sum(failed),'largest excess',worst,'max seed gap',old)
assert sum(failed)>0 and old<1e-5
