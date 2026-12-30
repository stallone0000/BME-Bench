"""Draw independent research cohorts. No model output or loss used for sampling."""
import gzip, json, random, sys, tempfile
import numpy as np
from grader import compile_engine, enum_patient_ref
from workloads import gen_tree_from_seed
rng=random.Random(int(sys.argv[1]))
with gzip.open('/tests/workloads.json.gz') as f:
    bank=json.load(f)
with tempfile.TemporaryDirectory() as td:
    lib=compile_engine(td)
    for cohort in bank["scored_cohorts"]:
        r=cohort["regime"]-1
        patients=[]
        for i in range(24):
            while True:
                a=gen_tree_from_seed(2*r+i%2,rng.randrange(1,2**50))
                w={(j,k) for k,row in enumerate(a["U"]) for j,x in enumerate(row[1:]) if x>.05}
                n=len(a["parent"])
                if not set(range(n))-set(a["parent"]) <= {j for j,k in w}: continue
                if len(set(k for j,k in w))!=len(a['O']) or len(w)>28:continue
                if np.min(a['U'])<0 or not np.allclose(np.sum(a['U'],1),1):continue
                try: z=enum_patient_ref(lib,a)
                except AssertionError:continue
                if not 350<=z['nH']<=2900 or not np.ptp(z['mcs'],axis=0).any():continue
                if r==1:
                    u,v=zip(*([(p,i) for i,p in enumerate(a['parent']) if i]+[(p,n+i) for i,(p,s) in enumerate(z['wits'])]))
                    labels=np.column_stack([z['z'],np.tile([s for p,s in z['wits']],(z['nH'],1))])
                    routes=labels[:,u]*8+labels[:,v]
                    distinct=np.sum(np.diff(np.sort(np.where(labels[:,u]==labels[:,v],-1,routes.astype(int)),axis=1),axis=1)!=0,axis=1)+(labels[:,u]!=labels[:,v]).all(1)
                    if not (z['mcs'][:,1]>distinct).any():continue
                patients.append(a)
                break
        cohort['patients']=patients
        print(r+1,cohort['call_index'],flush=True)
with open('/logs/verifier/workloads.json.gz','wb') as f:
    f.write(gzip.compress(json.dumps(bank,separators=(',',':')).encode(),mtime=0))
