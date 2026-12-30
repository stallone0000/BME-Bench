"""Small exhaustive cross-checks independent of the two searches."""
import itertools as it
import random, subprocess, runpy
import numpy as np
import grader as ref, workloads as gen
import pipeline, v_optimizer as vo
from followup import LIKELIHOOD, IMPORTANCE,measure
from bank import SEEDS
other=runpy.run_path('/audit/results/bank-798413.py')['SEEDS']
assert len(set(sum(SEEDS+other,[])))==1440
def valid(a):
    p=a['parent']
    w,s=ref.extract_witnesses(a)
    u=np.array(a['U'])
    assert set(s)==set(range(len(a['O']))) and set(range(len(p)))-set(p)<=set(w),(p,w,s,a['O'])
    assert 1<=len(w)<=28 and u.min()>=0 and abs(u.sum(1)-1).max()<1e-10,(u.min(),u.sum(1))
    assert a['O'][0]==0 and abs(sum(a['O'])-1)<1e-10 and min(a['O'][1:])>0
    assert all(-1<j<i for i,j in enumerate(p) if i)
for seeds in (SEEDS,other):
    for j,row in enumerate(seeds):
        for i,s in enumerate(row):valid(gen.gen_tree_from_seed(2*(j//5)+i%2,s))
for _,cohort in gen.generate_boundary_cohorts():
    for a in cohort:valid(a)
for _,a,_ in gen.generate_recurrence_audits():valid(a)
print('1440 unique seeds, complete witness coverage, normalized fractions, boundary and temporal cases OK')
subprocess.run(['g++','-O3','-shared','-fPIC','/tests/exact_engine.cpp','-o','/tmp/ref.so'],check=True)
lib=ref.load_exact_lib('/tmp/ref.so')
rng=random.Random(921)
cases=[]
for _ in range(96):
    n=rng.randint(2,7)
    k=rng.randint(2,4)
    p=[-1]+[rng.randrange(i) for i in range(1,n)]
    w={(rng.randrange(n),d) for d in range(k)}
    w.update((u,rng.randrange(k)) for u in range(n) if u not in p or rng.random()<.5)
    cases.append(dict(parent=p,snv=[0]+[rng.randrange(1,30) for _ in p[1:]],
        U=gen._make_U_matrix(n,k,sorted(w),rng).tolist(),O=[0.]+[1/(k-1)]*(k-1)))
total=rec=front=0
for a,Y in zip(cases,vo.search([pipeline.expand(a) for a in cases]),strict=True):
    sol=ref.solve_patient_ref(lib,a)
    n,k=sol['N'],sol['K']
    p=a['parent']+sol['wc']
    reps=[]
    triples={}
    for seq in it.product(range(k),repeat=n-1):
        z=[0,*seq]+sol['ws']
        mig={i:(z[u],z[i]) for i,u in enumerate(p) if i and z[u]!=z[i]}
        repeated=set()
        for i,r in mig.items():
            u=p[i]
            while u>0:
                if mig.get(u)==r:repeated.add(u)
                u=p[u]
        reps.append(len(repeated))
        triples[tuple(z[:n])]=(len(mig),len(set(mig.values()))+len(repeated),len(set(x for x,y in mig.values())))
    uniq=set(triples.values())
    good={x for x in uniq if not any(y!=x and all(u<=v for u,v in zip(y,x)) for y in uniq)}
    truth={z:x for z,x in triples.items() if x in good}
    assert set(truth)==set(map(tuple,Y))
    assert truth==dict(zip(map(tuple,sol['z']),map(tuple,sol['mcs'])))
    labels=list(triples)
    for i in range(0,len(reps),96):
        assert pipeline.recurrences(a,labels[i:i+96])==reps[i:i+96]
    assert np.array_equal(ref.eval_batch_ref(lib,a,labels)[1],reps)
    total+=len(reps)
    rec+=sum(x>0 for x in reps)
    front+=len(Y)
    flags=vo.features(pipeline.expand(a),a['O'],sol['z'])[1]
    codes=np.zeros(len(Y),int)
    for _ in range(3):
        gains=np.zeros(n)
        for i,j in it.combinations(range(len(Y)),2):
            if codes[i]==codes[j]:gains+=flags[i]!=flags[j]
        codes=codes*2+flags[:,gains.argmax()]
    assert np.array_equal(codes,vo.partition(flags))
    q=np.arange(1,len(Y)+1,dtype=float)
    q/=q.sum()
    v=q[::-1]
    errors,gap,_=measure(a,sol,q,sol['z'],v)
    assert abs(gap-max(abs(np.bincount(codes,v-q))))<1e-12
    feats=vo.features(pipeline.expand(a),a['O'],sol['z'])
    feats.append(flags[:,:,None]&flags[:,None,:])
    L,P=vo.evidence()
    scores=[]
    for arr,d in zip(feats,[n,n,k,n,n*n]):
        products=[]
        for w in (q,v):
            post=L[:,codes]*w
            post/=post.sum(axis=1,keepdims=True)
            products.append(post@arr.reshape(len(q),-1))
        scores.append(np.sqrt(P@np.sum((products[0]-products[1])**2,axis=1)/d))
    np.testing.assert_allclose(errors,scores,atol=1e-12)
print('cases, histories, repeat-bearing, eligible',len(cases),total,rec,front)
# Independent path probabilities by enumerating full three-bit outcomes.
def full(bits,out):
    path=[0,2,1] if out[0] else [0,1,2]
    val=0
    for prior,hit,fp in [(.72,.95,.04),(.28,.54,.12)]:
        remain=1.
        for j,sign in zip(path,out):
            p=remain*(hit if bits[j] else fp)
            prior*=p if sign else 1-p
            if sign:remain*=.74
        val+=prior
    return val
def prefixes(p):
    yield p
    if len(p)<3:
        for x in [0,1]:yield from prefixes((*p,x))
for i,b in enumerate(it.product(range(2),repeat=3)):
    for j,p in enumerate(prefixes(())):
        v=sum(full(b,p+rest) for rest in it.product(range(2),repeat=3-len(p)))
        assert abs(v-LIKELIHOOD[j,i])<1e-13 and IMPORTANCE[j]==.25/2**len(p)
print('120 prefix likelihoods including quality mixture and remaining specimen OK')
