"""Cross-check scoring using pair enumeration and direct paths."""
import itertools as it
import random, tempfile, json, gzip
import numpy as np
import grader as ref, assays
import pipeline, v_optimizer as vo
def valid(a):
    p=a['parent']
    u=np.array(a['U'])
    s,w=np.where(u[:,1:]>.05)
    assert set(s)==set(range(len(a['O']))) and set(range(len(p)))-set(p)<=set(w),(p,w,s,a['O'])
    assert 1<=len(w)<=28 and u.min()>=0 and abs(u.sum(1)-1).max()<1e-10,(u.min(),u.sum(1))
    assert a['O'][0]==0 and abs(sum(a['O'])-1)<1e-10 and min(a['O'][1:])>0
    assert all(-1<j<i for i,j in enumerate(p) if i)
    assert len(p)<=30 and len(a['O'])<=7 and all(v>0 for v in a['snv'][1:])
seen=set()
for fn in ['/tests/workloads.json.gz','/audit/results/validation.json.gz']:
    b=json.load(gzip.open(fn))
    for c in b['scored_cohorts']:
        for a in c['patients']:
            valid(a)
            seen.add(json.dumps(a,sort_keys=True))
    for group in b['interface_cohorts']:
        for a in group:valid(a)
    for audit in b['recurrence_audits']:valid(audit['patient'])
assert len(seen)==1440
print(len(seen),'distinct patients, witness coverage, normalized fractions, boundary and temporal cases OK')
td=tempfile.TemporaryDirectory()
lib=ref.compile_engine(td.name)
rng=random.Random(921)
cases=[]
for _ in range(96):
    n=rng.randint(2,7)
    k=rng.randint(2,4)
    p=[-1]+[rng.randrange(i) for i in range(1,n)]
    w={(rng.randrange(n),d) for d in range(k)}
    w.update((u,rng.randrange(k)) for u in range(n) if u not in p or rng.random()<.5)
    U=np.zeros((k,n+1))
    for u,d in w:U[d,u+1]=.1
    U[:,0]=1-U.sum(1)
    cases.append(dict(parent=p,snv=[0]+[rng.randrange(1,30) for _ in p[1:]],
        U=U.tolist(),O=[0.]+[1/(k-1)]*(k-1)))
total=rec=front=0
for a,Y in zip(cases,vo.search([pipeline.expand(a) for a in cases]),strict=True):
    sol=ref.enum_patient_ref(lib,a)
    n,k=sol['N'],sol['K']
    p=a['parent']+[u for u,s in sol["wits"]]
    reps=[]
    triples={}
    for seq in it.product(range(k),repeat=n-1):
        z=[0,*seq]+[s for u,s in sol["wits"]]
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
    total+=len(reps)
    rec+=sum(x>0 for x in reps)
    front+=len(Y)
    flags=vo.features(pipeline.expand(a),a['O'],sol['z'])[1]
    bits=(sol['z'][:,:,None]==np.arange(k)).reshape(len(Y),-1)
    codes=np.zeros(len(Y),int)
    for cand in (flags,flags,flags,bits,bits):
        gains=np.zeros(cand.shape[1])
        for i,j in it.combinations(range(len(Y)),2):
            if codes[i]==codes[j]:gains+=cand[i]!=cand[j]
        codes=codes*2+cand[:,gains.argmax()]
    assert np.array_equal(codes,vo.partition(flags,bits))
    assert np.array_equal(codes,assays.origin_codes(sol['z'],k,sol['sigs']))
print('cases, histories, repeat-bearing, eligible',len(cases),total,rec,front)
# Sum over mutually exclusive epochs of first quality loss.
def full(bits,out):
    a,b,c,d,e=bits
    markers=(a,e if out[0] else d,c if out[1] else b,d if out[0] else e,b if out[1] else c)
    val=0.
    for duration in range(6):
        prob=.72 if duration else .28
        for t,(x,y) in enumerate(zip(markers,out)):
            left=.80**sum(out[:t])*.98**out[:t].count(0)*.94**sum(markers[:t])
            p=left*[[.10,.58],[.025,.97]][int(duration>t)][x]
            prob*=p if y else 1-p
            if t<duration and t<4:
                damage=.16 if y else .025
                prob*=damage if t+1==duration else 1-damage
        val+=prob
    return val
def prefixes(p):
    yield p
    if len(p)<5:
        for x in [0,1]:yield from prefixes((*p,x))
L,P=vo.evidence()
idx={p:i for i,p in enumerate(prefixes(()))}
for i,bits in enumerate(it.product(range(2),repeat=5)):
    full_path={o:full(bits,o) for o in it.product(range(2),repeat=5)}
    for j,p in enumerate(sorted(idx,key=lambda p:(len(p),p))):
        v=sum(prob for y,prob in full_path.items() if y[:len(p)]==p)
        assert max(abs(v-L[idx[p],i]),abs(v-assays.L[j,i]))<1e-13
        assert assays.W[j]==P[idx[p]]==1/(6*2**len(p))
print('2016 prefix likelihoods including latent damage and depletion OK')
for c in b['scored_cohorts']:
    a=c['patients'][0]
    sol=ref.enum_patient_ref(lib,a)
    z=sol['z']
    h,n=z.shape
    k=len(a['O'])
    feats=vo.features(pipeline.expand(a),a['O'],z)
    code=vo.partition(feats[1],feats[0])
    assert np.array_equal(code,assays.origin_codes(z,k,sol['sigs']))
    feats.append(np.eye(32)[code])
    q=np.arange(1,h+1,dtype=float)
    q/=q.sum()
    v=q[::-1]
    errors=assays.errors(sol,code,q,v)
    scores=[]
    for arr,d in zip(feats,[n,n,k,n,1]):
        products=[]
        for w in (q,v):
            post=L[:,code]*w
            post/=post.sum(axis=1,keepdims=True)
            products.append(post@arr.reshape(h,-1))
        scores.append(np.sqrt(P@np.sum((products[0]-products[1])**2,axis=1)/d))
    def odds(seq,prior):
        return np.log((L[idx[seq+(1,)],code]@prior)/(L[idx[seq+(0,)],code]@prior))
    scores.append(np.sqrt(sum((odds(p,q)-odds(p,v))**2/(3*2**len(p)) for p in idx if 1<len(p)<5)))
    np.testing.assert_allclose(errors,scores,atol=1e-12)
print('30 independent checks on both marker panels and six conditional metrics OK')
