import io,json,subprocess,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
from phantom import generate,T,V

root=Path(__file__).parent
logs=Path('/logs/verifier')
axes='Retained Censored Run Windows Change Cohort'.split()
limits=np.loadtxt(root/'limits.txt',usecols=range(1,7))
edges=np.triu_indices(V,1)
def rms(x,axis=None):
    return np.sqrt(np.mean(np.square(x),axis=axis))
def corr(x):
    values=[]
    for a in [x,*np.split(x,5,axis=-2)]:
        assert np.all(np.ptp(a,axis=-2)>0)
        b=(a-a.mean(axis=-2,keepdims=True)).reshape(-1,V)
        b/=np.linalg.norm(b,axis=0)
        values.append(b.T@b)
    return np.stack(values)
def score(scan,clean,y,arrays):
    signal,s,c,d,e=arrays
    mask=scan['valid']
    assert np.max(abs(signal-np.where(mask,y,0)))<1e-10
    assert all(np.isfinite(a).all() for a in arrays)
    assert np.max(abs(s))<=10
    basis = scan["basis"]
    coefficients = np.linalg.lstsq(basis,s,rcond=None)[0]
    assert np.max(abs(s-basis@coefficients))<=1e-7
    assert np.max(abs(c-corr(s)))<=1e-7
    for a in [d,e]:
        assert np.max(abs(a))<=1+1e-7
        assert np.max(abs(a-a.transpose(0,2,1)))<=1e-7
        assert np.max(abs(a.diagonal(axis1=1,axis2=2)-1))<=1e-7
        assert np.linalg.eigvalsh(a,UPLO='L').min()>=-1e-7
    delta=d-corr(clean[0])
    cohort=e-corr(clean[1:])
    A=np.eye(6)[scan['network']]
    A/=A.sum(0)
    err=s-clean[0]
    return [rms(err[mask]),rms(err[~mask]),rms(delta[0][edges]),
            rms(delta[1:][:,edges[0],edges[1]]),rms(A.T@np.diff(delta[1:],axis=0)@A),
            rms(cohort[:,edges[0],edges[1]])]

def evaluate(p):
    errors=[]
    for i in [*range(24),0]:
        raw,scan,clean,y=generate(i)
        data=io.BytesIO()
        np.savez(data,**scan,**{'_'+str(j):a for j,a in enumerate(raw)})
        p.stdin.write((str(data.tell())+'\n').encode()+data.getvalue())
        p.stdin.flush()
        def read(shape):
            return np.frombuffer(p.stdout.read(int(np.prod(shape))*8),np.float64).reshape(shape)
        arrays=[read((T,V)),read((T,V))]+[read((6,V,V)) for _ in range(3)]
        if i==0 and errors:
            assert all(np.array_equal(a,b) for a,b in zip(first,arrays))
            break
        if i==0:
            first=arrays
        errors.append(score(scan,clean,y,arrays))
        cases[i].update(passed=True,errors=errors[-1])
    p.stdin.close()
    assert p.wait()==0
    rows=rms(np.array(errors).reshape(12,2,6),1)
    for j,row in enumerate([*rows,rms(rows,0)]):
        for k,value in enumerate(row):
            cases[24+j*6+k].update(error=value,passed=bool(value<=limits[j,k]))

cases=[dict(family='integrity',scan=i,passed=False) for i in range(24)]
for j,lim in enumerate(limits):
    for k,axis in enumerate(axes):
        cases.append(dict(family=f'R{j+1:02}' if j<12 else 'Pooled',
                          axis=axis,limit=lim[k],passed=False))
def report():
    def counts(items):
        n=sum(c['passed'] for c in items)
        return {'total':len(items),'pass':n,'fail':len(items)-n}
    families={f:counts([c for c in cases if c['family']==f]) for f in dict.fromkeys(c['family'] for c in cases)}
    result=dict(counts=counts(cases),families=families,cases=cases)
    (logs/'results.json').write_text(json.dumps(result,allow_nan=False))
    if not result['counts']['fail']:
        (logs/'reward.txt').write_text('1.0\n')
report()
p=subprocess.Popen([sys.executable,'-IB',str(root/'worker.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
try:
    evaluate(p)
except Exception as exc:
    print("Evaluation stopped",type(exc).__name__)
finally:
    p.kill()
    p.wait()
    report()
