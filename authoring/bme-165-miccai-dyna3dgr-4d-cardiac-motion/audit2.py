"""Independent physical and numerical audits, run in the grading image."""
from pathlib import Path
import numpy as np
import phantom_suite as g, native
import json, sys
ref = g.compile_ref_kernel(Path('/tests/ref_kernel.cpp'),Path('/tmp/ref.so'))
lib = native.compile_grid()
def check_path():
    rng=np.random.default_rng(17)
    # Linear, quadratic, cubic and interior violations between the old samples.
    d = np.array([np.zeros((3,3)),np.diag([-1.97,-1.97,0.])])
    spatial = np.eye(3)[None]
    lo,hi=g.check_jacobian_path(spatial,d)
    assert abs(lo)<1e-12 and abs(hi-1)<1e-12
    # The moving 2x2 block has determinant 0.39+1.6*(x-.125)^2.
    c=np.sqrt(.39)
    A=lambda x:np.array([[c,np.sqrt(1.6)*(x-.125)],[-np.sqrt(1.6)*(x-.125),c]])
    # Trim curvature so the far endpoint stays below the upper threshold.
    mat=np.tile(np.eye(3),(3,1,1))
    for k,x in enumerate((0.,1.),1):
        mat[k,:2,:2]=A(x)
        mat[k,0,1]*=.94
        mat[k,1,0]*=.94
    assert min(np.linalg.det((1-x)*mat[k]+x*mat[(k+1)%3]) for x in np.arange(5)/4 for k in range(3))>.4
    lo,hi=g.check_jacobian_path(spatial,mat-np.eye(3))
    assert abs(lo-.39)<1e-12 and hi<1.6
    print("Interior certificate",lo,hi)
    for _ in range(200):
        d=rng.normal(size=(4,3,3))
        d[0]=0.
        vals=[]
        for A,B in zip(d,np.roll(d,-1,axis=0)):
            x=np.array([0.,.25,.5,1.])
            p=np.polynomial.Polynomial.fit(x,[np.linalg.det(np.eye(3)+A+t*(B-A)) for t in x],3)
            vals.extend([p(0),p(1)])
            vals.extend(p(t.real) for t in p.deriv().roots() if t.imag==0 and 0<t.real<1)
        assert np.allclose(g.check_jacobian_path(spatial,d),[min(vals),max(vals)],atol=1e-11,rtol=0)
    print("200 closed paths agree with independent polynomial fits")
check_path()
def suite(seed):
    g.SEED=seed
    cases,truths=g.generate_suite(ref)
    masserr=qerr=0.
    for c,t in zip(cases,truths):
        assert (c['cine'][~c['valid']]==0.).all()
        for key in ('profile','mix','alternate','weights'):
            assert (c[key]>=0).all() and abs(c[key].sum(-1)-1).max()<1e-12
        for key in ('power','noise'):
            assert c[key].shape==()
        T,D,H,W=c['valid'].shape
        energy=0.
        for z,j in np.ndindex(D,T):
            even=c['mix'][z,j,:,None]*c['profile'][:,z,:]
            odd=c['alternate'][z,j,:,None]*c['profile'][:,z,:]
            energy+=c['valid'][j,z].sum()*(np.sum((even+odd)**2)+np.sum((even-odd)**2))/4
        qerr=max(qerr,abs(np.sqrt(energy/c['cine'].size)-t['Q']))
        U,F,C,G,J,Sig,P,box,peak=g.compute_kinematics(c,t['d'],t['s'],t['a'])
        masserr=max(masserr,abs(np.sqrt(np.linalg.det(Sig))*peak-t['a']*c['width'].prod(-1)).max())
        assert np.allclose(G, np.eye(3)+t['d'].transpose(0,2,1)[:,None]@c['spatial'])
        m=g.compute_m(c,C,Sig,t['drive'])
        assert (m>0).all() and (m<=1).all()
        # Scalar form of the pulse update using L^T q for RF visibility.
        v=np.ones((2,len(c['center'])))
        for j,pulse in enumerate(c['tag']):
            q=pulse[:3]
            proj=np.einsum('i,nij->nj',q,G[j]@c['basis'])*F[j]*c['width']
            depth=pulse[4]*np.exp(t['drive'][j])
            v[0]*=1-depth*(1+np.exp(-.5*(proj**2).sum(-1))*np.cos(C[j]@q+pulse[3]))
            v[1]*=1-c['bound']*depth
            v=1+np.einsum('nij,jn->in',c['recovery'][j],v-1)
            assert abs(v[0]-m[j+1]).max()<1e-12
    print("seed",seed,"subjects",len(cases),"mass and Q errors",masserr,qerr)
    assert masserr<1e-11 and qerr<1e-12
suite(g.SEED)
for seed in sys.argv[1:]:
    suite(int(seed))
# Inputs, scanner and physiological panel independence.
import hashlib
def sample(panel,seed):
    g.PANEL=panel
    g.SEED=seed
    data=[]
    for r,i in np.ndindex(4,6):
        c,t=g._generate_one_sequence(ref,r,i)
        def digest(x):return hashlib.sha256(x.tobytes()).digest()
        data.append([digest(x) for x in [c['cine'],t['b'],t['drive'],t['leak'],t['U'],t['F'],t['V'],c['valid']]])
    return data
if sys.argv[1:]:
    first=int(Path('/tests/phantom_suite.py').read_text().split('\nSEED = ')[1].splitlines()[0])
    s=sample(g.PANEL,first)
    h=sample(g.PANEL,int(sys.argv[1]))
    assert all(all(x!=y for x,y in zip(a[:4],b[:4])) and a[4:]==b[4:] for a,b in zip(s,h))
    print('All 24 scanner histories, drift, leakage and measured volumes changed on the matched panel')
    f=Path('/audit/runs/r2/population/roots.json')
    if f.exists():
        roots=json.loads(f.read_text())
        z=sample(roots[:3],roots[3])
        assert all(all(x!=y for x,y in zip(a,b)) for a,b in zip(s,z))
        print('All 24 measurement, motion, shape, equilibrium, scanner and mask digests changed on the independent panel')
    f=Path('/audit/runs/r2/transfer/tests/phantom_suite.py')
    if f.exists():
        import importlib.util
        spec=importlib.util.spec_from_file_location('load_transfer',f)
        g=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(g)
        z=sample(g.PANEL,g.SEED)
        assert all(all(x!=y for x,y in zip(a[:7],b[:7])) and a[7]==b[7] for a,b in zip(s,z))
        print('Regional transfer changed all 24 measurement, motion, shape, equilibrium and scanner digests with fixed masks')
