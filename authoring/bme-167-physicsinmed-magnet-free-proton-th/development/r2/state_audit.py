import numpy as np
from physics_ref import replay_case, validate_case_schema
from worker import delivered
from hidden_cases import build_six_regimes
n = 5
c = dict(lab=np.arange(3), live=np.array([[1,1,0,1,0],[1,0,1,0,1]]),
         stage=np.array([0,1,1,2,2]), origin=np.log(2)*28000*np.array([0,1,1,2,2]),
         gates=np.tile([[0,200]],(n,1)), delay=np.tile([[0,130]],(n,1)),
         dwell=np.ones(n)*73,ranges=np.tile([[64,70]],(n,1)),
         fill=np.array([10,7,8,7,6]), capacity=np.array([10]),
         beta=np.tile([.21,.13],(n,1)),
         loss=np.array([[11,4],[12,5],[13,3],[14,1],[15,2]]))
ids=np.arange(n)*4+3
b=np.full((2,n*4,3),999.)
b[0,ids[[0,1,3]]]=[[3,1,2],[4,2,3],[2,0,1]]
b[1,ids[[0,2,4]]]=[[4,2,1],[3,1,1],[4,1,3]]
w=np.ones(n)
f=np.array([[1,np.exp(-.26),0,np.exp(-.455),0],[1,0,np.exp(-.26),0,np.exp(-.325)]])
m=replay_case(c,b,ids,w)
assert m['charge_ok'] and m['heat']==7.
np.testing.assert_allclose(delivered(c,ids,w),f,rtol=1e-14)
np.testing.assert_allclose(m['C2'],np.einsum('si,siv->sv',f,b[:,ids]),rtol=1e-14)
t1=3+4*f[0,1]
t2=4+3*f[1,2]
np.testing.assert_allclose(m['interim'],np.sqrt(((3-10/3)**2+(4-10/3)**2+(t1-20/3)**2+(t2-20/3)**2)/4),rtol=1e-14)
for injected,violations,terminal in [([10,9,8,5,6],1,[0,0]),([7,9,9,8,8],2,[0,0]),([10,7,8,8,6],0,[1,0])]:
    m=replay_case(dict(c,fill=np.array(injected)),b,ids,w)
    assert not m['charge_ok'] and m['charge_terminal']==terminal and m['charge_violations']==violations
w[1]=0
m=replay_case(c,b,ids,w)
np.testing.assert_allclose(delivered(c,ids,w)[0,3],np.exp(-.13))
np.testing.assert_allclose(delivered(c,ids,w)[1],f[1])
assert not m['charge_ok']
print('PASS shared parent, independent siblings, nonterminal heat peak, zero pulse, thermal attenuation, accumulated dose and interim RMS')
print('PASS pre-extraction overflow, temporary deficit, stranded charge, exact terminal equality')
for _,name,c in build_six_regimes():
    validate_case_schema(c,True)
    rng=np.random.default_rng(412)
    b=rng.uniform(size=(len(c['live']),len(c['gates'])*c['gates'].shape[1]*c['delay'].shape[1],3))
    c['lab']=np.arange(3)
    gr=c['gates'].shape[1]*c['delay'].shape[1]
    for _ in range(10):
        ids=gr*np.arange(len(c['fill']))+rng.integers(gr,size=len(c['fill']))
        w=rng.integers(21,size=len(ids))/8
        m=replay_case(c,b,ids,w)
        np.testing.assert_allclose(m['C2'],np.einsum('si,siv->sv',delivered(c,ids,w),b[:,ids]),atol=1e-12,rtol=0.)
print('PASS worker vs scalar replay across 120 random policies including zero and full pulses')
