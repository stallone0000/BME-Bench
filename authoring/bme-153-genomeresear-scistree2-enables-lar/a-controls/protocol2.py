"""Private analytic check with one lesion permanently mutant and one wild type."""
from unittest.mock import patch
import numpy as np
import surveillance as s

M=40
class Assay:
    def __init__(self):
        self.draw=0
        self.calls=0
    def uniform(self,lo,hi,n=None):
        if n is not None: return np.full(n,.01)
        return (lo+hi)/2
    def integers(self,n,*args):
        if args: return np.full(args[1],3000)
        assert n==2
        self.calls+=1
        return self.calls%2
    def random(self,shape=None):
        if shape is None: return .999
        assert shape==(2,M)
        hit=np.ones(shape)
        if self.draw%12==0: hit[0,7]=0
        return hit
    def poisson(self,depth,size):
        assert size==(2,M) and np.all(depth==3000)
        return np.full(size,3000)
    def binomial(self,D,p):
        # Here renewal=lag=0.5, purity=0.4. Closed forms start at 1/2.
        t=self.draw%12+1
        z=1-(.5+.25*t)*.5**t
        u=.5*.22**t
        for lane,w in enumerate([.56,.24]):
            np.testing.assert_allclose(p[lane],.01+.196*(w*z+(1-w)*u),atol=1e-14)
        self.draw+=1
        return np.minimum(np.arange(M)[None,:]+np.array([[1],[101]]),D)

def check(bad=None):
    state=Assay()
    chosen=[7,1,3,0,20,14,30,9]
    def ask(op,**kw):
        if op=='design':
            assert kw['capacity']==32
            return list(range(32))
        if op=='select':
            assert kw['first']==(state.draw%12==0)
            if bad=='off_panel':return [32]+chosen[1:]
            if bad=='duplicate':return [1]*8
            if bad=='boolean':return [True]+chosen[1:]
            return chosen
        t=(state.draw-1)%12+1
        # First assay dropped at site seven. It must still be spent by draw 4.
        expected=np.array([8,2,4,1,121,115,131,110])
        depth=np.full(8,3000)
        if t==1: expected[0]=depth[0]=0
        if t>3: expected[:]=depth[:]=0
        np.testing.assert_array_equal(kw['alt'],expected)
        np.testing.assert_array_equal(kw['total'],depth)
        return {'negative':[-.1,1.1],'nan':[float('nan'),0.],
                'bool_mass':[False,True],'short':[1.],'mass':[.5,.6]}.get(bad,[1.,0.])
    G=np.tile([0.,1.],(M,1))
    with patch.object(s.np.random,'default_rng',return_value=state), patch.object(s,'REPEATS',2), patch.object(s,'MODES',{'both':((.4,.4),(.5,.5),(.5,.5),.4)}):
        obs=s.evaluate(ask,G,G,9)['both']
    # Report wild type on every draw. Difference of committed/true burdens is 1-2^(-t).
    d=(1-.5**np.arange(1,13))**2
    np.testing.assert_allclose(obs,[1.,d.mean(),d[-4:].mean()])
    assert state.draw==24 and state.calls==4

check()
for kind in ('off_panel','duplicate','boolean','negative','nan','bool_mass','short','mass'):
    try: check(kind)
    except ValueError: pass
    else: raise AssertionError(kind)
print('PASS double source fractions, stock reset and loss on failure, order, depletion, all three losses and 8 invalid replies')
