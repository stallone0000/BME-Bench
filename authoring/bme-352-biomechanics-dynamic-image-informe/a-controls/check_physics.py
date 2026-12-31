import sys
sys.path.insert(0,'/workspace')
from mech_hyper import *
from td_mechHyp import predict
a,b,c,d,e=sp.symbols('a b c d e')
grad=sp.Matrix([[a,b],[c,d]])
stress=physics.first_piola_3x3(grad,e)
W0=physics.strain_energy(grad,e)
err=[]
for i,v in enumerate([a,b,c,d]):
    diff=sp.diff(W0,v)-stress[i//2,i%2]
    err.append(abs(float(diff.subs({a:.05,b:.08,c:-.03,d:-.04,e:-.24}))))
print('energy derivative discrepancy',max(err))
assert max(err)<1e-12
f=np.zeros((2,5,98))
f[:,2]=np.log(.2)
for m in [False,True]:
    old=np.full((2,64),.25)
    result=predict(old,np.array([0,2]),f,m)
    assert np.max(abs(result[...,1:]))<1e-12
    assert np.max(abs(result[...,0]-.325))<1e-12
    print('uniform lagged reaction and rigid clamp ok',m)
