from phantom import case,project,metrics
import numpy as np
from system_cbct import run,Model_mv,embed,check
import standalone
from encoder import system, footprint
s,v,x,d = case(771434,4,0)
b,f=standalone.predict(s)
print('standalone callable',check(b,v.shape,2.).shape,check(f,x.shape,.03).shape)
mask,A=system(s)
rng=np.random.default_rng(7)
test=rng.uniform(.001,.01,mask.sum())
field=np.zeros_like(x)
field.flat[mask]=test
direct=project(s,field)
print('relative projector difference',np.linalg.norm(direct.ravel()-A@test)/np.linalg.norm(direct))
p=s.coordinates()
m,h,_=v.shape
uv = np.indices((h,h)).reshape(2,-1).T[None]-rng.uniform(-1.6,1.6,(m,1,2))
S=footprint(uv,h)
target=rng.normal(size=S.shape[0])
a=target@(S@(A@test))
b=test@(A.T@(S.T@target))
print('relative inner product difference',abs(a-b)/abs(a))
from unittest.mock import patch
import system_cbct
pred,volume=run(s)
def ablate(*args):
    return np.zeros_like(x,dtype='f')
with patch.object(system_cbct,'embed',ablate):
    _,changed=run(s)
print('relative change in final volume on nulling fusion',np.linalg.norm(volume-changed)/np.linalg.norm(volume))
assert not np.allclose(volume,changed)
print('oracle same-case errors', metrics(v,x,d,pred,volume))
