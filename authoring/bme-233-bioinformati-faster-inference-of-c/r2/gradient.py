from sfs.lift import *
from sfs import lift_cm,lift_cm_aux
from collections import OrderedDict
from verify import PANEL_SPECS,score_replay,pulse_matrix,PULSES
ns,r,(_,_,_,e)=(PANEL_SPECS[0][1],16,PANEL_SPECS[0][-1][0])
x,f=lift_cm(lift_cm_aux(OrderedDict(zip("AB",np.add(ns,1))),["AB","BA"]),e)
l,h=panels(ns)
loss=objective(ns,x,f,l,h)
rng=np.random.default_rng(73)
y=x+rng.normal(size=x.shape)*.0006
z=rng.normal(size=x.shape)
val,grad=loss(y,16)
g=(grad*z).sum()
eps=1e-8
fd=(loss(y+eps*z,16)[0]-loss(y-eps*z,16)[0])/(2*eps)
print('path directional',g,fd)
assert np.isclose(g,fd,rtol=1e-6)
v=loss(y,2**18)[0]
scores,peaks=score_replay(y,x,f,l,h,[pulse_matrix(*ns,d,p) for d,p in PULSES])
print(v,scores,peaks)
assert np.isclose(v,max(scores*[1.35,1,.8,3,1.5]),rtol=1e-5)
