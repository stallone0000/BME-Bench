from fixtures import *
from physics import *
np.set_printoptions(precision=3, suppress=True)
for i in range(12):
 c,x=case_at(i,74293,True)
 print(i, *measure(x,c), c['radii'].min())
