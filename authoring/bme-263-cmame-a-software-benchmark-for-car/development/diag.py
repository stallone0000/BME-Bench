from phantom import *
from solid_kinematics_constitutive import Estimator
k=kinematics()
x,h,p = fixture(8991,2)
est=Estimator(k.material(*x[:2]),*x[2:])
a=est.fit()
i=np.argmax(abs(p[:,6:8]-a[:,6:8]).sum(1))
print(i,p[i],a[i])
a=np.tile([-45.,45.,1.4,1.4,145.,145.,0.,0.,.12],(len(p),1))
for c in (10,5,3,2,1,1):
 a=est.iterate(a,est.levels,c);print(c,a[i])
for c in (2,2,2,2,2,1,.55,.32,.21,.16,.14,.13,.13,.13,.13,.13,.13):
 a=est.iterate(a,est.differences,c);print(c,a[i])
