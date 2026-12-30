from metrics2 import stats,root
import numpy as np,sys
ref=stats(sys.argv[1])[0]
def read(name):
    z=stats(name)[0]
    print(name, np.round(100*(z/ref-1),1))
    return z
data=np.stack([read(run) for run in sys.argv[1:]])
high,low=data.max(0),data.min(0)
print('spread',100*(high/low).max()-100)
limits=.5*(high/.85+low/.76)
print('thresholds')
for row in np.roll(limits,1,axis=0).T:print(' '.join('%.5g'%x for x in row))
